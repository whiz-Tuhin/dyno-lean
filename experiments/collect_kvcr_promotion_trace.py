"""Collect and check diagnostic KVCR cache and scheduling histories from Rhea."""

import hashlib
import json
import re
import subprocess
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from .campaign_loop import now, write_json
from .collect_kvcr_loaded_restore import (
    CAPACITY_ROUNDS,
    extract,
    inspect_workload,
    names_for,
    native_promotions,
    qualify_inputs,
)
from .collect_kvcr_returning_turn import SELECTIVE
from .collect_kvcr_serving_arm64 import SSH
from .collect_kvcr_serving_arm64 import TRACKER as RUNTIME
from .collect_rubin_fixed_seed import TERMINAL
from .kvcr_engine_calibration import g2_gauges
from .kvcr_g2_single_slot import CHECKER
from .kvcr_loaded_restore import OFFERS
from .kvcr_promotion_trace import MANAGER, MAX_TRACE_BYTES, SCHEDULER
from .kvcr_returning_turn import BLOCK_TOKENS, OUTPUT_TOKENS, delta
from .kvcr_serving_pressure import HEX

KIND = "kvcr-loaded-promotion-trace"
TRACKER = f"{KIND}-96.json"


def traces(raw):
    with tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as archive:
        members = archive.getmembers()
        result = {}
        for name in CAPACITY_ROUNDS:
            candidates = [member for member in members if re.fullmatch(rf"{name}/trace-[0-9]+\.jsonl", member.name)]
            if len(candidates) != 1 or not candidates[0].isfile() or candidates[0].size > MAX_TRACE_BYTES + 64:
                raise ValueError(f"Missing, multiple, or overlong scheduler traces for {name}")
            header, *events = map(json.loads, archive.extractfile(candidates[0]))
            sources = header.get("sources", {})
            if (header.get("event") != "header" or header.get("schemaVersion") != 1
                    or set(sources) != {MANAGER, SCHEDULER} or any(not HEX.fullmatch(value) for value in sources.values())):
                raise ValueError(f"Invalid scheduler or KVCR tier-manager provenance for {name}")
            result[name] = sources, events
    return result


def lean_check(events):
    with TemporaryDirectory(prefix="kvcr-promotion-lean-") as directory:
        path = Path(directory) / "trace.json"
        write_json(path, {"schemaVersion": 1, "offers": OFFERS, "events": events})
        proc = subprocess.run([CHECKER, "check-kvcr-promotion-trace", path], capture_output=True, text=True,
                              timeout=20, check=False)
    verdict = json.loads(proc.stdout)
    if verdict.get("status") != "accepted" or proc.returncode:
        reason = verdict.get("details", {}).get("message", verdict.get("reason", "unknown"))
        raise ValueError(f"Lean rejected the promotion history ({reason})")
    return verdict


def response_tokens(row):
    if "error" in row:
        return None
    tokens = row.get("outputIds")
    if (not isinstance(tokens, list) or len(tokens) != OUTPUT_TOKENS or row.get("completionTokens") != OUTPUT_TOKENS
            or row.get("finish") != "length" or any(type(token) is not int or token < 0 for token in tokens)
            or hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest() != row["outputSha256"]):
        raise ValueError("The output token IDs do not match the streamed digest")
    return tokens


def per_offer(events):
    copied = Counter()
    unique = defaultdict(set)
    failures = Counter()
    schedules = defaultdict(list)
    for event in events:
        kind = event["event"]
        if kind == "promotion-completion":
            copied[event["ordinal"]] += len(event["keys"])
            unique[event["ordinal"]].update(event["keys"])
        elif kind == "allocation-failure":
            failures[event["ordinal"]] += 1
        elif kind == "batch":
            for ordinal, tokens in event["scheduled"]:
                if ordinal is not None:
                    schedules[ordinal].append({"scheduledTokens": tokens, "batchSize": len(event["scheduled"])})
    return [{"ordinal": i, "copiedBlocks": copied[i], "repeatedBlocks": copied[i] - len(unique[i]),
             "allocationFailures": failures[i], "schedule": schedules[i]} for i in range(OFFERS)]


def inspect(raw, job, runtime, qualification):
    files = extract(raw, capacity=True)
    devices, plan = qualify_inputs(files, job, runtime, qualification, capacity=True)
    captured = traces(raw)
    summaries = []
    observations = []
    expected_sources = captured[plan[0][0]][0]
    for name, _, primary_bytes in plan:
        sources, events = captured[name]
        if sources != expected_sources:
            raise ValueError("Traced engine sources differ between rounds")
        record, widths, setup, returning = inspect_workload(files, name, job["rate"], allow_failures=True)
        offered = record["observations"]
        errors = [row["ordinal"] for row in offered if "error" in row]
        before, after = (files[f"{name}/{phase}.prom"].decode() for phase in ("before", "after"))
        gauges = [g2_gauges(point) for point in (before, after)]
        if any(g is None or g["in_flight_ops"] for g in gauges) or gauges[0]["local_g2_allocated_slots"] != sum(
            len(tokens) // BLOCK_TOKENS for tokens in setup
        ):
            raise ValueError("Traced rounds did not start fully primed or finish with drained KVCR transfers")
        native = {**delta(before, after), **native_promotions(before, after)}
        if not errors and sum(native[key] for key in ("computedPromptTokens", "externalPromptTokens",
                                                     "gpuCachedPromptTokens")) != sum(map(len, returning)):
            raise ValueError("Traced rounds do not balance native prompt-token sources")
        verdict = lean_check(events)
        traced = verdict["details"]
        if (traced["copiedBlocks"] != native["localRestoredBlocks"]
                or traced["allocationFailures"] != native["promotionAllocationFailures"]
                or native["successfulVllmPromotions"] != native["successfulKvcrDeliveries"]
                or traced["completedJobs"] < native["successfulVllmPromotions"]):
            raise ValueError("Request-level trace does not reconcile with the native counters")
        activity = per_offer(events)
        if any("error" not in row and not item["schedule"] for row, item in zip(offered, activity, strict=True)):
            raise ValueError("A completed offer has no corresponding native scheduler batch")
        observations.append([{**activity[i], "outputIds": response_tokens(row)} for i, row in enumerate(offered)])
        summaries.append({"round": name, "primaryBytes": primary_bytes, "responseErrors": errors, "native": native,
                          "leanVerdict": verdict, "largestRepeatSources": sorted(activity,
                              key=lambda row: row["repeatedBlocks"], reverse=True)[:3]})
    pairs = []
    for control, comparison in ((0, 1), (2, 3), (5, 4)):
        differences = []
        for ordinal, (left, right) in enumerate(zip(observations[control], observations[comparison], strict=True)):
            if left["outputIds"] is not None and right["outputIds"] is not None and left["outputIds"] != right["outputIds"]:
                differences.append({"ordinal": ordinal, "prefixTokens": widths[ordinal],
                                    "control": left, "comparison": right})
        pairs.append({"controlRound": plan[control][0], "comparisonRound": plan[comparison][0],
                      "differentOutputs": differences})
    return {"schemaVersion": 1, "kind": KIND, "slurmJobId": job["jobId"], "allocatedGpuCount": devices,
            "offeredRps": job["rate"], "sourceCapacityJobId": job["sourceCapacityJobId"], "sources": expected_sources,
            "rounds": summaries, "pairs": pairs}


def collect(state):
    tracker = state / TRACKER
    if not tracker.is_file():
        return
    job = json.loads(tracker.read_bytes())
    if job.get("collection") != "pending":
        return
    job_id, digest = job["jobId"], job["inputManifestSha256"]
    if (job["cluster"] != "rhea" or job["rate"] != 96 or not job_id.isdigit() or not HEX.fullmatch(digest)):
        raise ValueError("Unexpected KVCR trace job identity")
    if job["state"] not in TERMINAL:
        query = f"sacct -X -j {job_id} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition"
        result = subprocess.check_output([*SSH, query], timeout=15, text=True).splitlines()
        matches = [line.split("|") for line in result if line.startswith(job_id + "|")]
        if len(matches) != 1:
            return
        _, status, code, node, account, partition = matches[0]
        if (account, partition) != (job["account"], job["partition"]):
            raise ValueError("The trace used a different Slurm account or partition")
        job.update(state=status.split()[0].rstrip("+"), exitCode=code, node=node, updatedAt=now())
        write_json(tracker, job)
    if job["state"] not in TERMINAL:
        return
    if job["state"] != "COMPLETED" or job["exitCode"] != "0:0":
        job.update(collection="job_failed")
        write_json(tracker, job)
        return
    directory = state / KIND / job_id
    directory.mkdir(parents=True, exist_ok=True)
    base = f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-kvcr-trace-{digest[:12]}"
    files = " ".join(names_for(True))
    patterns = " ".join(f"{name}/trace-*.jsonl" for name in CAPACITY_ROUNDS)
    command = f"cd {base}/capacity-trace-96-{job_id} && shopt -s nullglob && tar -czf - {files} {patterns}"
    raw = subprocess.check_output([*SSH, command], timeout=45)
    (directory / "native.tar.gz").write_bytes(raw)
    runtime = json.loads((state / RUNTIME / job["runtimeJobId"] / "result.json").read_bytes())
    qualification = json.loads((state / SELECTIVE / job["selectiveQualificationJobId"] / "result.json").read_bytes())
    try:
        receipt = inspect(raw, job, runtime, qualification)
    except (KeyError, ValueError, tarfile.TarError, subprocess.SubprocessError) as error:
        job.update(collection="unqualified", reason=str(error))
    else:
        receipt.update(nativeArchiveSha256=hashlib.sha256(raw).hexdigest(), inputManifestSha256=digest)
        path = directory / "result.json"
        write_json(path, receipt)
        job.update(collection="checked", resultSha256=hashlib.sha256(path.read_bytes()).hexdigest())
    write_json(tracker, job)
