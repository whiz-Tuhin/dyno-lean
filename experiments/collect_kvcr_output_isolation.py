"""Check whether each KVCR quality contrast realized its cache and batch controls."""

import csv
import hashlib
import json
import re
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from .campaign_loop import now, write_json
from .collect_kvcr_engine_calibration import offload_configuration
from .collect_kvcr_promotion_trace import KIND as TRACE_KIND
from .collect_kvcr_returning_turn import SELECTIVE, scheduler_hashes_from_log
from .collect_kvcr_serving_arm64 import SSH
from .collect_kvcr_serving_arm64 import TRACKER as RUNTIME
from .collect_rubin_fixed_seed import TERMINAL
from .kvcr_engine_calibration import g2_gauges
from .kvcr_g2_single_slot import CHECKER
from .kvcr_loaded_restore import G2_SLOTS, LARGE_PRIMARY_BYTES
from .kvcr_output_isolation import ARMS, COHORTS, ROUNDS, setup_inputs
from .kvcr_promotion_trace import MAX_TRACE_BYTES
from .kvcr_returning_turn import BLOCK_TOKENS, OUTPUT_TOKENS, delta, payload
from .kvcr_serving_pressure import HEX

KIND = "kvcr-output-isolation"
TRACKER = KIND + ".json"
FILES = ("order.txt", "inputs.sha256", "image-sha256.txt", "gpus.csv", *(f"{name}/{file}"
          for name in ROUNDS for file in ("probe.json", "backend.txt", "policy.txt", "connector.json", "setup.json",
                                        "before.prom", "cohort-0.prom", "cohort-1.prom", "cohorts.json")))
CONTRASTS = {
    "cacheAtBatchOne": ("cold-solo", "warm-solo"),
    "cacheAtBatchTwo": ("cold-pair", "warm-pair"),
    "batchWithoutRestoration": ("cold-solo", "cold-pair"),
    "batchWithRestoration": ("warm-solo", "warm-pair"),
}


def extract(raw):
    files = {}
    with tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as archive:
        members = archive.getmembers()
        for name in FILES:
            member = archive.getmember(name)
            if not member.isfile() or member.size > 4 * 1024 * 1024:
                raise ValueError(f"Unexpected archive member {name}")
            files[name] = archive.extractfile(member).read()
        for name in ROUNDS:
            matches = [member for member in members if re.fullmatch(rf"{name}/trace-[0-9]+\.jsonl", member.name)]
            if len(matches) != 1 or not matches[0].isfile() or matches[0].size > MAX_TRACE_BYTES + 64:
                raise ValueError(f"Missing, multiple or overlong scheduler traces for {name}")
            files[f"{name}/trace"] = archive.extractfile(matches[0]).read()
    return files


def check_response(row, model, tokens):
    output = row["outputIds"]
    if (not isinstance(output, list) or len(output) != OUTPUT_TOKENS or any(type(token) is not int or token < 0 for token in output)
            or row["payloadSha256"] != hashlib.sha256(payload(model, tokens)).hexdigest()
            or row["finish"] != "length" or row["completionTokens"] != OUTPUT_TOKENS
            or row["usage"]["prompt_tokens"] != len(tokens) or row["usage"]["completion_tokens"] != OUTPUT_TOKENS):
        raise ValueError("An isolation response changed its sealed prompt or output shape")
    return output


def inspect_round(files, name, arm, reference_sources):
    header, *events = map(json.loads, files[f"{name}/trace"].splitlines())
    if (header.get("event") != "header" or header.get("schemaVersion") != 1 or header.get("sources") != reference_sources
            or header.get("groupedAdmission") is not arm.endswith("-pair")
            or any(event["event"] == "truncated" for event in events)
            or [event["ordinal"] for event in events if event["event"] == "offer"] != [i for group in COHORTS for i in group]):
        raise ValueError("Isolation trace provenance, admission settings or offer identity changed")
    widths, setup, returning = setup_inputs()
    captured = json.loads(files[f"{name}/cohorts.json"])
    model = captured["model"]
    if model != "/model" or captured["arm"] != arm:
        raise ValueError("Isolation capture used another model or arm")
    for row, tokens in zip(json.loads(files[f"{name}/setup.json"]), setup, strict=True):
        check_response(row, model, tokens)
    before = files[f"{name}/before.prom"].decode()
    initial = g2_gauges(before)
    if (not initial or initial["local_g2_total_slots"] != G2_SLOTS or initial["in_flight_ops"]
            or initial["local_g2_allocated_slots"] != sum(len(tokens) // BLOCK_TOKENS for tokens in setup)):
        raise ValueError("Isolation did not retain all seeded and churn blocks")
    cohorts = []
    for index, (offers, rows) in enumerate(zip(COHORTS, captured["cohorts"], strict=True)):
        if [row["ordinal"] for row in rows] != list(offers):
            raise ValueError("Isolation cohort captured another offer")
        scheduled = [row["scheduled"] for row in events if row["event"] == "batch"
                     and any(ordinal in offers for ordinal, _ in row["scheduled"])]
        after = files[f"{name}/cohort-{index}.prom"].decode()
        progressed = g2_gauges(after)
        if not progressed or progressed["in_flight_ops"] or progressed["local_g2_total_slots"] != G2_SLOTS:
            raise ValueError("An isolation cohort ended without drained KVCR activity")
        cohorts.append({"offers": offers, "prefixTokens": widths[offers[0]], "scheduled": scheduled,
                        "outputIds": [check_response(row, model, returning[i]) for i, row in zip(offers, rows, strict=True)],
                        **delta(before, after)})
        before = after
    return {"arm": arm, "cohorts": cohorts}


def lean_check(rounds):
    with TemporaryDirectory(prefix="kvcr-output-lean-") as tmp:
        path = Path(tmp) / "rounds.json"
        write_json(path, {"schemaVersion": 1, "kind": KIND, "rounds": rounds})
        run = subprocess.run([CHECKER, "check-kvcr-output-isolation", path], capture_output=True, text=True, timeout=20, check=False)
    verdict = json.loads(run.stdout)
    if verdict["status"] != "accepted" or run.returncode:
        raise ValueError(f"Lean rejected the output isolation capture ({verdict['reason']})")
    return verdict


def contrasts(cells):
    results = []
    for target, _ in COHORTS:
        realized = {arm: [cell["outputIds"] for cell in cells if cell["offer"] == target and cell["arm"] == arm
                          and cell["cacheMatched"] and cell["batchMatched"]] for arm in dict.fromkeys(ARMS)}
        findings = {}
        for name, (first, second) in CONTRASTS.items():
            a, b = realized[first], realized[second]
            if len(a) < 2 or len(b) < 2:
                status = "insufficientMatchedRepeats"
            elif a[0] != a[1] or b[0] != b[1]:
                status = "withinCellDrift"
            else:
                status = "different" if a[0] != b[0] else "same"
            findings[name] = {"status": status, "arms": [first, second], "observedOutputIds": [a, b]}
        results.append({"offer": target, "contrasts": findings})
    return results


def inspect(raw, job, runtime, qualification, source_trace):
    files = extract(raw)
    if (hashlib.sha256(files["inputs.sha256"]).hexdigest() != job["inputManifestSha256"]
            or files["image-sha256.txt"].decode().strip() != runtime["imageSha256"]
            or files["order.txt"].decode().splitlines() != [f"{name}:stock" for name in ROUNDS]
            or source_trace["slurmJobId"] != job["sourcePromotionTraceJobId"]):
        raise ValueError("Isolation inputs, runtime or sealed study order changed")
    gpu_rows = list(csv.reader(files["gpus.csv"].decode().splitlines()))
    devices = len({row[1].strip() for row in gpu_rows})
    if len(gpu_rows) != devices or devices != job["allocatedGpuCount"]:
        raise ValueError("Output isolation used a different GPU allocation")
    configs = [files[f"{name}/connector.json"] for name in ROUNDS]
    config = json.loads(configs[0])
    if (len(set(configs)) != 1 or offload_configuration(config) != G2_SLOTS
            or config["kv_connector_extra_config"]["cpu_bytes_to_use"] != LARGE_PRIMARY_BYTES):
        raise ValueError("Output isolation varied host staging or G2 capacity")
    rounds = []
    for name, arm in zip(ROUNDS, ARMS, strict=True):
        filter_mode = "bypass" if arm.startswith("cold-") else "control"
        if (json.loads(files[f"{name}/probe.json"]) != runtime["observations"]["stock"]
                or b"TRITON_ATTN" not in files[f"{name}/backend.txt"]
                or scheduler_hashes_from_log(files[f"{name}/policy.txt"], filter_mode) != {qualification["schedulerSha256"]}):
            raise ValueError("An output isolation round used another attention backend or cache policy")
        rounds.append(inspect_round(files, name, arm, source_trace["sources"]))
    verdict = lean_check(rounds)
    return {"schemaVersion": 1, "kind": KIND, "slurmJobId": job["jobId"], "sourcePromotionTraceJobId": source_trace["slurmJobId"],
            "sourceBudgetJobId": job["sourceBudgetJobId"], "allocatedGpuCount": devices, "leanVerdict": verdict,
            "results": contrasts(verdict["details"]["cells"]), "rounds": rounds}


def collect(state):
    path = state / TRACKER
    if not path.is_file():
        return
    job = json.loads(path.read_bytes())
    if job.get("collection") != "pending":
        return
    job_id, digest = job["jobId"], job["inputManifestSha256"]
    if job["cluster"] != "rhea" or not re.fullmatch(r"[0-9]+", job_id) or not HEX.fullmatch(digest):
        raise ValueError("Unexpected output isolation job identity")
    if job["state"] not in TERMINAL:
        query = f"sacct -X -j {job_id} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition"
        result = subprocess.check_output([*SSH, query], timeout=15, text=True).splitlines()
        matches = [line.split("|") for line in result if line.startswith(job_id + "|")]
        if len(matches) != 1:
            return
        _, status, code, node, account, partition = matches[0]
        if (account, partition) != (job["account"], job["partition"]):
            raise ValueError("The output isolation job used a different Slurm account or partition")
        job.update(state=status.split()[0].rstrip("+"), exitCode=code, node=node, updatedAt=now())
        write_json(path, job)
    if job["state"] not in TERMINAL:
        return
    if job["state"] != "COMPLETED" or job["exitCode"] != "0:0":
        job.update(collection="job_failed")
        write_json(path, job)
        return
    base = f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-kvcr-isolation-{digest[:12]}"
    patterns = " ".join(f"{name}/trace-*.jsonl" for name in ROUNDS)
    command = f"cd {base}/output-isolation-{job_id} && shopt -s nullglob && tar -czf - {' '.join(FILES)} {patterns}"
    raw = subprocess.check_output([*SSH, command], timeout=35)
    destination = state / KIND / job_id
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "native.tar.gz").write_bytes(raw)
    runtime = json.loads((state / RUNTIME / job["runtimeJobId"] / "result.json").read_bytes())
    qualification = json.loads((state / SELECTIVE / job["selectiveQualificationJobId"] / "result.json").read_bytes())
    trace = json.loads((state / TRACE_KIND / job["sourcePromotionTraceJobId"] / "result.json").read_bytes())
    try:
        receipt = inspect(raw, job, runtime, qualification, trace)
    except (KeyError, ValueError, tarfile.TarError, subprocess.SubprocessError) as error:
        job.update(collection="unqualified", reason=str(error))
    else:
        receipt.update(nativeArchiveSha256=hashlib.sha256(raw).hexdigest(), inputManifestSha256=digest)
        target = destination / "result.json"
        write_json(target, receipt)
        job.update(collection="checked", resultSha256=hashlib.sha256(target.read_bytes()).hexdigest())
    write_json(path, job)
