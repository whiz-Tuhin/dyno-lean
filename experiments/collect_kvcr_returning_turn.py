"""Collect the native returning-turn crossover and check it with Lean."""

import hashlib
import json
import re
import subprocess
import tarfile
from io import BytesIO
from statistics import median

from .campaign_loop import now, write_json
from .collect_kvcr_engine_calibration import offload_configuration
from .collect_kvcr_serving_arm64 import SSH
from .collect_kvcr_serving_arm64 import TRACKER as RUNTIME
from .collect_rubin_fixed_seed import TERMINAL
from .kvcr_engine_calibration import g2_gauges
from .kvcr_g2_single_slot import CHECKER
from .kvcr_returning_turn import (
    ARM_ORDER,
    BLOCK_TOKENS,
    CHURN_TOKENS,
    G2_SLOTS,
    SELECTIVE_ARM_ORDER,
    delta,
    episode,
    payload,
    prefix_lengths,
)
from .kvcr_selective_restore import MAX_PROMPT_TOKENS
from .kvcr_serving_pressure import HEX

TRACKER = "kvcr-returning-turn"
SELECTIVE = "kvcr-selective-restore"
MODES = {TRACKER: ("returning", ARM_ORDER), SELECTIVE: ("selective", SELECTIVE_ARM_ORDER)}


def names_for(kind):
    _, arms = MODES[kind]
    rounds = [f"{arm}-{index}" for index, arm in enumerate(arms, 1)]
    round_files = ("probe.json", "backend.txt", "connector.json")
    if kind == SELECTIVE:
        round_files += ("policy.txt",)
    return ("order.txt", "inputs.sha256", "image-sha256.txt", "gpus.csv",
            *(f"{name}/{file}" for name in rounds for file in round_files),
            *(f"{name}/case-{i}/{file}" for name in rounds for i in range(len(prefix_lengths(arms[0])))
              for file in ("before.prom", "after.prom", "request.json", "setup.json")))


def extract(raw, kind=TRACKER):
    with tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as archive:
        files = {}
        for name in names_for(kind):
            member = archive.getmember(name)
            if not member.isfile() or member.size > 4 * 1024 * 1024:
                raise ValueError("Unexpected native returning-turn archive member")
            files[name] = archive.extractfile(member).read()
    return files


def inspect_case(files, name, case, arm):
    prefix = f"{name}/case-{case}/"
    probe = json.loads(files[prefix + "request.json"])
    setup = json.loads(files[prefix + "setup.json"])
    seed, churn, returning = episode(case, arm)
    if probe["case"] != case or probe["arm"] != arm or probe["model"] != "/model":
        raise ValueError("Returning probe was recorded under the wrong case or model")
    requests = [seed, *churn, returning]
    observations = [*setup, probe]
    if len(observations) != len(requests) or any(
        row["payloadSha256"] != hashlib.sha256(payload(probe["model"], tokens)).hexdigest()
        or row["usage"]["prompt_tokens"] != len(tokens) or row["finish"] != "length"
        or row["completionTokens"] != 2 or len(row["outputIds"]) != 2
        for row, tokens in zip(observations, requests, strict=True)
    ):
        raise ValueError("The returning-turn offer or its priming/churn ledger changed")
    before, after = (files[prefix + phase + ".prom"].decode() for phase in ("before", "after"))
    for state in (before, after):
        gauges = g2_gauges(state)
        if gauges is None or gauges["local_g2_total_slots"] != G2_SLOTS or gauges["in_flight_ops"]:
            raise ValueError("The metric window did not isolate one drained G2 worker")
    return {"ordinal": case, "prefixTokens": prefix_lengths(arm)[case], "seedIds": seed, "promptIds": returning,
            "outputIds": probe["outputIds"], "churnBlocks": len(churn) * (CHURN_TOKENS // BLOCK_TOKENS),
            **delta(before, after), **{field: probe[field] for field in ("ttftNs", "elapsedNs")}}


def scheduler_hashes_from_log(raw, arm):
    hooks = [json.loads(line.removeprefix("DYNO_LEAN_KVCR_POLICY "))
             for line in raw.decode().splitlines() if line.startswith("DYNO_LEAN_KVCR_POLICY ")]
    if not hooks or any(row["mode"] != arm or row["maxPromptTokens"] != MAX_PROMPT_TOKENS
                        or not HEX.fullmatch(row["schedulerSha256"]) for row in hooks):
        raise ValueError("Worker did not import the expected selective-restore policy")
    return {row["schedulerSha256"] for row in hooks}


def inspect(files, job, runtime, kind=TRACKER):
    _, arms = MODES[kind]
    names = [f"{arm}-{i}" for i, arm in enumerate(arms, 1)]
    if (hashlib.sha256(files["inputs.sha256"]).hexdigest() != job["inputManifestSha256"]
            or files["image-sha256.txt"].decode().strip() != runtime["imageSha256"]
            or files["order.txt"].decode().splitlines() != [f"{name}:stock" for name in names]):
        raise ValueError("Returning KVCR pilot changed the sealed inputs, runtime or arm order")
    configs = [files[f"{name}/connector.json"] for name in names]
    if len(set(configs)) != 1 or offload_configuration(json.loads(configs[0])) != G2_SLOTS:
        raise ValueError("Returning rounds did not use the same 512-slot G2 configuration")
    rounds = []
    scheduler_hashes = set()
    for name, arm in zip(names, arms, strict=True):
        if (json.loads(files[f"{name}/probe.json"]) != runtime["observations"]["stock"]
                or b"TRITON_ATTN" not in files[f"{name}/backend.txt"]):
            raise ValueError("A returning round used an unexpected runtime or attention backend")
        if kind == SELECTIVE:
            scheduler_hashes.update(scheduler_hashes_from_log(files[f"{name}/policy.txt"], arm))
        rounds.append({"arm": arm, "cases": [inspect_case(files, name, case, arm)
                                             for case in range(len(prefix_lengths(arm)))]})
    record = {"schemaVersion": 1, "kind": kind, "rounds": rounds}
    if kind == SELECTIVE:
        if len(scheduler_hashes) != 1:
            raise ValueError("Policy arms loaded different native offloading scheduler sources")
        record["schedulerSha256"] = scheduler_hashes.pop()
    return record


def summarize(capture):
    rounds = capture["rounds"]
    labels = ("Cold", "Restore") if capture["kind"] == TRACKER else ("Control", "Selective")
    field_a, field_b = (label.lower() + "TtftMs" for label in labels)
    prefixes = prefix_lengths(rounds[0]["arm"])
    results = {}
    for prefix in sorted(set(prefixes)):
        pairs = [(parent["cases"][case], restore["cases"][case])
                 for parent, restore in ((rounds[0], rounds[1]), (rounds[3], rounds[2]))
                 for case, length in enumerate(prefixes) if length == prefix]
        amounts = [{key: row["ttftNs"] / 1e6 for key, row in zip((field_a, field_b), pair, strict=True)}
                   for pair in pairs]
        results[str(prefix)] = {
            "pairs": amounts,
            f"median{labels[0]}TtftMs": median(pair[field_a] for pair in amounts),
            f"median{labels[1]}TtftMs": median(pair[field_b] for pair in amounts),
            "medianPairedTtftChangeMs": median(pair[field_b] - pair[field_a] for pair in amounts),
        }
    return results


def collect(state, kind=TRACKER):
    mode, _ = MODES[kind]
    path = state / f"{kind}.json"
    if not path.is_file():
        return
    job = json.loads(path.read_bytes())
    job_id, digest = job["jobId"], job["inputManifestSha256"]
    if job.get("collection") != "pending":
        return
    if job["cluster"] != "rhea" or not re.fullmatch(r"\d+", job_id) or not HEX.fullmatch(digest):
        raise ValueError("Invalid returning-turn job identity")
    if job["state"] not in TERMINAL:
        query = f"sacct -X -j {job_id} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition"
        rows = subprocess.check_output([*SSH, query], timeout=15, text=True).splitlines()
        matched = [row for row in rows if row.startswith(job_id + "|")]
        if len(matched) != 1:
            return
        _, status, code, node, account, partition = matched[0].split("|")
        if (account, partition) != (job["account"], job["partition"]):
            raise ValueError("Returning-turn job used an unexpected account or partition")
        job.update(state=status.split()[0].rstrip("+"), exitCode=code, node=node, updatedAt=now())
        write_json(path, job)
    if job["state"] not in TERMINAL:
        return
    if job["state"] != "COMPLETED" or job["exitCode"] != "0:0":
        job.update(collection="job_failed")
        write_json(path, job)
        return
    destination = state / kind / job_id
    destination.mkdir(parents=True, exist_ok=True)
    stage = f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-kvcr-{mode}-{digest[:12]}/{mode}-{job_id}"
    archived = subprocess.check_output([*SSH, f"cd {stage} && tar -czf - {' '.join(names_for(kind))}"], timeout=30)
    (destination / "native.tar.gz").write_bytes(archived)
    runtime = json.loads((state / RUNTIME / job["runtimeJobId"] / "result.json").read_bytes())
    try:
        capture = inspect(extract(archived, kind), job, runtime, kind)
        write_json(destination / "lean-input.json", capture)
        run = subprocess.run([CHECKER, "check-kvcr-returning-turn", destination / "lean-input.json"],
                             check=False, text=True, capture_output=True, timeout=15)
        verdict = json.loads(run.stdout)
        if verdict["status"] != "accepted":
            raise ValueError(verdict["reason"])
        run.check_returncode()
    except (KeyError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as error:
        job.update(collection="unqualified", reason=str(error))
    else:
        receipt = {"schemaVersion": 1, "kind": kind, "slurmJobId": job_id, "runtimeJobId": job["runtimeJobId"],
                   "calibrationJobId": job["calibrationJobId"], "inputManifestSha256": digest,
                   "nativeArchiveSha256": hashlib.sha256(archived).hexdigest(),
                   "leanInputSha256": hashlib.sha256((destination / "lean-input.json").read_bytes()).hexdigest(),
                   "scope": "isolated returning probes after matched cache churn",
                   "g2Slots": G2_SLOTS, "leanVerdict": verdict, "byPrefixTokens": summarize(capture)}
        if kind == SELECTIVE:
            receipt.update(schedulerSha256=capture["schedulerSha256"], maxPromptTokens=MAX_PROMPT_TOKENS,
                           returningJobId=job["returningJobId"])
        write_json(destination / "result.json", receipt)
        job.update(collection="checked", resultSha256=hashlib.sha256((destination / "result.json").read_bytes()).hexdigest())
    write_json(path, job)
