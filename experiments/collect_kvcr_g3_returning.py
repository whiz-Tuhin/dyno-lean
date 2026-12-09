"""Check the native Dynamo/vLLM disk-tier returning-turn calibration."""

import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import tarfile
import tempfile

from .campaign_loop import ROOT
from .collect_kvcr_engine_calibration import offload_configuration
from .collect_kvcr_rubin_gds import collect_probe
from .kvcr_engine_calibration import g2_gauges
from .kvcr_g3_returning_turn import ARMS, BLOCK_BYTES, G2_SLOTS, G3_SLOTS, PREFIX_LENGTHS, case_metrics, key_evidence
from .kvcr_returning_turn import episode, payload
from .kvcr_serving_pressure import HEX, HISTORY, read_history

KIND = "kvcr-g3-returning-turn"
TRACKER = f"{KIND}.json"
ROUNDS = tuple(f"{arm}-{i}" for i, arm in enumerate(ARMS, 1))
FILES = ("order.txt", "inputs.sha256", "image-sha256.txt", "storage.json", "gpus.csv",
         *(f"{name}/{file}" for name in ROUNDS for file in (
             "probe.json", "backend.txt", "connector.json", "g3-admission.txt", "capture.json", "history.log", "worker.log")),
         *(f"{name}/case-{i}/{file}" for name in ROUNDS for i in range(len(PREFIX_LENGTHS))
           for file in ("before.prom", "after.prom", "checkpoints.json")))


def checked(capture):
    with tempfile.TemporaryDirectory(prefix="kvcr-g3-returning-check-") as directory:
        path = Path(directory) / "receipt.json"
        path.write_text(json.dumps(capture))
        run = subprocess.run([ROOT / ".lake/build/bin/dyno-lean", "check-kvcr-g3-returning", path],
                             capture_output=True, check=False, timeout=30)
    verdict = json.loads(run.stdout)
    if run.returncode or verdict["status"] != "accepted":
        raise ValueError(verdict["reason"])
    return verdict


def inspect_rows(files, name, arm):
    log = files[f"{name}/history.log"].decode()
    owners = {match[2] for line in log.splitlines() if (match := HISTORY.search(line))}
    if len(owners) != 1:
        raise ValueError("The G3 capture did not have exactly one inventory source")
    _, history = read_history(log, owners.pop())
    if [row["sequence"] for row in history] != list(range(1, len(history) + 1)):
        raise ValueError("The G3 serving capture lost native inventory events")
    capture = json.loads(files[f"{name}/capture.json"])
    if capture["arm"] != arm or capture["blockBytes"] != BLOCK_BYTES or len(capture["rows"]) != len(PREFIX_LENGTHS):
        raise ValueError("Unexpected disk returning capture configuration")
    for index, row in enumerate(capture["rows"]):
        case = f"{name}/case-{index}"
        prefix = PREFIX_LENGTHS[index]
        evidence = json.loads(files[f"{case}/checkpoints.json"])
        if (evidence["case"] != index or evidence["prefixTokens"] != prefix or
                not 0 <= evidence["start"] < evidence["seeded"] < evidence["before"] <= len(history) or
                any(row[key] != value for key, value in evidence.items())):
            raise ValueError("A returning offer differs from its sealed checkpoints")
        disk_keys = key_evidence(history, evidence["start"], evidence["seeded"], evidence["before"], prefix)
        seed, churn, probe = episode(index, "restore")
        setup = [hashlib.sha256(payload("/model", tokens)).hexdigest() for tokens in (seed, *churn)]
        if (row["diskKeys"] != disk_keys or hashlib.sha256("".join(setup).encode()).hexdigest() != row["setupSha256"]
                or row["payloadSha256"] != hashlib.sha256(payload("/model", probe)).hexdigest() or row["finish"] != "length"
                or row["usage"]["prompt_tokens"] != len(probe) or row["usage"]["completion_tokens"] != 2):
            raise ValueError("G3 returning seed, offer, or client stream changed")
        before, after = (files[f"{case}/{phase}.prom"].decode() for phase in ("before", "after"))
        for state in (before, after):
            gauges = g2_gauges(state)
            if gauges is None or gauges["local_g2_total_slots"] != G2_SLOTS or gauges["in_flight_ops"]:
                raise ValueError("The measurement did not isolate one drained KVCR worker")
        if row["metrics"] != case_metrics(before, after):
            raise ValueError("Measured G3 bytes, claim or token accounting differs from the native metrics")
    return capture["rows"]


def summarize(rounds):
    measured = {}
    for size in sorted(set(PREFIX_LENGTHS)):
        pairs = [[rounds[left]["rows"][i]["ttftNs"] / 1e6, rounds[right]["rows"][i]["ttftNs"] / 1e6]
                 for left, right in ((0, 1), (3, 2)) for i, prefix in enumerate(PREFIX_LENGTHS) if prefix == size]
        measured[str(size)] = {"pairsMs": pairs, "restoreMedianMs": median(left for left, _ in pairs),
                               "skipMedianMs": median(right for _, right in pairs),
                               "pairedChangeMs": median(right - left for left, right in pairs),
                               "pairsFasterSkippingDisk": sum(right < left for left, right in pairs)}
    return measured


def inspect(files, job, runtime):
    if (hashlib.sha256(files["inputs.sha256"]).hexdigest() != job["inputManifestSha256"]
            or files["image-sha256.txt"].decode().strip() != runtime["imageSha256"]):
        raise ValueError("The G3 experiment used different sealed inputs or runtime")
    if job["state"] != "COMPLETED" or job["exitCode"] != "0:0":
        return {"kind": KIND, "jobId": job["jobId"], "phase": "serving", "status": "unqualified", "exitCode": job["exitCode"],
                "startedRounds": files["order.txt"].decode().splitlines()}
    if files["order.txt"].decode().splitlines() != [f"{name}:stock" for name in ROUNDS]:
        raise ValueError("The G3 calibration changed its arm order")
    configs, rounds, adapters = [], [], set()
    for name, arm in zip(ROUNDS, ARMS, strict=True):
        if (json.loads(files[f"{name}/probe.json"]) != runtime["observations"]["stock"]
                or b"TRITON_ATTN" not in files[f"{name}/backend.txt"]):
            raise ValueError("The worker did not use the qualified model runtime and attention settings")
        config = json.loads(files[f"{name}/connector.json"])
        [kvcr] = config["kv_connector_extra_config"]["secondary_tiers"]
        if (offload_configuration(config) != G2_SLOTS or kvcr["policy"] != "g3_fifo" or kvcr.pop("g3") != {
                "backend": "POSIX", "capacity_bytes_per_file": G3_SLOTS * BLOCK_BYTES, "paths": [f"/output/{name}/g3.data"]}):
            raise ValueError("Disk and DRAM tier geometry differs from the calibrated G3 workload")
        configs.append(config)
        prefix = "DYNO_LEAN_KVCR_G3_ADMISSION "
        hooks = [json.loads(line.removeprefix(prefix)) for line in files[f"{name}/g3-admission.txt"].decode().splitlines()
                 if line.startswith(prefix)]
        if not hooks or any(item["mode"] != arm or not HEX.fullmatch(item["adapterSha256"]) for item in hooks):
            raise ValueError("The worker did not load the expected G3-only treatment")
        adapters.update(item["adapterSha256"] for item in hooks)
        rounds.append({"arm": arm, "rows": inspect_rows(files, name, arm)})
    if len(adapters) != 1 or any(config != configs[0] for config in configs):
        raise ValueError("Source or serving configuration changed across treatment arms")
    capture = {"kind": KIND, "schemaVersion": 1, "blockBytes": BLOCK_BYTES, "rounds": rounds}
    verdict = checked(capture)
    return {**capture, "jobId": job["jobId"], "adapterSha256": adapters.pop(),
            "filesystem": json.loads(files["storage.json"])["filesystems"][0]["fstype"],
            "scope": "isolated real Dynamo/vLLM returning probes with native key history",
            "phase": "complete", "status": "qualified", "leanVerdict": verdict, "comparisons": summarize(rounds)}


def collect(state):
    return collect_probe(state, kind=KIND, tag="serving-g3", output_tag="g3-returning", files_to_collect=FILES,
                         result_name="order.txt", check=inspect, success_status="qualified", max_size=4_194_304)


def verify_archive(path, receipt, runtime):
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["rawSha256"]:
        raise ValueError("The archived disk-serving capture changed")
    with tarfile.open(path, mode="r:gz") as archive:
        files = {}
        for member in archive:
            if member.name not in FILES or member.name in files or not member.isfile() or member.size > 4_194_304:
                raise ValueError("Unexpected disk-serving evidence member")
            files[member.name] = archive.extractfile(member).read()
    job = {"jobId": receipt["jobId"], "inputManifestSha256": receipt["inputManifestSha256"], **receipt["clusterJob"]}
    checked_receipt = inspect(files, job, runtime)
    if checked_receipt["status"] != "qualified" or any(receipt.get(key) != value for key, value in checked_receipt.items()):
        raise ValueError("The published disk comparison differs from the archived observations")
    return checked_receipt["leanVerdict"]["details"]
