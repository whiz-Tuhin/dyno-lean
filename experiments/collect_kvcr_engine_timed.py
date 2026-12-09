"""Recheck paired Rubin KVCR latency and goodput from all native engine rounds."""

import csv
import hashlib
import json
import re
import subprocess
import tarfile
from io import BytesIO
from statistics import median

from .campaign_loop import now, write_json
from .collect_kvcr_engine_calibration import TRACKER as CALIBRATION
from .collect_kvcr_serving_arm64 import SSH
from .collect_kvcr_serving_arm64 import TRACKER as RUNTIME
from .collect_rubin_fixed_seed import TERMINAL
from .kvcr_engine_timed import (
    OFFERS,
    RATE,
    RESPONSE_SLO_NS,
    TIMED_ARMS,
    TTFT_SLO_NS,
    inspect_round,
)
from .kvcr_serving_pressure import HEX

TRACKER = "kvcr-engine-timed"
METRICS = ("offerTtftP90Ms", "offerCompletionP90Ms", "goodputPerAllocatedGpuSecond")
FILES = ("probe.json", "connector.json", "before.prom", "after.prom", "backend.txt", "timed-offers.json", "metric-delta.json")


def summarize(rounds, mode):
    if [record["arm"] for record in rounds] != list(TIMED_ARMS[mode]):
        raise ValueError("Timed round order did not match the sealed crossover")
    quality = rounds[0]["quality"]
    if any(record["quality"] != quality for record in rounds):
        raise ValueError("The streamed output token IDs or offered request bytes changed between rounds")

    def comparison(left, right):
        change = {key: (right[key] / left[key] - 1) * 100 if left[key] else None for key in METRICS}
        return {"parentRound": left["round"], "comparisonRound": right["round"], "candidateChangePercent": change}

    if mode == "abba":
        control = comparison(rounds[0], rounds[1])
        pairs = [comparison(rounds[2], rounds[3]), comparison(rounds[5], rounds[4])]
    else:
        control = None
        pairs = [comparison(rounds[1], rounds[0]), comparison(rounds[2], rounds[3])]

    def median_change(key):
        values = [row["candidateChangePercent"][key] for row in pairs]
        return None if None in values else median(values)

    return {"sameBuildControl": control, "pairs": pairs,
            "medianPairedChangePercent": {key: median_change(key) for key in METRICS},
            "exactOutputLedgersMatched": True,
            "matchedNativeWrites": len({(row["nativeG2FillBlocks"], row["nativeTierWriteBytes"]) for row in rounds}) == 1,
            "rounds": [{key: value for key, value in row.items() if key != "quality"} for row in rounds]}


def check_capture(directory, job, runtime, calibration):
    manifest = (directory / "inputs.sha256").read_bytes()
    if (hashlib.sha256(manifest).hexdigest() != job["inputManifestSha256"]
            or (directory / "image-sha256.txt").read_text().strip() != runtime["imageSha256"]
            or calibration["slurmJobId"] != job["calibrationJobId"] or calibration["qualified"] is not True
            or calibration["imageSha256"] != runtime["imageSha256"]):
        raise ValueError("The timed capture changed its calibrated runtime or sealed inputs")
    with (directory / "gpus.csv").open() as gpu_info:
        gpus = list(csv.reader(gpu_info))
    if len(gpus) != job["allocatedGpuCount"] or len({row[1].strip() for row in gpus}) != len(gpus):
        raise ValueError("The timed capture does not identify all distinct allocated GPUs")
    mode = job["mode"]
    rounds = []
    configs = []
    for ordinal, mount in enumerate(TIMED_ARMS[mode], start=1):
        path = directory / f"round-{ordinal}"
        configs.append((path / "connector.json").read_bytes())
        rounds.append({**inspect_round(path, runtime["observations"][mount], len(gpus)), "arm": mount, "round": ordinal})
    if len(set(configs)) != 1:
        raise ValueError("KV cache configuration changed between timed rounds")
    return {"schemaVersion": 1, "kind": TRACKER, "slurmJobId": job["jobId"], "mode": mode,
            "runtimeJobId": job["runtimeJobId"], "calibrationJobId": job["calibrationJobId"],
            "allocatedGpuCount": len(gpus), "observedGpuCount": 1, "offeredRps": RATE, "offersPerRound": OFFERS,
            "ttftSloNs": TTFT_SLO_NS, "responseSloNs": RESPONSE_SLO_NS, **summarize(rounds, mode)}


def collect(state, mode):
    tracker = state / f"{TRACKER}-{mode}.json"
    if not tracker.is_file():
        return
    job = json.loads(tracker.read_bytes())
    if job.get("collection") != "pending":
        return
    job_id, digest = job["jobId"], job["inputManifestSha256"]
    if job["cluster"] != "rhea" or job["mode"] != mode or not re.fullmatch(r"\d+", job_id) or not HEX.fullmatch(digest):
        raise ValueError("Unexpected timed calibration job identity")
    if job["state"] not in TERMINAL:
        query = f"sacct -X -j {job_id} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition"
        rows = subprocess.check_output([*SSH, query], timeout=15, text=True).splitlines()
        matching = [value for value in rows if value.startswith(job_id + "|")]
        if len(matching) != 1:
            return
        [row] = matching
        _, status, code, node, account, partition = row.split("|")
        if (account, partition) != (job["account"], job["partition"]):
            raise ValueError("Timed job used a different Slurm account or partition")
        job.update(state=status.split()[0].rstrip("+"), exitCode=code, node=node, updatedAt=now())
        write_json(tracker, job)
    if job["state"] not in TERMINAL:
        return
    if job["state"] != "COMPLETED" or job["exitCode"] != "0:0":
        job.update(collection="job_failed")
        write_json(tracker, job)
        return

    stage = f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-kvcr-timed-{digest[:12]}/{mode}-{job_id}"
    names = ["inputs.sha256", "image-sha256.txt", "gpus.csv", "order.txt",
             *(f"round-{i}/{name}" for i in range(1, len(TIMED_ARMS[mode]) + 1) for name in FILES)]
    directory = state / TRACKER / job_id
    directory.mkdir(parents=True, exist_ok=True)
    raw = subprocess.check_output([*SSH, f"cd {stage} && tar cf - {' '.join(names)}"], timeout=35)
    with tarfile.open(fileobj=BytesIO(raw), mode="r:") as archive:
        for name in names:
            entry = archive.getmember(name)
            if not entry.isfile() or entry.size > 4 * 1024 * 1024:
                raise ValueError("Unexpected timed serving artifact type or size")
            target = directory / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(archive.extractfile(entry).read())
    if (directory / "order.txt").read_text().splitlines() != [
        f"round-{index}:{arm}" for index, arm in enumerate(TIMED_ARMS[mode], start=1)
    ]:
        raise ValueError("Recorded native round order differs from the sealed plan")
    runtime = json.loads((state / RUNTIME / job["runtimeJobId"] / "result.json").read_bytes())
    calib_path = state / CALIBRATION / job["calibrationJobId"] / "result.json"
    calibration = json.loads(calib_path.read_bytes())
    try:
        checked = check_capture(directory, job, runtime, calibration)
    except (ValueError, subprocess.CalledProcessError) as error:
        job.update(collection="unqualified", reason=str(error))
    else:
        checked["nativeArchiveSha256"] = hashlib.sha256(raw).hexdigest()
        (directory / "native.tar").write_bytes(raw)
        write_json(directory / "result.json", checked)
        job.update(collection="checked", resultSha256=hashlib.sha256((directory / "result.json").read_bytes()).hexdigest())
    write_json(tracker, job)
