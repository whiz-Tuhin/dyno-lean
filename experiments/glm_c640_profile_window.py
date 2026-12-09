"""Check worker-relative Nsight delays against the archived GLM c640 traffic window."""

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import re
from zipfile import ZipFile

from dynosim.capture import json_bytes
from .audit_glm_c640 import PROFILE_WINDOW, load_one, sha256


NS = 1_000_000_000
REFERENCE = Path(__file__).with_name("results") / "glm-c640-prefill-attribution-qualification.json"
BOOT = re.compile(r"^\[(\d{2}/\d{2}/\d{4}-\d{2}:\d{2}:\d{2})\].*Starting TensorRT LLM init\.")


def startup_seconds(path):
    with path.open(errors="replace") as log:
        for line in log:
            if match := BOOT.match(line):
                instant = datetime.strptime(match[1], "%m/%d/%Y-%H:%M:%S").replace(tzinfo=timezone.utc)
                return int(instant.timestamp())
    raise ValueError(f"missing TensorRT-LLM startup in {path.name}")


def window_bounds(plan, delay, duration):
    if (type(delay) is not int or type(duration) is not int or delay < 0 or duration <= 0
            or plan.get("kind") != "glm-c640-profile-window"
            or plan.get("archivedJobId") != "48819" or plan.get("concurrency") != 640):
        raise ValueError("expected an archived c640 profile window and valid delay and duration")
    slurm_start = plan["slurmStartUnixNs"]
    start, end = plan["measuredStartUnixNs"], plan["measuredEndUnixNs"]
    startup = plan["firstEngineInitUnixNs"]
    if (set(startup) != {"0", "1", "2", "3"} or not slurm_start < start < end
            or any(not slurm_start <= worker < start for worker in startup.values())):
        raise ValueError("invalid recorded startup or profile timeline")
    return {key: [slurm_start + delay * NS - start, value + (delay + duration) * NS - start]
            for key, value in startup.items()}


def check_profile_window(plan, delay, duration):
    bounds = window_bounds(plan, delay, duration)
    measured = plan["measuredEndUnixNs"] - plan["measuredStartUnixNs"]
    if (delay, duration) != (plan["delaySecs"], plan["durationSecs"]) or any(
            earliest < 0 or latest > measured for earliest, latest in bounds.values()):
        raise ValueError("the worker-relative capture does not fit entirely in archived measured traffic")
    return bounds


def plan_from_archive(archive, delay, duration, earlier_delay):
    reference = json.loads(REFERENCE.read_bytes())
    client, job_file = archive / "client.zip", archive / "job.zip"
    digests = {"client": sha256(client), "job": sha256(job_file)}
    if any(digest != reference["archivedInputSha256"][key] for key, digest in digests.items()):
        raise ValueError("expected the pinned c640 client and job reports")
    job = load_one(job_file)
    with ZipFile(client) as bundle:
        traffic = json.loads(bundle.read(PROFILE_WINDOW), parse_float=Decimal)
    profile_start = round(traffic["benchmark_start_time_unix"] * NS)
    profile_end = round(traffic["benchmark_end_time_unix"] * NS)
    slurm_start = round(datetime.fromisoformat(job["slurm_started_at"]).timestamp() * NS)
    slurm_end = round(datetime.fromisoformat(job["slurm_ended_at"]).timestamp() * NS)
    if (job["outcome"] != "success" or job["conc"] != traffic["max_concurrency"]
            or traffic["completed"] != reference["archivedProfiledRequests"]
            or not slurm_start <= profile_start < profile_end <= slurm_end):
        raise ValueError("archived client and Slurm reports do not reconcile")

    logs = sorted((archive / "extracted").glob("*_prefill_w?.out"))
    worker_logs = {file.stem[-1]: file for file in logs}
    if len(logs) != 4 or set(worker_logs) != {"0", "1", "2", "3"}:
        raise ValueError("expected one startup log for each of four prefill workers")
    result = {"schemaVersion": 1, "kind": "glm-c640-profile-window", "archivedJobId": str(job["slurm_job_id"]),
              "concurrency": job["conc"], "archiveProfiledOffers": traffic["completed"], "archivedInputSha256": digests,
              "prefillLogSha256": {key: sha256(path) for key, path in worker_logs.items()},
              "slurmStartUnixNs": slurm_start, "measuredStartUnixNs": profile_start, "measuredEndUnixNs": profile_end,
              "firstEngineInitUnixNs": {key: startup_seconds(path) * NS for key, path in worker_logs.items()},
              "delaySecs": delay, "durationSecs": duration}
    result["boundsRelativeToMeasuredStartNs"] = check_profile_window(result, delay, duration)
    if earlier_delay is not None:
        result["earlierDraft"] = {"delaySecs": earlier_delay,
                                  "boundsRelativeToMeasuredStartNs": window_bounds(result, earlier_delay, duration)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--delay-secs", type=int, required=True)
    parser.add_argument("--duration-secs", type=int, required=True)
    parser.add_argument("--earlier-delay-secs", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(plan_from_archive(args.archive, args.delay_secs, args.duration_secs,
                                                         args.earlier_delay_secs)))
