"""Collect the fixed-seed Rubin scheduler diagnostic from its sealed packet."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from time import sleep

from dynosim.capture import sha256
from .campaign_loop import DEFAULT_STATE, now, write_json


TRACKER = "vera-rubin-fixed-seed-issued"
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ProxyCommand=/usr/bin/false", "hecate")
TERMINAL = {"COMPLETED", "PREEMPTED", "CANCELLED", "TIMEOUT", "FAILED", "NODE_FAIL", "BOOT_FAIL",
            "OUT_OF_MEMORY", "DEADLINE", "REVOKED"}
ROOT_FILES = ("inputs.sha256", "diagnostic.json", "gpus.csv", "input-check.txt", "image-check.txt", "model-check.txt")
ARM_FILES = ("worker.log", "frontend.log", "imports.json", "gpu-uuids.txt", "probe_results.json", "offer.json",
             "native.jsonl", "before.prom", "after.prom")


def collect(state: Path) -> dict:
    tracker = state / f"{TRACKER}.json"
    if not tracker.is_file():
        return {}
    job = json.loads(tracker.read_bytes())
    if job["collection"] != "pending":
        return job
    identifier, remote_stage = job["jobId"], job["remoteStage"]
    if not re.fullmatch(r"[0-9]+", identifier) or not re.fullmatch(
            r"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-rubin-fixed-seed-issued-[0-9a-f]{12}", remote_stage):
        raise ValueError("unexpected fixed-seed Rubin allocation identity")
    records = subprocess.run([*SSH, f"sacct -X -j {identifier} -n -P -o JobIDRaw,State,ExitCode,NodeList,Account,Partition"],
                             capture_output=True, text=True, check=True, timeout=60).stdout
    rows = [line.split("|") for line in records.splitlines() if line.startswith(identifier + "|")]
    if len(rows) != 1:
        return job
    _, status, exit_code, node, account, partition = rows[0]
    if (account, partition) != (job["account"], job["partition"]):
        raise ValueError("fixed-seed Rubin allocation differs from the tracked submission")
    status = status.split()[0].rstrip("+")
    job.update(state=status, node=node, exitCode=exit_code, updatedAt=now())
    write_json(tracker, job)
    if status not in TERMINAL:
        return job

    remote_job = f"{remote_stage}/job-{identifier}"
    off = [f"off/{name}" for name in ARM_FILES]
    on = [f"on/{name}" for name in (*ARM_FILES, "schedule.json")]
    conditions = [("off", off), ("on", on)]
    checks = "\n".join(f"if {' && '.join(f'test -s {name}' for name in names)}; then printf '%s\\n' {mode}; fi"
                       for mode, names in conditions)
    completed = subprocess.run([*SSH, f"cd {remote_job} 2>/dev/null || exit 0\n{checks}"],
                               capture_output=True, text=True, check=True, timeout=60).stdout.splitlines()
    if "off" not in completed:
        job.update(collection="job_failed", reason=f"Slurm ended {status} before a complete uninstrumented start")
        write_json(tracker, job)
        return job
    stage = Path(job["staging"])
    if sha256((stage / "inputs.sha256").read_bytes()) != job["inputsManifestSha256"]:
        raise ValueError("fixed-seed Rubin packet changed")
    directory = state / TRACKER / identifier
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    capture = directory / "captures"
    files = [*ROOT_FILES, *off, *(on if "on" in completed else ())]
    with TemporaryDirectory(dir=directory) as temporary:
        folder = Path(temporary)
        if not capture.exists():
            archive = folder / "capture.tar"
            with archive.open("wb") as stream:
                subprocess.run([*SSH, f"cd {remote_job} && tar -cf - {' '.join(files)}"],
                               stdout=stream, stderr=subprocess.PIPE, timeout=120, check=True)
            collected = folder / "captures"
            with tarfile.open(archive) as bundle:
                bundle.extractall(collected, members=[bundle.getmember(name) for name in files], filter="data")
            collected.rename(capture)
        mode = "on" if "on" in completed else "off"
        checked = subprocess.run(["python3", "-B", stage / "check.py", stage, capture, mode],
                                 capture_output=True, text=True, timeout=90)
        if checked.returncode:
            job.update(collection="check_failed", reason="\n".join(checked.stderr.strip().splitlines()[-1:]))
        else:
            result = json.loads(checked.stdout)
            result.update(slurmJobId=identifier, slurmState=status, slurmExitCode=exit_code)
            receipt = directory / "result.json"
            write_json(receipt, result)
            job.update(collection="checked" if mode == "on" else "checked_partial",
                       result=result, resultSha256=sha256(receipt.read_bytes()))
        write_json(tracker, job)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        try:
            item = collect(DEFAULT_STATE)
            if not args.watch or not item or item["collection"] != "pending":
                print(json.dumps({key: item[key] for key in ("jobId", "state", "collection") if key in item}))
                break
        except (OSError, subprocess.SubprocessError) as error:
            if not args.watch:
                raise
            print(f"Fixed-seed Rubin collection deferred ({type(error).__name__}).", flush=True)
        sleep(45)
