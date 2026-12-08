"""Poll one approved Rubin diagnostic and collect its checked, content-free result."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import sleep

from check import result

SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ProxyCommand=/usr/bin/false")
STAGING_ROOTS = {"rhea": "dyno-lean-rubin-dsv41/runs/rubin-output-controls-",
                 "hecate": "dyno-lean-rubin-output-controls-"}
TERMINAL = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
            "PREEMPTED", "REVOKED", "TIMEOUT"}
ROOT_FILES = ("inputs.sha256", "output-plan.json", "gpus.csv", "input-check.txt", "model-check.txt", "image-check.txt")
ARM_FILES = ("native.jsonl", "trials.jsonl", "gpu-uuids.txt", "probe_results.json", "worker.log", "frontend.log")


def atomic_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    try:
        with open(temporary, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def remote(cluster, command):
    return subprocess.run([*SSH, cluster, command], check=True, text=True, capture_output=True, timeout=45).stdout


def refresh(tracker, checker):
    state = json.loads(tracker.read_bytes())
    job = state["jobId"]
    remote_stage = state["remoteStage"]
    cluster = state["cluster"]
    prefix = STAGING_ROOTS.get(cluster)
    if (prefix is None or not re.fullmatch(r"[0-9]+", job)
            or not re.fullmatch(fr"/lustre/fsw/coreai_comparch_aarwlt/tkhare/{re.escape(prefix)}[0-9a-f]{{12}}", remote_stage)):
        raise ValueError("unexpected Rubin diagnostic identity")
    can_retry_evidence = state.get("state") == "PREEMPTED" and state.get("completedArms") == 2
    if state["collection"] in {"checked", "check_failed"} or (state["collection"] == "job_failed" and not can_retry_evidence):
        return state
    fields = "JobIDRaw,State%40,ExitCode,ElapsedRaw,Account,Partition,NodeList"
    lines = remote(cluster, f"sacct -X -j {job} -n -P -o {fields}").splitlines()
    matches = [line.split("|") for line in lines if line.startswith(job + "|")]
    if not matches:
        return state
    _, slurm, code, elapsed, account, partition, node = matches[0]
    if (account, partition) != (state["account"], state["partition"]):
        raise ValueError("Slurm allocation differs from the sealed submission")
    status = slurm.split()[0]
    remote_job = shlex.quote(f"{remote_stage}/job-{job}")
    arm_count = remote(cluster, f"cd {remote_job} 2>/dev/null || exit 0\n"
                       "for start in 1 2; do\n"
                       'path="start-$start"\n'
                       'if [ -s "$path/trials.jsonl" ] && [ "$(wc -l < "$path/trials.jsonl")" -eq 4 ]; then\n'
                       'printf "%s\\n" "$start"\n'
                       "fi\ndone")
    state.update(state=status, exitCode=code, node=node, elapsedSeconds=int(elapsed), completedArms=len(arm_count.splitlines()),
                 updatedAt=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    recoverable = status == "PREEMPTED" and state["completedArms"] == 2
    if status in TERMINAL and (status, code) != ("COMPLETED", "0:0"):
        state.update(collection="job_failed", reason=f"Slurm ended {status} with exit code {code}")
    atomic_json(tracker, state)
    if (status, code) != ("COMPLETED", "0:0") and not recoverable:
        return state
    stage = Path(state["staging"])
    if sha256((stage / "inputs.sha256").read_bytes()).hexdigest() != state["inputsManifestSha256"]:
        raise ValueError("local staging manifest changed")
    directory = tracker.parent / tracker.stem / job
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    capture = directory / "captures"
    files = [*ROOT_FILES, *(f"start-{start}/{name}" for start in (1, 2) for name in ARM_FILES)]
    if not capture.is_dir():
        with TemporaryDirectory(dir=directory) as tmp:
            temporary = Path(tmp)
            archive = temporary / "captures.tar"
            with archive.open("wb") as stream:
                subprocess.run([*SSH, cluster, f"cd {remote_job} && tar -cf - {' '.join(files)}"],
                               stdout=stream, stderr=subprocess.PIPE, check=True, timeout=120)
            with tarfile.open(archive) as source:
                source.extractall(temporary / f"job-{job}", members=(source.getmember(name) for name in files), filter="data")
            (temporary / f"job-{job}").replace(capture)
    try:
        evidence = result(stage, capture, checker)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        state.update(collection="check_failed", reason=str(error))
    else:
        evidence["job"] = f"job-{job}"
        if recoverable:
            evidence["slurmState"] = status
            evidence["slurmExitCode"] = code
        receipt = directory / "result.json"
        atomic_json(receipt, evidence)
        state.update(collection="checked", result=evidence, resultSha256=sha256(receipt.read_bytes()).hexdigest())
    atomic_json(tracker, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracker", type=Path)
    parser.add_argument("--lean", type=Path, required=True)
    parser.add_argument("--watch", action="store_true", help="poll every 45 seconds through terminal collection")
    args = parser.parse_args()
    previous = None
    while True:
        try:
            snapshot = refresh(args.tracker, args.lean.resolve())
        except (OSError, subprocess.SubprocessError) as error:
            if not args.watch:
                raise
            print(f"Collector retry after {type(error).__name__}", file=sys.stderr, flush=True)
        else:
            display = {key: snapshot[key] for key in ("jobId", "state", "collection", "completedArms")}
            if display != previous:
                print(json.dumps(display), flush=True)
                previous = display
            if not args.watch or snapshot["collection"] in {"checked", "check_failed", "job_failed"}:
                return
        sleep(45)


if __name__ == "__main__":
    main()
