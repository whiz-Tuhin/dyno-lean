"""Collect and independently check the fixed-workload Rubin budget proxy."""

from __future__ import annotations

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import tarfile
import tempfile

from .campaign_loop import DEFAULT_STATE, ROOT, now, write_json


EXPERIMENT = "vera-rubin-batch-budget"
TRACKER = EXPERIMENT + ".json"
STAGE = ROOT / "experiments/ops/vera-rubin/batch-budget"
MANIFEST = "5e8512b4f825bba89459e76a564182a6edba6e9817a80a8e40f631ba7c13815d"
WORKLOAD = "11351ef32c3b6588e31826b062d17cdaa88145dcd87bc1940a4dec5698fc24b3"
REMOTE_STAGE = "/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-rubin-dsv41/runs/rubin-batch-budget-v1-5e8512b4f825bba8"
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ProxyCommand=/usr/bin/false", "rhea")
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "PREEMPTED", "OUT_OF_MEMORY",
            "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "REVOKED"}
COLLECTED = {"checked", "checked_not_engaged", "check_failed", "job_failed"}
JOB_FILES = ("gpus.csv", "image.txt", "image.sha256", "image-check.txt", "model-check.txt", "inputs.sha256",
             "workload.json", "results.json")
ARM_FILES = ("long-context.json", "probe_results.json", "worker.log", "frontend.log", "serve.log", "gpu-uuids.txt",
             "before.prom", "after-near-limit.prom", "after-concurrency.prom")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def capture(directory: Path, job: str) -> None:
    if directory.is_dir():
        return
    folder = f"job-{job}"
    candidates = [f"slurm-{job}.log", *(f"{folder}/{file}" for file in JOB_FILES)]
    for arm in ("1-8192", "2-16384", "3-16384", "4-8192"):
        candidates.extend(f"{folder}/{arm}/{file}" for file in ARM_FILES)
    command = (
        f"cd {shlex.quote(REMOTE_STAGE)} || exit 1; "
        f"set -- {shlex.join(candidates)}; "
        'for file do if test -f "$file"; then printf "%s\\0" "$file"; fi; done '
        '| tar -c --null -T -'
    )
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix="incoming-") as scratch:
        temporary = Path(scratch)
        archive = temporary / "receipts.tar"
        with archive.open("wb") as stream:
            subprocess.run([*SSH, command], stdout=stream, check=True, timeout=150)
        incoming = temporary / "captures"
        incoming.mkdir()
        with tarfile.open(archive) as bundle:
            members = bundle.getmembers()
            if (len({item.name for item in members}) != len(members)
                    or any(not item.isfile() or item.name not in candidates for item in members)):
                raise ValueError("the allocation archive contains unexpected data")
            bundle.extractall(incoming, members=members, filter="data")
        incoming.rename(directory)


def verify(captures: Path, job: str) -> tuple[dict, bytes]:
    directory = captures / f"job-{job}"
    manifest = STAGE / "inputs.sha256"
    if (digest(manifest) != MANIFEST or digest(directory / "inputs.sha256") != MANIFEST
            or digest(directory / "workload.json") != WORKLOAD):
        raise ValueError("the completed allocation differs from the sealed inputs")
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if digest(STAGE / name) != expected:
            raise ValueError(f"the local sealed stage file changed: {name}")
    validator = runpy.run_path(str(STAGE / "verify_pair.py"))["verify"]
    result = validator(directory)
    raw = (directory / "results.json").read_bytes()
    if result["slurmJobId"] != job or raw != (json.dumps(result, indent=2) + "\n").encode():
        raise ValueError("the independently recomputed result differs from the allocation's receipt")
    return result, raw


def collect(state: Path) -> None:
    state = state.resolve()
    tracker = state / TRACKER
    if not tracker.is_file():
        return
    job = json.loads(tracker.read_bytes())
    job_id = job["jobId"]
    if not isinstance(job_id, str) or not re.fullmatch(r"[0-9]+", job_id):
        raise ValueError("the Rubin proxy needs a numeric Slurm job ID")
    directory = state / EXPERIMENT / job_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        job = json.loads(tracker.read_bytes())
        if (job["jobId"] != job_id or job["cluster"] != "rhea" or job["runtimeRoot"] != REMOTE_STAGE
                or job["inputsManifestSha256"] != MANIFEST or job["workloadSha256"] != WORKLOAD):
            raise ValueError("the Rubin proxy tracker differs from the sealed launch")
        if job.get("collection") in COLLECTED:
            return
        fields = "JobIDRaw,State,ExitCode,NodeList,ElapsedRaw,Account,Partition"
        status = subprocess.run([*SSH, f"sacct -X -j {job_id} -n -P -o {fields}"],
                                check=True, capture_output=True, text=True, timeout=30)
        rows = [line.split("|") for line in status.stdout.splitlines() if line.startswith(job_id + "|")]
        if len(rows) != 1:
            return
        _, slurm, exit_code, node, elapsed, account, partition = rows[0]
        if account != job["account"] or partition != job["partition"]:
            raise ValueError("the reported Slurm allocation differs from the sealed placement")
        slurm = slurm.split()[0].rstrip("+")
        job.update(state=slurm, exitCode=exit_code, node=node, elapsedSeconds=int(elapsed), updatedAt=now())
        write_json(tracker, job)
        if slurm not in TERMINAL:
            return
        captures = directory / "captures"
        capture(captures, job_id)
        clean_exit = (slurm, exit_code) == ("COMPLETED", "0:0")
        if not clean_exit and (slurm, exit_code) != ("FAILED", "65:0"):
            job.update(collection="job_failed", updatedAt=now())
            write_json(tracker, job)
            return
        try:
            result, raw = verify(captures, job_id)
            if result["stepEngagementPassed"] != clean_exit:
                raise ValueError("the recorded engagement disposition disagrees with Slurm's exit code")
        except (OSError, KeyError, TypeError, ValueError) as error:
            write_json(directory / "error.json", {"message": str(error)})
            job.update(collection="check_failed", updatedAt=now())
            write_json(tracker, job)
            return
        checked = directory / "checked"
        checked.mkdir(exist_ok=True)
        write_json(checked / "results.json", result)
        flags = ("stepEngagementPassed", "visibleOutputsMatched", "reportedKvCapacityMatched")
        job.update({key: result[key] for key in flags})
        job.update(collection="checked" if clean_exit else "checked_not_engaged", completedArms=len(result["arms"]),
                   resultSha256=sha256(raw).hexdigest(), updatedAt=now())
        write_json(tracker, job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    collect(parser.parse_args().state)
