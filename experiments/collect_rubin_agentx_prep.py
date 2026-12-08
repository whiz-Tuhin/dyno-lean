"""Collect the offline ARM64 AgentX runtime and Weka validation on Hecate."""

from __future__ import annotations

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import runpy
import shlex
import subprocess
import tarfile
import tempfile
import zipfile

from .campaign_loop import DEFAULT_STATE, ROOT, now, write_json


EXPERIMENT = "vera-rubin-agentx-prep"
TRACKER = EXPERIMENT + ".json"
STAGE = ROOT / "experiments/ops/vera-rubin/agentx-prep"
SEALED_TRACKER = STAGE / "hecate-arm-tracker.json"
MANIFEST = "e47bd9ab5d162e994d4fb5df94725de04149be6bb61ea3bb5045284c8a32000f"
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7", "-o", "ProxyCommand=/usr/bin/false", "hecate")
WHEEL = "wheels/crick-0.0.8-cp312-cp312-linux_aarch64.whl"
JOB_FILES = ("crick-wheel.sha256", "image-check.txt", "input-check.txt", "prepare.log", "preflight.json",
             "requirements-runtime.txt", "status.txt", WHEEL)
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "PREEMPTED", "OUT_OF_MEMORY",
            "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "REVOKED"}
COLLECTED = {"checked", "check_failed", "job_failed"}


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def capture(directory: Path, stage: str, job: str) -> None:
    if directory.is_dir():
        return
    candidates = [f"slurm-{job}.out", *(f"job-{job}/{name}" for name in JOB_FILES)]
    command = (
        f"cd {shlex.quote(stage)} || exit 1; set -- {shlex.join(candidates)}; "
        'for file do if test -f "$file"; then printf "%s\\0" "$file"; fi; done | tar -c --null -T -'
    )
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix="incoming-") as scratch:
        incoming = Path(scratch) / "captures"
        incoming.mkdir()
        archive = Path(scratch) / "receipts.tar"
        with archive.open("wb") as stream:
            subprocess.run([*SSH, command], stdout=stream, check=True, timeout=90)
        with tarfile.open(archive) as bundle:
            members = bundle.getmembers()
            if (len({item.name for item in members}) != len(members)
                    or any(not item.isfile() or item.name not in candidates for item in members)):
                raise ValueError("the preparation archive contains unexpected data")
            bundle.extractall(incoming, members=members, filter="data")
        incoming.rename(directory)


def verify(directory: Path, tracker: dict) -> dict:
    manifest = STAGE / "inputs.sha256"
    if digest(manifest) != MANIFEST:
        raise ValueError("the AgentX preparation manifest changed")
    for row in manifest.read_text().splitlines():
        expected, name = row.split(maxsplit=1)
        if len(Path(name).parts) == 1 and digest(STAGE / name) != expected:
            raise ValueError(f"the local preparation input changed: {name}")
    profile = runpy.run_path(str(STAGE / "profile.py"))
    evidence = json.loads((directory / "preflight.json").read_bytes())
    checkpoint = json.loads((STAGE / "checkpoint.lock.json").read_bytes())["files"]
    if (evidence["binary"] != profile["HARNESS"] or evidence["effective"] != profile["CANONICAL"]
            or evidence["agentx_loader"] != "SemiAnalysisCCTracesWekaLoader" or evidence["agentx_traces"] != 393
            or evidence["dataset_revision"] != tracker["wekaRevision"] or evidence["checkpoint_sha256"] != checkpoint
            or evidence["tokenizer_probe_ids"] != [35, 9305, 5118]):
        raise ValueError("the native loader did not validate the entire pinned AgentX workload and checkpoint")
    log = (directory / "prepare.log").read_text()
    markers = ("arch=aarch64", "Python 3.12", "No broken requirements found.", "crick_0.0.8_native_tdigest_median=3.0")
    if (not all(marker in log for marker in markers)
            or (directory / "status.txt").read_text().strip() != "status=PASS"
            or "inputs.sha256: OK" not in (directory / "input-check.txt").read_text()
            or not (directory / "image-check.txt").read_text().strip().endswith(": OK")):
        raise ValueError("the allocation did not attest native architecture, exact inputs and offline dependencies")
    wheel = directory / WHEEL
    wheel_hash = digest(wheel)
    requirements = (directory / "requirements-runtime.txt").read_text().splitlines()
    expected = (STAGE / "requirements-cp312-linux-aarch64.txt").read_text().splitlines()
    if ((directory / "crick-wheel.sha256").read_text().strip() != f"{wheel_hash}  {wheel.name}"
            or requirements != [*expected, f"crick==0.0.8 --hash=sha256:{wheel_hash}"]):
        raise ValueError("the native wheel or installed runtime lock differs from its receipt")
    with zipfile.ZipFile(wheel) as archive:
        with archive.open("crick/tdigest.cpython-312-aarch64-linux-gnu.so") as extension:
            header = extension.read(20)
    if not header.startswith(b"\x7fELF\x02\x01") or int.from_bytes(header[18:20], "little") != 183:
        raise ValueError("the TDigest extension is missing a 64-bit ARM ELF header")
    return {"crickWheelSha256": wheel_hash, "traceCount": evidence["agentx_traces"], "agentxVersion": evidence["binary"]}


def collect(state: Path) -> None:
    state = state.resolve()
    tracker = state / TRACKER
    if not tracker.is_file():
        return
    sealed = json.loads(SEALED_TRACKER.read_bytes())
    job, stage = sealed["jobId"], sealed["stage"]
    directory = state / EXPERIMENT / job
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        current = json.loads(tracker.read_bytes())
        if any(current.get(key) != value for key, value in sealed.items()) or sealed["inputsSha256"] != MANIFEST:
            raise ValueError("the ARM preparation tracker differs from the sealed allocation")
        if current.get("collection") in COLLECTED:
            return
        fields = "JobIDRaw,State,ExitCode,NodeList,ElapsedRaw,Account,Partition,ReqTRES"
        command = (
            f"cd {shlex.quote(stage)} && test $(cat slurm-job.txt) = {shlex.quote(job)} && "
            f"printf '%s  inputs.sha256\\n' {shlex.quote(MANIFEST)} | sha256sum -c >/dev/null && "
            f"sacct -X -j {shlex.quote(job)} -n -P -o {fields}"
        )
        status = subprocess.run([*SSH, command], check=True, capture_output=True, text=True, timeout=30)
        rows = [row.split("|") for row in status.stdout.splitlines() if row.startswith(job + "|")]
        if len(rows) != 1:
            return
        _, slurm, exit_code, node, elapsed, account, partition, resources = rows[0]
        if (account != sealed["account"] or partition != sealed["partition"]
                or set(resources.split(",")) != {"cpu=4", "mem=64G", "node=1"}):
            raise ValueError("the reported preparation allocation differs from the sealed CPU-only request")
        slurm = slurm.split()[0].rstrip("+")
        current.update(state=slurm, exitCode=exit_code, node=node, elapsedSeconds=int(elapsed), requestTRES=resources,
                       updatedAt=now())
        write_json(tracker, current)
        if slurm not in TERMINAL:
            return
        captures = directory / "captures"
        capture(captures, stage, job)
        if (slurm, exit_code) != ("COMPLETED", "0:0"):
            current.update(collection="job_failed", updatedAt=now())
            write_json(tracker, current)
            return
        try:
            result = verify(captures / f"job-{job}", sealed)
        except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as error:
            write_json(directory / "error.json", {"message": str(error)})
            current.update(collection="check_failed", updatedAt=now())
            write_json(tracker, current)
            return
        checked = directory / "checked"
        checked.mkdir(exist_ok=True)
        receipt = checked / "results.json"
        write_json(receipt, {**sealed, **result, "kind": EXPERIMENT, "slurmJobId": job})
        current.update(result, collection="checked", resultSha256=digest(receipt), updatedAt=now())
        write_json(tracker, current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    collect(parser.parse_args().state)
