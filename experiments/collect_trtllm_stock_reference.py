"""Collect the sealed GB300 stock reference stability diagnostic."""

import argparse
import fcntl
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from dynosim.capture import sha256
from .campaign_loop import DEFAULT_STATE, ROOT, now, write_json
from .campaign_serving import read
from .collect_conditional_trial import TERMINAL
from .collect_trtllm_prefill_overlap import fetch_artifacts, scheduler_status

EXPERIMENT = "gb300-trtllm-stock-reference-stability"
PLAN_SHA = "b55dc61f033ee1b2686d9a225a0cfd086e75977d3ef2fa2c006de4ce81e54095"
STAGE_MANIFESTS = {
    "6777d500524d7034da8c7d5cac6be6f419a0fa168b9e9f17f23b54be958a819f",
    "2767a1667a85e6513d521d135df34488f72df47f4d17d82bc23b31ffbca62694",
}
COLLECTED = {"checked", "unengaged", "job_failed", "check_failed"}


def verify(job: dict, captures: Path, scratch: Path) -> dict:
    stage = Path(job["staging"])
    if (sha256((stage / "inputs.sha256").read_bytes()) != job["stageManifestSha256"]
            or sha256((stage / "plan.json").read_bytes()) != PLAN_SHA):
        raise ValueError("the sealed stock diagnostic files have changed")
    subprocess.run(["sha256sum", "--strict", "-c", "inputs.sha256"], cwd=stage, check=True,
                   capture_output=True, timeout=30)
    if not captures.is_dir():
        raise ValueError("Slurm finished without a stock diagnostic capture directory")
    check_dir = scratch / "verified"
    shutil.copytree(captures, check_dir)
    checker = ROOT / ".lake/build/bin/dyno-lean"
    if not checker.is_file():
        raise FileNotFoundError(checker)
    command = [sys.executable, "-B", str(stage / "stock_check.py"), str(check_dir), "--checker", str(checker)]
    validated = subprocess.run(command, capture_output=True, text=True, timeout=120,
                               env={**os.environ, "PYTHONPATH": str(stage / "runner")})
    if validated.returncode:
        raise ValueError(f"the stock capture checker rejected the receipt\n{validated.stderr[-2000:]}")
    result = read(check_dir / "checked.json")
    if (result["slurmJobId"] != job["jobId"] or result["planSha256"] != PLAN_SHA
            or result["stageManifestSha256"] != job["stageManifestSha256"]
            or result["node"] not in (job["node"], job["node"] + ".lyris.clusters.nvidia.com")
            or result["sourceOverlapReceiptSha256"] != job["sourceOverlapReceiptSha256"]):
        raise ValueError("the checked stock result differs from the scheduled allocation")
    result.update(collection="unengaged" if result["status"] == "stock-mode-or-load-unqualified" else "checked",
                  completedArms=sum(arm["completed"] == result["loadedOffersPerPhase"] for arm in result["phases"].values()))
    return result


def publish(tracker: Path, job: dict, receipt: Path, result: dict) -> None:
    if (result["kind"] != EXPERIMENT or result["slurmJobId"] != job["jobId"] or result["planSha256"] != PLAN_SHA
            or result["stageManifestSha256"] != job["stageManifestSha256"] or result["collection"] not in COLLECTED):
        raise ValueError("the retained receipt differs from the sealed stock reference trial")
    job.update(collection=result["collection"], resultStatus=result["status"], completedArms=result["completedArms"],
               resultPath=str(receipt), resultSha256=sha256(receipt.read_bytes()), updatedAt=now())
    write_json(tracker, job)


def collect(state: Path) -> None:
    tracker = state / f"{EXPERIMENT}.json"
    job = read(tracker)
    job_id = job.get("jobId")
    if not job_id or job.get("collection") in COLLECTED:
        return
    if not isinstance(job_id, str) or not job_id.isascii() or not job_id.isdecimal():
        raise ValueError("the tracked stock Slurm ID must be numeric")
    output = state / EXPERIMENT / job_id
    output.mkdir(parents=True, exist_ok=True)
    with (output / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        job = read(tracker)
        manifest = job["stageManifestSha256"]
        if (job["jobId"] != job_id or job["cluster"] != "lyris" or manifest not in STAGE_MANIFESTS
                or job["planSha256"] != PLAN_SHA):
            raise ValueError("stock job tracker drifted from the sealed launch")
        if job.get("collection") in COLLECTED:
            return
        retained = output / "results.json"
        terminal = output / "terminal.json"
        for receipt in (retained, terminal):
            if result := read(receipt):
                publish(tracker, job, receipt, result)
                return
        if not (status := scheduler_status(job_id)):
            return
        slurm, code, node = status
        job.update(state=slurm, exitCode=code, node=node, updatedAt=now())
        write_json(tracker, job)
        if slurm not in TERMINAL:
            return
        root = PurePosixPath(job["runtimeRoot"])
        remote = root / f"trtllm-stock-reference-{job_id}"
        remote_stage = root / ("trtllm-stock-reference-" + manifest[:8])
        log = remote_stage / f"slurm-{job_id}.log"
        if (not root.is_relative_to("/lustre/fsw") or ".." in root.parts or str(remote) != job["remoteOutput"]
                or str(remote_stage) != job["remoteStage"] or str(log) != job["remoteStdout"]):
            raise ValueError("stock runtime output paths drifted from the sealed job")
        raw = output / "captures"
        with TemporaryDirectory(dir=output, prefix="collect-") as temporary:
            scratch = Path(temporary)
            if not raw.is_dir():
                fetch_artifacts(remote, log, raw, scratch)
            if (slurm, code) == ("COMPLETED", "0:0"):
                try:
                    result = verify(job, raw, scratch)
                except (KeyError, ValueError) as error:
                    reason, failure = str(error), "check_failed"
                else:
                    write_json(retained, result)
                    publish(tracker, job, retained, result)
                    return
            else:
                reason, failure = f"Slurm ended with {slurm} ({code}).", "job_failed"
            result = {"schemaVersion": 1, "kind": EXPERIMENT, "slurmJobId": job_id, "status": failure,
                      "collection": failure, "completedArms": 0, "node": node, "reason": reason,
                      "planSha256": PLAN_SHA, "stageManifestSha256": manifest}
            write_json(terminal, result)
            publish(tracker, job, terminal, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    collect(parser.parse_args().state.resolve())
