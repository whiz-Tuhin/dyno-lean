"""Collect the two sealed conditional-routing allocations."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess

from dynosim.capture import sha256
from .campaign_loop import ROOT, now, write_json

EXPERIMENT = "gb300-conditional-routes"
TRACKER = EXPERIMENT + ".json"
REPEAT_TRACKER = EXPERIMENT + "-repeat.json"
TRIALS = {
    "abba": (TRACKER, "fa6c0378cc20b717b43cbbeee5daf938778c71508d886cafd4b2544b712dd154"),
    "baab": (REPEAT_TRACKER, "8c9820a3eee862c2dbad20bb69ebbd2f153cf3047f2f4a052c0aeec8013d2c8b"),
}
MANIFEST = "74d1ee7ca851d1b601beb41e39097978646357221c7fbb47a73da65b434b3a29"
TERMINAL = {"COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "PREEMPTED", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "REVOKED"}


def collect(state: Path) -> None:
    state = state.resolve()
    for sequence, (filename, plan_sha) in TRIALS.items():
        try:
            collect_trial(state, sequence, state / filename, plan_sha)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            print(f"Conditional routing {sequence.upper()} collection deferred ({type(error).__name__}).", flush=True)


def collect_trial(state: Path, sequence: str, tracker: Path, plan_sha: str) -> None:
    if not tracker.is_file():
        return
    job = json.loads(tracker.read_bytes())
    job_id = job["jobId"]
    if not isinstance(job_id, str) or not job_id.isascii() or not job_id.isdecimal():
        raise ValueError("Conditional routing tracker requires a numeric Slurm job ID.")
    output = state / EXPERIMENT / job_id
    output.mkdir(parents=True, exist_ok=True)
    with (output / "monitor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        job = json.loads(tracker.read_bytes())
        if (job["jobId"] != job_id or job["sequence"] != sequence or job["planSha256"] != plan_sha
                or job["inputsManifestSha256"] != MANIFEST):
            raise ValueError(f"Conditional routing tracker does not match the sealed {sequence.upper()} submission.")
        if job.get("collection") in ("checked", "check_failed", "job_failed"):
            return
        stage = Path(job["staging"])
        if (sha256((stage / "inputs.sha256").read_bytes()) != MANIFEST
                or sha256((stage / f"{sequence}.json").read_bytes()) != plan_sha):
            raise ValueError("The conditional routing stage or plan changed.")
        result_path = output / "checked/results.json"
        if not result_path.exists():
            status = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ProxyCommand=/usr/bin/false",
                                     "lyris-campaign", f"sacct -X -j {job_id} -n -P -o JobIDRaw,State,ExitCode"],
                                    check=True, capture_output=True, text=True, timeout=90)
            rows = [line.split("|") for line in status.stdout.splitlines() if line.startswith(job_id + "|")]
            if len(rows) != 1:
                return
            _, slurm, exit_code = rows[0]
            slurm = slurm.split()[0].rstrip("+")
            job.update(state=slurm, exitCode=exit_code, updatedAt=now())
            if slurm not in TERMINAL:
                write_json(tracker, job)
                return
            if (slurm, exit_code) != ("COMPLETED", "0:0"):
                job["collection"] = "job_failed"
                write_json(tracker, job)
                return
            write_json(tracker, job)
            command = ["bash", str(ROOT / "experiments/ops/collect_gb300_conditional_routes.sh"), job_id, str(stage), str(state)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=240)
            if result.returncode == 65:
                write_json(output / "error.json", {"message": result.stderr[-3000:]})
                job.update(collection="check_failed", updatedAt=now())
                write_json(tracker, job)
                return
            result.check_returncode()
        raw = result_path.read_bytes()
        retained = json.loads(raw)
        verdict = retained["serving"]["leanVerdict"]
        if (retained["kind"] != "gb300-conditional-route-trial" or str(retained["slurmJobId"]) != job_id
                or retained["planSha256"] != plan_sha or retained["sequence"] != sequence
                or verdict.get("reason") != "replicated_router_ledgers_conform" or verdict.get("status") != "accepted"):
            raise ValueError("The retained result does not match the sealed conditional routing allocation.")
        job.update(state="COMPLETED", collection="checked", completedArms=len(retained["serving"]["arms"]),
                   resultSha256=sha256(raw), bothBranchesInEachCandidate=retained["bothBranchesInEachCandidate"],
                   positiveInBothOrders=retained["positiveInBothOrders"], pairedDifferences=retained["pairedDifferences"],
                   updatedAt=now())
        write_json(tracker, job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=ROOT / ".lake/agent-campaign")
    collect(parser.parse_args().state)
