"""Collect the sealed ABBA allocation without launching its opposite-order replication."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess

from dynosim.capture import sha256
from .campaign_loop import ROOT, now, write_json

EXPERIMENT = "gb300-conditional-routes"
TRACKER = EXPERIMENT + ".json"
JOB = "4083256"
PLAN = "fa6c0378cc20b717b43cbbeee5daf938778c71508d886cafd4b2544b712dd154"
MANIFEST = "74d1ee7ca851d1b601beb41e39097978646357221c7fbb47a73da65b434b3a29"
TERMINAL = {"COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "PREEMPTED", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "REVOKED"}


def collect(state: Path) -> None:
    state = state.resolve()
    tracker = state / TRACKER
    if not tracker.is_file():
        return
    output = state / EXPERIMENT / JOB
    output.mkdir(parents=True, exist_ok=True)
    with (output / "monitor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        job = json.loads(tracker.read_bytes())
        if (job["jobId"] != JOB or job["planSha256"] != PLAN or job["inputsManifestSha256"] != MANIFEST):
            raise ValueError("conditional collector expected the sealed ABBA submission")
        if job.get("collection") in ("checked", "check_failed", "job_failed"):
            return
        stage = Path(job["staging"])
        if sha256((stage / "inputs.sha256").read_bytes()) != MANIFEST or sha256((stage / "abba.json").read_bytes()) != PLAN:
            raise ValueError("conditional stage or ABBA plan changed")
        result_path = output / "checked/results.json"
        if not result_path.exists():
            status = subprocess.run(["ssh", "-o", "BatchMode=yes", "lyris-campaign",
                                     f"sacct -X -j {JOB} -n -P -o JobIDRaw,State,ExitCode"],
                                    check=True, capture_output=True, text=True, timeout=90)
            rows = [line.split("|") for line in status.stdout.splitlines() if line.startswith(JOB + "|")]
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
            command = ["bash", str(ROOT / "experiments/ops/collect_gb300_conditional_routes.sh"), JOB, str(stage), str(state)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=240)
            if result.returncode == 65:
                write_json(output / "error.json", {"message": result.stderr[-3000:]})
                job.update(collection="check_failed", updatedAt=now())
                write_json(tracker, job)
                return
            result.check_returncode()
        raw = result_path.read_bytes()
        retained = json.loads(raw)
        if (retained["kind"] != "gb300-conditional-route-trial" or str(retained["slurmJobId"]) != JOB
                or retained["planSha256"] != PLAN or retained["sequence"] != "abba"
                or retained["serving"]["leanVerdict"]["reason"] != "replicated_router_ledgers_conform"):
            raise ValueError("retained comparison differs from the checked ABBA job")
        job.update(state="COMPLETED", collection="checked", completedArms=len(retained["serving"]["arms"]),
                   resultSha256=sha256(raw), bothBranchesInEachCandidate=retained["bothBranchesInEachCandidate"],
                   positiveInBothOrders=retained["positiveInBothOrders"], pairedDifferences=retained["pairedDifferences"],
                   updatedAt=now())
        write_json(tracker, job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=ROOT / ".lake/agent-campaign")
    collect(parser.parse_args().state)
