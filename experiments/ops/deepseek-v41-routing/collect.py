"""Track the registered Lyris job and check its routing receipt after completion."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess


TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL"}


def remote(*args):
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7", "lyris-campaign", shlex.join(args)]
    return subprocess.run(command, capture_output=True, text=True, timeout=40, check=True).stdout


def check_receipt(receipt):
    workers = receipt["workerIds"]
    choices = receipt["sessionRoutes"]
    if (receipt["kind"] != "deepseek-v41-flash-two-worker-routing-qualification"
            or len(workers) != 2 or any(type(worker) is not int or worker < 1 for worker in workers)
            or len(set(workers)) != 2 or workers != receipt["directRoutes"]
            or len(choices) != 4 or receipt["completed"] != 10
            or any(row["firstWorkerId"] not in workers or row["returnWorkerId"] != row["firstWorkerId"] for row in choices)):
        raise ValueError("Two-worker routing receipt failed the fixed request contract")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id", type=int)
    parser.add_argument("stage", type=Path)
    parser.add_argument("tracker", type=Path)
    args = parser.parse_args()
    job = str(args.job_id)
    if args.tracker.exists():
        previous = json.loads(args.tracker.read_text())
        if previous["jobId"] == job and previous.get("finished"):
            return
    records = remote("sacct", "-X", "-n", "-P", "-j", job, "-o", "JobID,State,ExitCode,Reason")
    rows = [line.split("|") for line in records.splitlines()]
    entry = next((row for row in rows if row[0] == job), None)
    if entry is None:
        return
    state = entry[1].split()[0].rstrip("+")
    tracker = {"jobId": job, "state": state, "exitCode": entry[2], "reason": entry[3],
               "updatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "finished": state in TERMINAL, "collection": "pending", "cluster": "Lyris"}
    if state == "PENDING":
        reason = remote("squeue", "-h", "-j", job, "-o", "%r").strip()
        if reason:
            tracker["reason"] = reason
    if state == "COMPLETED":
        receipt = json.loads(remote("cat", str(args.stage / f"job-{job}" / "checked.json")))
        check_receipt(receipt)
        tracker.update(collection="checked", completedRequests=10, directWorkers=2, retainedSessions=4)
        path = args.tracker.parent / "deepseek-v41-routing" / f"{job}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"slurmJobId": job, **receipt}, indent=2) + "\n")
    elif state in TERMINAL:
        tracker["collection"] = "failed"
    temp = args.tracker.with_suffix(".tmp")
    temp.write_text(json.dumps(tracker, indent=2) + "\n")
    temp.replace(args.tracker)


if __name__ == "__main__":
    main()
