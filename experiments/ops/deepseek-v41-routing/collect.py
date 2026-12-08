"""Track the registered Lyris job and check its routing receipt after completion."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
from tempfile import NamedTemporaryFile


TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL"}
CHECKER = Path(__file__).resolve().parents[3] / ".lake/build/bin/dyno-lean"


def remote(*args):
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7", "lyris-campaign", shlex.join(args)]
    return subprocess.run(command, capture_output=True, text=True, timeout=40, check=True).stdout


def atomic_write(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as handle:
        staging = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def check_receipt(path, command, *arguments):
    result = subprocess.run([CHECKER, command, *arguments, path], capture_output=True, text=True, timeout=10)
    verdict = json.loads(result.stdout)
    status = {0: "accepted", 1: "rejected", 2: "invalid_input", 3: "inconclusive"}.get(result.returncode)
    if not status or verdict.get("status") != status:
        raise ValueError(f"Inconsistent result from {command}")
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id", type=int)
    parser.add_argument("stage", type=Path)
    parser.add_argument("tracker", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--event-residency", action="store_true")
    modes.add_argument("--frontend-pressure", action="store_true")
    modes.add_argument("--quality-controls", action="store_true")
    modes.add_argument("--dspark-crossover", action="store_true")
    modes.add_argument("--affinity-calibration", action="store_true")
    modes.add_argument("--affinity-wheel-build", action="store_true",
                       help="collect the ARM64 startup readback beneath the supplied private build runtime")
    args = parser.parse_args()
    job = str(args.job_id)
    if args.tracker.exists():
        previous = json.loads(args.tracker.read_text())
        if previous["jobId"] == job and previous.get("finished"):
            if previous.get("state") != "COMPLETED" or previous.get("leanVerdict"):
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
        reason = remote("squeue", "-h", "-j", job, "-o", "%R").strip()
        if reason.startswith("(") and reason.endswith(")"):
            tracker["reason"] = reason[1:-1]
    if state == "COMPLETED" and entry[2] == "0:0":
        if args.affinity_wheel_build:
            receipt = args.stage / "work" / f"build-{job}" / "artifacts" / "frontend-readback.json"
        else:
            receipt = args.stage / f"job-{job}" / "checked.json"
        raw = remote("cat", str(receipt))
        path = args.tracker.parent / "deepseek-v41-routing" / f"{job}.json"
        path.parent.mkdir(exist_ok=True)
        raw_path = path.with_suffix(".receipt")
        atomic_write(raw_path, raw)
        if args.event_residency:
            command, kind = "check-event-residency", "deepseek-v41-event-residency-checked"
        elif args.frontend_pressure:
            command, kind = "check-frontend-pressure", "deepseek-v41-frontend-pressure-checked"
        elif args.quality_controls:
            command, kind = "check-same-worker-quality", "deepseek-v41-same-worker-quality-checked"
        elif args.dspark_crossover:
            command, kind = "check-dspark-crossover", "deepseek-v41-dspark-crossover-checked"
        elif args.affinity_calibration:
            command, kind = "check-affinity-calibration", "deepseek-v41-affinity-calibration-checked"
        elif args.affinity_wheel_build:
            command, kind = "check-affinity-wheel-readback", "deepseek-v41-affinity-arm64-wheel-build"
        else:
            command, kind = "check-hard-affinity", "deepseek-v41-hard-affinity-checked"
        architecture = ("aarch64",) if args.affinity_wheel_build else ()
        verdict = check_receipt(raw_path, command, *architecture)
        verdict_status = verdict["status"]
        collection = {"accepted": "checked", "inconclusive": "inconclusive"}.get(verdict_status, "rejected")
        tracker.update(collection=collection, leanVerdict=verdict_status,
                       **{key: value for key, value in verdict["details"].items() if key != "profile"})
        artifact = {"kind": kind, "slurmJobId": job,
                    "rawReceiptSha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                    "leanVerdict": verdict, **verdict["details"]}
        decoded = json.loads(raw)
        if (collection == "checked" or args.frontend_pressure or args.quality_controls or args.dspark_crossover
                or args.affinity_calibration or args.affinity_wheel_build or
                (args.event_residency and "wireStartup" in decoded)):
            artifact["receipt"] = decoded
        if args.affinity_calibration and collection == "checked":
            atomic_write(path.with_suffix(".profile.json"), json.dumps(verdict["details"]["profile"], indent=2) + "\n")
        if args.event_residency and "wireStartup" in decoded:
            from wire_attribution import analyze

            try:
                attribution = analyze(decoded)
            except (KeyError, TypeError, ValueError) as error:
                artifact["wireAttribution"] = {"error": str(error)}
            else:
                artifact["wireAttribution"] = attribution
                tracker["wireStageCounts"] = attribution["stages"]
        atomic_write(path, json.dumps(artifact, indent=2) + "\n")
    elif state in TERMINAL:
        tracker["collection"] = "failed"
    atomic_write(args.tracker, json.dumps(tracker, indent=2) + "\n")


if __name__ == "__main__":
    main()
