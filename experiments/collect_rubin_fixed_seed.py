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
BUDGET_TRACKER = "vera-rubin-fixed-seed-budget-crossover"
BUDGET_ARMS = ("control-before", "candidate", "control-after")
TERMINAL = {"COMPLETED", "PREEMPTED", "CANCELLED", "TIMEOUT", "FAILED", "NODE_FAIL", "BOOT_FAIL",
            "OUT_OF_MEMORY", "DEADLINE", "REVOKED"}
ROOT_FILES = ("inputs.sha256", "diagnostic.json", "gpus.csv", "input-check.txt", "image-check.txt", "model-check.txt")
ARM_FILES = ("worker.log", "frontend.log", "imports.json", "gpu-uuids.txt", "probe_results.json", "offer.json",
             "native.jsonl", "before.prom", "after.prom")
LEAN = DEFAULT_STATE.parent / "build/bin/dyno-lean"


def check_budget(capture: Path, result: dict, lean: Path = LEAN) -> dict:
    verdicts = {}
    with TemporaryDirectory() as temporary:
        payload = Path(temporary) / "scheduler-budget.json"
        for mode, arm in result["arms"].items():
            raw = (capture / mode / "schedule.json").read_bytes()
            if sha256(raw) != arm["captureSha256"]["schedule.json"]:
                raise ValueError("scheduler capture differs from the checked arm")
            ledger = json.loads(raw)
            schedule = arm["scheduler"]
            cap = min(schedule["nativeScheduledCap"], schedule["configuredBatchTokens"])
            payload.write_text(json.dumps({
                "kind": "scheduler-budget", "schemaVersion": 1, "cap": cap,
                "recordedPositiveReturns": arm["workerOutputSteps"],
                "recordedIssuedTokens": schedule["issuedTokens"],
                "positiveStepTokens": [row[4] for row in ledger["steps"][ledger["begin"]["seq"]:] if row[4]],
            }))
            checked = subprocess.run([str(lean), "check-scheduler-budget", str(payload)], capture_output=True,
                                     text=True, timeout=30)
            verdict = json.loads(checked.stdout)
            conforms = not schedule["stepsAboveNativeCap"] and not schedule["stepsAboveConfiguredBatchTokens"]
            expected = "scheduler_budget_conforms" if conforms else "scheduler_budget_cap_exceeded"
            if (checked.returncode == 0) != conforms or verdict["reason"] != expected:
                raise ValueError(f"Lean disagrees with the matched budget ledger in {mode}")
            verdicts[mode] = verdict
    return verdicts


def collect(state: Path, name: str = TRACKER) -> dict:
    if name not in (TRACKER, BUDGET_TRACKER):
        raise ValueError("unknown fixed-seed Rubin experiment")
    tracker = state / f"{name}.json"
    if not tracker.is_file():
        return {}
    job = json.loads(tracker.read_bytes())
    if job["collection"] != "pending":
        return job
    identifier, remote_stage = job["jobId"], job["remoteStage"]
    cluster = job.get("cluster", "hecate")
    remote_name = name.removeprefix("vera-")
    if (cluster not in {"hecate", "rhea"} or not re.fullmatch(r"[0-9]+", identifier) or not re.fullmatch(
            rf"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-{remote_name}-[0-9a-f]{{12}}", remote_stage)):
        raise ValueError("unexpected fixed-seed Rubin allocation identity")
    ssh = ("ssh", "-F", str(Path.home() / ".ssh/config"), "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
           "-o", "ProxyCommand=/usr/bin/false", cluster)
    records = subprocess.run([*ssh, f"sacct -X -j {identifier} -n -P -o JobIDRaw,State,ExitCode,NodeList,Account,Partition"],
                             capture_output=True, text=True, check=True, timeout=60).stdout
    rows = [line.split("|") for line in records.splitlines() if line.startswith(identifier + "|")]
    if len(rows) != 1:
        return job
    _, status, exit_code, node, account, partition = rows[0]
    if (account, partition) != (job["account"], job["partition"]):
        raise ValueError("fixed-seed Rubin allocation differs from the tracked submission")
    status = status.split()[0].rstrip("+")
    remote_job = f"{remote_stage}/job-{identifier}"
    order = BUDGET_ARMS if name == BUDGET_TRACKER else ("off", "on")
    job.update(state=status, node=node, exitCode=exit_code, updatedAt=now())
    if status not in TERMINAL:
        if name == BUDGET_TRACKER and status in {"RUNNING", "COMPLETING"}:
            remote = f"cd {remote_job} 2>/dev/null || exit 0\n" + "\n".join(
                f"if test -s {mode}/checked.json; then printf '%s\\n' {mode}; fi" for mode in order)
            progress = subprocess.run([*ssh, remote], capture_output=True, text=True, check=True, timeout=60)
            job["completedArms"] = sum(mode in progress.stdout.splitlines() for mode in order)
        write_json(tracker, job)
        return job

    write_json(tracker, job)
    conditions = {mode: [f"{mode}/{path}" for path in ARM_FILES] for mode in order}
    for mode in order:
        if mode != "off":
            conditions[mode].append(f"{mode}/schedule.json")
    checks = "\n".join(f"if {' && '.join(f'test -s {path}' for path in paths)}; then printf '%s\\n' {mode}; fi"
                       for mode, paths in conditions.items())
    completed = subprocess.run([*ssh, f"cd {remote_job} 2>/dev/null || exit 0\n{checks}"],
                               capture_output=True, text=True, check=True, timeout=60).stdout.splitlines()
    if order[0] not in completed:
        job.update(collection="job_failed", reason=f"Slurm ended {status} before a complete first start")
        write_json(tracker, job)
        return job
    stage = Path(job["staging"])
    if sha256((stage / "inputs.sha256").read_bytes()) != job["inputsManifestSha256"]:
        raise ValueError("fixed-seed Rubin packet changed")
    directory = state / name / identifier
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    capture = directory / "captures"
    files = [*ROOT_FILES, *(path for mode in order if mode in completed for path in conditions[mode])]
    with TemporaryDirectory(dir=directory) as temporary:
        folder = Path(temporary)
        if not capture.exists():
            archive = folder / "capture.tar"
            with archive.open("wb") as stream:
                subprocess.run([*ssh, f"cd {remote_job} && tar -cf - {' '.join(files)}"],
                               stdout=stream, stderr=subprocess.PIPE, timeout=120, check=True)
            collected = folder / "captures"
            with tarfile.open(archive) as bundle:
                bundle.extractall(collected, members=[bundle.getmember(name) for name in files], filter="data")
            collected.rename(capture)
        full = list(order) == completed
        modes = [order[-1]] if full else completed
        checked = {mode: subprocess.run(["python3", "-B", stage / "check.py", stage, capture, mode],
                                       capture_output=True, text=True, timeout=90) for mode in modes}
        failed = next((item for item in checked.values() if item.returncode), None)
        if failed is not None:
            job.update(collection="check_failed", reason="\n".join(failed.stderr.strip().splitlines()[-1:]))
        else:
            arms = {mode: json.loads(item.stdout) for mode, item in checked.items()}
            if full or name == TRACKER:
                result = arms[modes[-1]]
            else:
                result = {"status": "partial", "performanceVerdict": "unscored", "arms": arms}
            if name == BUDGET_TRACKER:
                result["leanSchedulerBudget"] = check_budget(capture, result)
            result.update(slurmJobId=identifier, slurmState=status, slurmExitCode=exit_code)
            receipt = directory / "result.json"
            write_json(receipt, result)
            job.update(collection="checked" if full else "checked_partial", completedArms=len(completed),
                       result=result, resultSha256=sha256(receipt.read_bytes()))
        write_json(tracker, job)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-crossover", action="store_true")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        try:
            item = collect(DEFAULT_STATE, BUDGET_TRACKER if args.budget_crossover else TRACKER)
            if not args.watch or not item or item["collection"] != "pending":
                print(json.dumps({key: item[key] for key in ("jobId", "state", "collection") if key in item}))
                break
        except (OSError, subprocess.SubprocessError) as error:
            if not args.watch:
                raise
            print(f"Fixed-seed Rubin collection deferred ({type(error).__name__}).", flush=True)
        sleep(45)
