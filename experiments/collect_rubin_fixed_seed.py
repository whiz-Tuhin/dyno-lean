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

LIVE_BUDGET_ARM = """
import hashlib, json, sys
from pathlib import Path

root, expected_manifest, *modes = sys.argv[1:]
root = Path(root)
if hashlib.sha256((root / 'inputs.sha256').read_bytes()).hexdigest() != expected_manifest:
    raise ValueError('job input manifest changed')
arms = {}
for mode in modes:
    folder = root / mode
    checked = json.loads((folder / 'checked.json').read_bytes())
    raw = (folder / 'schedule.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if mode != checked['mode'] or digest != checked['captureSha256']['schedule.json']:
        raise ValueError('arm schedule does not match its checked receipt')
    ledger = json.loads(raw)
    schedule = checked['scheduler']
    arms[mode] = {
        'nativeReferenceMatches': checked['nativeReferenceMatches'],
        'nativeTokenSha256': checked['nativeTokenSha256'],
        'firstTextMs': checked['firstTextMs'],
        'workerOutputSteps': checked['workerOutputSteps'],
        'maxIssued': schedule['maxIssued'],
        'scheduleSha256': digest,
        'leanPayload': {
            'kind': 'scheduler-budget', 'schemaVersion': 1,
            'cap': min(schedule['nativeScheduledCap'], schedule['configuredBatchTokens']),
            'recordedPositiveReturns': checked['workerOutputSteps'], 'recordedIssuedTokens': schedule['issuedTokens'],
            'positiveStepTokens': [row[4] for row in ledger['steps'][ledger['begin']['seq']:] if row[4]],
        },
    }
print(json.dumps(arms))
"""


def budget_verdict(payload: dict, path: Path, lean: Path = LEAN) -> tuple[int, dict]:
    path.write_text(json.dumps(payload))
    checked = subprocess.run([str(lean), "check-scheduler-budget", str(path)], capture_output=True,
                             text=True, timeout=30)
    return checked.returncode, json.loads(checked.stdout)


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
            code, verdict = budget_verdict({
                "kind": "scheduler-budget", "schemaVersion": 1, "cap": cap,
                "recordedPositiveReturns": arm["workerOutputSteps"],
                "recordedIssuedTokens": schedule["issuedTokens"],
                "positiveStepTokens": [row[4] for row in ledger["steps"][ledger["begin"]["seq"]:] if row[4]],
            }, payload, lean)
            conforms = not schedule["stepsAboveNativeCap"] and not schedule["stepsAboveConfiguredBatchTokens"]
            expected = "scheduler_budget_conforms" if conforms else "scheduler_budget_cap_exceeded"
            if (code == 0) != conforms or verdict["reason"] != expected:
                raise ValueError(f"Lean disagrees with the matched budget ledger in {mode}")
            verdicts[mode] = verdict
    return verdicts


def check_budget_crossover(capture: Path, result: dict, lean: Path = LEAN) -> dict:
    plan = json.loads((capture / "diagnostic.json").read_bytes())
    rows = []
    for mode in BUDGET_ARMS:
        arm = result["arms"][mode]
        raw = (capture / mode / "offer.json").read_bytes()
        if sha256(raw) != arm["captureSha256"]["offer.json"]:
            raise ValueError("offer timing differs from the checked crossover arm")
        schedule = arm["scheduler"]
        rows.append({"mode": mode, "enginePid": arm["enginePid"], "nativeTokenSha256": arm["nativeTokenSha256"],
                     "firstTextNs": json.loads(raw)["firstTextNs"], "configuredBudget": schedule["configuredBatchTokens"],
                     "nativeCap": schedule["nativeScheduledCap"], "maxIssued": schedule["maxIssued"]})
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "budget-crossover.json"
        path.write_text(json.dumps({"schemaVersion": 1, "kind": "rubin-fixed-seed-budget-crossover-audit",
                                    "archivedTokenSha256": plan["reference"]["nativeTokenSha256"], "arms": rows}))
        run = subprocess.run([str(lean), "check-rubin-budget-crossover", str(path)], capture_output=True,
                             text=True, check=True, timeout=30)
    verdict = json.loads(run.stdout)
    details = verdict["details"]
    comparisons = {"archivedParity": "exactReferenceParity", "nativeCapsClear": "nativeCapsClear",
                   "candidateEngaged": "candidateEngaged", "firstTextGainBeyondControlDrift": "firstTextGainBeyondControlDrift"}
    if (verdict["status"] != "accepted"
            or any(details[proof] != result[metric] for proof, metric in comparisons.items())
            or details["eligible"] != (result["status"] == "checked_diagnostic")):
        raise ValueError("Lean disagrees with the sealed budget crossover verdict")
    return verdict


def collect_live_budget_arms(ssh: tuple, remote_job: str, job: dict, completed: list[str]) -> None:
    live = job.setdefault("liveArms", {})
    missing = [mode for mode in completed if mode not in live]
    if not missing:
        return
    manifest = job["inputsManifestSha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", manifest) or not set(missing) <= set(BUDGET_ARMS):
        raise ValueError("unexpected live budget arm or manifest")
    remote = f"python3 -B - {remote_job} {manifest} {' '.join(missing)}"
    response = subprocess.run([*ssh, remote], input=LIVE_BUDGET_ARM, capture_output=True,
                              text=True, check=True, timeout=25)
    arms = json.loads(response.stdout)
    if set(arms) != set(missing):
        raise ValueError("live collector returned unexpected budget arms")
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "live-budget.json"
        for arm in arms.values():
            code, verdict = budget_verdict(arm.pop("leanPayload"), path)
            if (code == 0, verdict["reason"]) not in ((True, "scheduler_budget_conforms"),
                                                      (False, "scheduler_budget_cap_exceeded")):
                raise ValueError("live arm ledger failed the scheduler budget audit")
            arm["leanSchedulerBudget"] = verdict
    live.update(arms)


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
            completed = [mode for mode in order if mode in progress.stdout.splitlines()]
            job["completedArms"] = len(completed)
            try:
                collect_live_budget_arms(ssh, remote_job, job, completed)
            except (OSError, ValueError, LookupError, subprocess.SubprocessError) as error:
                print(f"Live Rubin arm audit deferred ({type(error).__name__}).", flush=True)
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
                if full:
                    result["leanBudgetCrossover"] = check_budget_crossover(capture, result)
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
