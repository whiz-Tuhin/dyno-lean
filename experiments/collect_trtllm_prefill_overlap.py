"""Collect the sealed A1/B1/B2/A2 TensorRT-LLM experiment from Lyris."""

import argparse
import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .campaign_loop import DEFAULT_STATE, ROOT, now, write_json
from .campaign_serving import read
from .collect_conditional_trial import TERMINAL
from .ops.trtllm_smoke import reference


EXPERIMENT = "gb300-trtllm-prefill-overlap"
JOB_ID = "4083469"
PLAN_SHA = "9b5189cffa5d996d42440151b9df6e9d0d29e189a4620d2c6df30ce0087011e2"
MANIFEST_SHA = "e0158476d0a9307cb65de999e8d98a87f2b2030786e8d5e1bcb25dc0d764b703"
REFERENCE_SHA = "65d6a2ddbf6b56e80819436e3b0cd7027f469d5fee887b70ef19acdb77f0f2fe"
ORDER = ("A1", "B1", "B2", "A2")
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ProxyCommand=/usr/bin/false", "lyris-campaign")
COLLECTED = {"checked", "unengaged", "check_failed", "job_failed"}
UNENGAGED = "unengaged-or-missing-native-evidence"
CHECKED = {UNENGAGED, "candidate", "engaged-null-at-screening-threshold", "inconclusive-order-effects",
           "inconclusive-repeat-or-client-variance", "quality-regression", "regressed-itl", "regressed-slo"}


def scheduler_status(job_id: str = JOB_ID) -> tuple[str, str, str] | None:
    if not job_id.isascii() or not job_id.isdecimal():
        raise ValueError("expected a numeric Slurm job ID")
    status = subprocess.run([*SSH, f"sacct -X -j {job_id} -n -P -o JobIDRaw,State,ExitCode,NodeList"],
                            capture_output=True, check=True, text=True, timeout=90)
    for line in status.stdout.splitlines():
        if line.startswith(job_id + "|"):
            _, state, code, node = line.split("|")
            return state.split()[0].rstrip("+"), code, node
    return None


def remote_outputs(job: dict) -> tuple[PurePosixPath, PurePosixPath]:
    root = PurePosixPath(job["runtimeRoot"])
    slot = root / ("trtllm-prefill-overlap-" + MANIFEST_SHA[:8])
    captures = root / ("trtllm-prefill-overlap-" + JOB_ID)
    log = slot / f"slurm-{JOB_ID}.log"
    if (not root.is_relative_to("/lustre/fsw") or ".." in root.parts
            or str(slot) != job["remoteStage"] or str(captures) != job["remoteOutput"]
            or str(log) != job["remoteStdout"]):
        raise ValueError("the tracked remote files differ from the sealed Lyris launch")
    return captures, log


def fetch_captures(job: dict, output: Path, scratch: Path) -> None:
    fetch_artifacts(*remote_outputs(job), output, scratch)


def fetch_artifacts(captures: PurePosixPath, log: PurePosixPath, output: Path, scratch: Path) -> None:
    quote = lambda path: shlex.quote(str(path))
    command = ("set -e; set --; "
               f'if test -d {quote(captures)}; then set -- "$@" -C {quote(captures.parent)} {quote(captures.name)}; fi; '
               f'if test -f {quote(log)}; then set -- "$@" -C {quote(log.parent)} {quote(log.name)}; fi; '
               'test "$#" -gt 0 || exit 44; exec tar -czf - "$@"')
    archive = scratch / "captures.tar.gz"
    with archive.open("wb") as stream:
        copied = subprocess.run([*SSH, command], stdout=stream, stderr=subprocess.PIPE, timeout=180)
    if copied.returncode == 44:
        return
    copied.check_returncode()
    unpacked = scratch / "unpacked"
    unpacked.mkdir()
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(unpacked, filter="data")
    raw = unpacked / captures.name
    raw.mkdir(exist_ok=True)
    log_file = unpacked / log.name
    if log_file.exists():
        log_file.rename(raw / "slurm.log")
    raw.rename(output)


def verify_staged_reference(job: dict, state: Path, scratch: Path) -> Path:
    stage = Path(job["staging"])
    manifest = (stage / "inputs.sha256").read_bytes()
    if sha256(manifest) != MANIFEST_SHA:
        raise ValueError("the locally staged manifest changed")
    subprocess.run(["sha256sum", "--strict", "-c", "inputs.sha256"], cwd=stage,
                   check=True, capture_output=True, timeout=30)
    raw_plan = (stage / "plan.json").read_bytes()
    if sha256(raw_plan) != PLAN_SHA:
        raise ValueError("the staged plan changed")

    source = Path(job["sourcePlan"])
    original = json.loads(source.read_bytes())
    cases = scratch / "reference-cases.json"
    cases.write_bytes(json_bytes(reference.build_cases(source)))
    raw_reference = state / "gb300-trtllm-reference/4083234/captures/serve"
    checked = reference.summarize(cases, raw_reference)
    receipt = (raw_reference / reference.RECEIPT).read_bytes()
    if sha256(receipt) != REFERENCE_SHA or receipt != json_bytes(checked):
        raise ValueError("the native TensorRT-LLM reference changed")
    lookup = {
        (row["promptSha256"], row["outputTokens"]): row["tokenSha256"] for row in checked["references"]
    }
    plan = json.loads(raw_plan)
    offers = [{**row, "expectedTokenSha256": lookup[(sha256(json_bytes(row["prompt"])), row["outputTokens"])]}
              for row in original["requests"]]
    if (plan["sourcePlanSha256"] != reference.SOURCE_PLAN_SHA256
            or plan["referenceSlurmJobId"] != "4083234"
            or plan["referenceReceiptSha256"] != REFERENCE_SHA
            or plan["referenceObservationsSha256"] != checked["observationsSha256"]
            or any(job[key] != plan[key] for key in ("sourcePlanSha256", "referenceReceiptSha256",
                                                       "referenceObservationsSha256"))
            or plan["requests"] != offers or len(offers) != 720):
        raise ValueError("the staged offers drifted from the source trace or native token references")
    return stage


def check_captures(job: dict, state: Path, captures: Path, scratch: Path) -> dict:
    stage = verify_staged_reference(job, state, scratch)
    check_dir = scratch / "verify"
    if not captures.is_dir():
        raise ValueError("the completed allocation did not publish a capture directory")
    checker = ROOT / ".lake/build/bin/dyno-lean"
    if not checker.is_file():
        raise FileNotFoundError(checker)
    shutil.copytree(captures, check_dir)
    command = [sys.executable, "-B", str(stage / "check.py"), str(check_dir),
               "--checker", str(checker)]
    result = subprocess.run(command, env={**os.environ, "PYTHONPATH": str(stage / "runner")},
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise ValueError(f"the sealed loaded checker rejected the captures\n{result.stderr[-2000:]}")
    raw = (check_dir / "checked.json").read_bytes()
    checked = json.loads(raw)
    launch_raw = (captures / "launch.json").read_bytes()
    launch = json.loads(launch_raw)
    if (checked["slurmJobId"] != JOB_ID or checked["planSha256"] != PLAN_SHA
            or checked["status"] not in CHECKED or checked["phases"].keys() != set(ORDER)
            or launch["node"] not in (job["node"], job["node"] + ".lyris.clusters.nvidia.com")
            or any(phase["leanVerdict"]["status"] != "accepted"
                   or phase["leanVerdict"]["details"]["offered"] != 720 for phase in checked["phases"].values())):
        raise ValueError("the checked result differs from the actual Slurm allocation or offered workload")
    return {**checked, "schemaVersion": 1, "kind": EXPERIMENT,
            "collection": "unengaged" if checked["status"] == UNENGAGED else "checked",
            "node": job["node"], "runtimeHostname": launch["node"], "completedArms": len(checked["phases"]),
            "nativeLaunchSha256": sha256(launch_raw), "nativeCheckedSha256": sha256(raw),
            "stageManifestSha256": MANIFEST_SHA, "sourcePlanSha256": reference.SOURCE_PLAN_SHA256,
            "referenceSlurmJobId": "4083234", "referenceReceiptSha256": REFERENCE_SHA,
            "referenceObservationsSha256": job["referenceObservationsSha256"],
            "nativeEvidenceSha256": {phase: launch["phases"][phase]["native-prefill-iterations.jsonl"]
                                     for phase in ORDER}}


def publish_tracker(tracker: Path, job: dict, receipt: Path, result: dict) -> None:
    if (result["slurmJobId"] != JOB_ID or result["kind"] != EXPERIMENT
            or result["planSha256"] != PLAN_SHA or result["stageManifestSha256"] != MANIFEST_SHA
            or result["collection"] not in COLLECTED):
        raise ValueError("the retained result is not bound to the tracked TensorRT-LLM job")
    job.update(state=result.get("state", "COMPLETED"), exitCode=result.get("exitCode", "0:0"),
               collection=result["collection"], resultStatus=result["status"],
               completedArms=result["completedArms"], resultPath=str(receipt),
               resultSha256=sha256(receipt.read_bytes()), updatedAt=now())
    write_json(tracker, job)


def collect(state: Path) -> None:
    tracker = state / (EXPERIMENT + ".json")
    job = read(tracker)
    if not job.get("jobId") or job.get("collection") in COLLECTED:
        return
    output = state / EXPERIMENT / JOB_ID
    output.mkdir(parents=True, exist_ok=True)
    with (output / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        job = read(tracker)
        if (job.get("jobId") != JOB_ID or job["cluster"] != "lyris" or job["planSha256"] != PLAN_SHA
                or job["stageManifestSha256"] != MANIFEST_SHA):
            raise ValueError("the tracker is not the sealed GB300 TensorRT-LLM submission")
        if job.get("collection") in COLLECTED:
            return
        checked_path = output / "checked/results.json"
        terminal_path = output / "terminal.json"
        for receipt in (checked_path, terminal_path):
            if result := read(receipt):
                publish_tracker(tracker, job, receipt, result)
                return
        if not (status := scheduler_status()):
            return
        slurm, exit_code, node = status
        job.update(state=slurm, exitCode=exit_code, node=node, updatedAt=now())
        write_json(tracker, job)
        if slurm not in TERMINAL:
            return

        captures = output / "captures"
        with TemporaryDirectory(dir=output, prefix="collect-") as temporary:
            scratch = Path(temporary)
            if not captures.is_dir():
                fetch_captures(job, captures, scratch)
            if (slurm, exit_code) != ("COMPLETED", "0:0"):
                terminal = "job_failed"
                reason = f"Slurm ended with {slurm} ({exit_code})."
            else:
                try:
                    result = check_captures(job, state, captures, scratch)
                except (KeyError, ValueError) as error:
                    terminal, reason = "check_failed", str(error)
                else:
                    staged = scratch / "checked"
                    staged.mkdir()
                    write_json(staged / "results.json", result)
                    for filename in ("lean-expected.json", *(f"lean-{phase}.json" for phase in ORDER), "checked.json"):
                        (scratch / "verify" / filename).rename(staged / filename)
                    staged.rename(checked_path.parent)
                    publish_tracker(tracker, job, checked_path, result)
                    return

            log = captures / "slurm.log"
            result = {"schemaVersion": 1, "kind": EXPERIMENT, "slurmJobId": JOB_ID, "planSha256": PLAN_SHA,
                      "stageManifestSha256": MANIFEST_SHA, "collection": terminal, "status": terminal,
                      "completedArms": 0, "state": slurm, "exitCode": exit_code, "reason": reason,
                      "node": node, "partialCaptures": captures.is_dir(),
                      **({"slurmLogSha256": sha256(log.read_bytes())} if log.is_file() else {})}
            write_json(terminal_path, result)
            publish_tracker(tracker, job, terminal_path, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    collect(parser.parse_args().state.resolve())


if __name__ == "__main__":
    main()
