"""Collect and independently recheck the submitted GB300 SGLang decode graph jobs."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from time import sleep

from dynosim.capture import json_bytes, sha256
from .campaign_loop import DEFAULT_STATE, ROOT, now, write_json
from .check_sglang_step_trace import FILES as STEP_TRACE_FILES, check as check_step
from .collect_conditional_length_holdout import RUNTIME, SSH, TERMINAL
from .sglang_graph_smoke import ORDERS, TRIAL_FILES, combine, readback


PREFIX = "gb300-sglang-decode-graph-"
STEP_TRACE_PREFIX = "gb300-sglang-step-trace-"
CHECKER = ROOT / ".lake/build/bin/dyno-lean"


def collect_order(state: Path, sequence: str, *, step_trace: bool = False) -> dict | None:
    prefix = STEP_TRACE_PREFIX if step_trace else PREFIX
    tracker = state / f"{prefix}{sequence}.json"
    if not tracker.is_file():
        return None
    job = json.loads(tracker.read_bytes())
    identifier = job["jobId"]
    if not isinstance(identifier, str) or not identifier.isascii() or not identifier.isdecimal() or job["sequence"] != sequence:
        raise ValueError("invalid SGLang allocation tracker")
    target = state / f"{prefix}{sequence}" / identifier
    target.mkdir(parents=True, exist_ok=True)
    with (target / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        job = json.loads(tracker.read_bytes())
        if job["jobId"] != identifier or job["collection"] in {"job_failed", "check_failed"}:
            return None
        saved = target / "checked/results.json"
        if saved.is_file() and job["collection"] == "checked":
            raw = saved.read_bytes()
            if sha256(raw) != job["resultSha256"]:
                raise ValueError("checked SGLang result changed after publication")
            return json.loads(raw)
        stage = Path(job["staging"]).resolve(strict=True)
        if (sha256((stage / "inputs.sha256").read_bytes()) != job["inputsManifestSha256"]
                or sha256((stage / "plan.json").read_bytes()) != job["planSha256"]):
            raise ValueError("tracked SGLang packet changed")
        response = subprocess.run([*SSH, f"sacct -X -j {identifier} -n -P -o JobIDRaw,State,ExitCode,NodeList"],
                                  capture_output=True, check=True, text=True, timeout=90).stdout
        lines = [line.split("|") for line in response.splitlines() if line.startswith(identifier + "|")]
        if len(lines) != 1:
            return None
        _, status, exit_code, node = lines[0]
        status = status.split()[0].rstrip("+")
        job.update(state=status, node=node, exitCode=exit_code, updatedAt=now())
        if status in TERMINAL and (status, exit_code) != ("COMPLETED", "0:0"):
            job["collection"] = "job_failed"
        write_json(tracker, job)
        if (status, exit_code) != ("COMPLETED", "0:0"):
            return None
        captures = target / "captures"
        with TemporaryDirectory(dir=target) as temporary:
            work = Path(temporary)
            if not captures.exists():
                archive = work / "capture.tar.gz"
                # The four sealed allocation/launch files are already under arms.
                files = sorted(name for name in (STEP_TRACE_FILES if step_trace else TRIAL_FILES)
                               if not name.startswith("arms/"))
                with archive.open("wb") as stream:
                    subprocess.run([*SSH, f"cd {RUNTIME}/codesign-{identifier} && sha256sum --strict -c trial.sha256 "
                                    f">/dev/null && tar -czf - trial.sha256 {' '.join(files)} arms"],
                                   stdout=stream, stderr=subprocess.PIPE, check=True, timeout=240)
                with tarfile.open(archive) as bundle:
                    bundle.extractall(work / "captures", filter="data")
                (work / "captures").rename(captures)
            try:
                if step_trace:
                    result = check_step(captures, stage, job["inputsManifestSha256"], identifier)
                    if result["sequence"] != sequence:
                        raise ValueError("SGLang diagnostic order differs from its tracker")
                    result.update(slurmJobId=identifier, planSha256=job["planSha256"])
                    (work / "checked").mkdir()
                else:
                    result = readback(captures, stage, work / "checked", CHECKER, identifier, sequence)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                write_json(target / "error.json", {"message": str(error)})
                job.update(collection="check_failed", updatedAt=now())
                write_json(tracker, job)
                return None
            raw = json_bytes(result)
            (work / "checked/results.json").write_bytes(raw)
            (work / "checked").rename(saved.parent)
            job.update(collection="checked", updatedAt=now(), result=str(saved), resultSha256=sha256(raw))
            write_json(tracker, job)
            return result


def combine_step_traces(rows: list[dict]) -> dict:
    findings = {}
    for row in rows:
        cells = {}
        for name, arm in row["arms"].items():
            targets = arm["targetOffers"]
            mismatches = [target for target in targets if target["firstDifferentGeneratedToken"] is not None]
            cells[name] = {key: arm[key] for key in ("gpuUuid", "requestedMode", "offers", "completedOffers",
                                                    "modeStepCounts")}
            cells[name].update(targetOffers=len(targets),
                               completedTargets=sum(target["offerStatus"] == "completed" for target in targets),
                               targetMismatches=mismatches)
        findings[row["sequence"]] = cells
    return {"schemaVersion": 1, "kind": "gb300-sglang-step-diagnostic-pair",
            "status": "checked_device_diagnostic", "slurmJobIds": [row["slurmJobId"] for row in rows],
            "servingQualityVerdict": None, "orders": findings}


def collect(state: Path, *, step_trace: bool = False) -> dict | None:
    rows = [collect_order(state, sequence, step_trace=step_trace) for sequence in ORDERS]
    if not all(rows):
        return None
    result = combine_step_traces(rows) if step_trace else combine(rows)
    prefix = STEP_TRACE_PREFIX if step_trace else PREFIX
    path = state / f"{prefix}pair.json"
    if not path.is_file() or json.loads(path.read_bytes()) != result:
        write_json(path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--watch", action="store_true", help="poll only the two already-tracked experiments")
    parser.add_argument("--step-trace", action="store_true", help="collect the targeted graph-token diagnostic")
    args = parser.parse_args()
    while True:
        try:
            pair = collect(args.state, step_trace=args.step_trace)
            if pair is not None:
                print(pair["status"], pair["slurmJobIds"], flush=True)
                return 0
        except (OSError, subprocess.SubprocessError) as error:
            if not args.watch:
                raise
            print(f"SGLang evidence collection deferred ({type(error).__name__}).", flush=True)
        if not args.watch:
            return 0
        for sequence in ORDERS:
            prefix = STEP_TRACE_PREFIX if args.step_trace else PREFIX
            path = args.state / f"{prefix}{sequence}.json"
            if not path.is_file():
                raise ValueError(f"missing tracker {path}")
            status = json.loads(path.read_bytes())["collection"]
            if status in {"job_failed", "check_failed"}:
                print(f"{sequence}: {status}", flush=True)
                return 1
        sleep(25)


if __name__ == "__main__":
    raise SystemExit(main())
