"""Drive the pinned SRT interactive profiler from AgentX's measured phase clock."""

import argparse
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


NS = 1_000_000_000
SRT_CONTROL_SHA256 = "8d4da9ec6f4764b4b4f900ea1d80cbb151415d3835e71d49b431b593ff45808a"
PHASE_LOG = "/logs/profiles/glm-phase-clock"
RECEIPT = "glm-phase-window.json"


def seconds_ns(value):
    try:
        ns = Decimal(str(value)) * NS
    except InvalidOperation as error:
        raise ValueError("use a valid number of seconds") from error
    if not ns.is_finite() or ns != ns.to_integral_value():
        raise ValueError("use a time precise to whole nanoseconds")
    return int(ns)


def phase_origin(journals, job):
    origins = []
    for path in sorted(journals.glob("*.jsonl")):
        for line in path.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                continue  # A process may still be appending the last row.
            row = json.loads(line)
            if row.get("jobId") != job or row.get("kind") != "agentx-phase-start":
                raise ValueError("the phase journal has an unexpected job ID or record kind")
            if row["phase"] == "profiling":
                origins.append(row["originUnixNs"])
    if len(origins) > 1 or any(type(origin) is not int or origin <= 0 for origin in origins):
        raise ValueError("expected exactly one native AgentX profiling phase")
    return origins[0] if origins else None


def checked_window(record, job, offset_ns, duration_ns, *, measured=None):
    if (record.get("schemaVersion"), record.get("kind"), record.get("jobId")) != (1, "glm-phase-profile-window", job):
        raise ValueError("the interactive capture belongs to a different job")
    keys = ("phaseOriginUnixNs", "startRequestedUnixNs", "startAcknowledgedUnixNs", "stopRequestedUnixNs",
            "stopAcknowledgedUnixNs", "commonMonotonicCaptureNs")
    origin, start, ready, stop, ended, common = (record[key] for key in keys)
    if any(type(value) is not int or value <= 0 for value in (origin, start, ready, stop, ended, common)):
        raise ValueError("expected complete positive timestamps from the profiler controller")
    if (not origin + offset_ns <= start <= ready < stop <= ended or ready - origin - offset_ns > 5 * NS
            or min(stop - ready, common) < duration_ns or abs(stop - ready - common) > 20_000_000
            or type(record.get("participants")) is not int or record["participants"] <= 0):
        raise ValueError("the acknowledged capture does not cover the sealed phase-relative window")
    sessions = record["acknowledgedSessions"]
    if (not isinstance(sessions, list) or len(sessions) != record["participants"]
            or any(not isinstance(session, str) or not session.startswith("srtctl-") for session in sessions)
            or len(set(sessions)) != len(sessions)):
        raise ValueError("each participating profiler needs a distinct acknowledged SRT session")
    if measured is not None:
        measured_start, measured_end = measured
        if not measured_start <= ready < stop <= measured_end:
            raise ValueError("the acknowledged trace extends outside measured workload traffic")
    return record


def acknowledged_sessions(root):
    def read(path):
        return json.loads(path.read_bytes())

    state = read(root / "client.json")
    participants = {f"{step.stem}-{rank}" for step in (root / "steps").glob("*.json")
                    for rank in range(read(step)["ranks"])}
    if state["active"] or state.get("completed") != 1 or state["sequence"] != 2 or not participants:
        raise ValueError("expected one complete SRT start and stop sequence")
    for sequence in ("000001", "000002"):
        acks = {path.stem: read(path) for path in (root / "acks" / sequence).glob("*.json")}
        if acks.keys() != participants or any(ack["ok"] is not True for ack in acks.values()):
            raise ValueError("the declared Nsight participants did not all acknowledge start and stop")
    return sorted(read(root / "ready" / f"{participant}.json")["session"] for participant in participants)


def control_capture(proc, control, journals, job, delay, duration):
    phase_deadline = time.monotonic_ns() + 3600 * NS
    while (origin := phase_origin(journals, job)) is None:
        if proc.poll() is not None or time.monotonic_ns() >= phase_deadline:
            raise RuntimeError("the benchmark did not publish its measured phase before exiting or timing out")
        time.sleep(0.05)

    def wait_until(target):
        while (remaining := target - time.monotonic_ns()) > 0:
            if proc.poll() is not None:
                raise RuntimeError("benchmark exited before the acknowledged profiler window finished")
            time.sleep(min(remaining / NS, 0.05))

    target = time.monotonic_ns() + origin + delay - time.time_ns()
    wait_until(target)
    start = time.time_ns()
    if start < origin + delay or start - origin - delay > 5 * NS or proc.poll() is not None:
        raise RuntimeError("the benchmark clock or profiler start missed the sealed offset")

    try:
        control("start")
        ready = time.time_ns()
        ready_mono = time.monotonic_ns()
        if ready - origin - delay > 5 * NS:
            raise RuntimeError("Nsight did not acknowledge the profiler start within five seconds")
        wait_until(ready_mono + duration)
        stop = time.time_ns()
        common = time.monotonic_ns() - ready_mono
    finally:
        # SRT stop is idempotent if start failed before publishing a request.
        control("stop")
    return {"schemaVersion": 1, "kind": "glm-phase-profile-window", "jobId": job, "phaseOriginUnixNs": origin,
            "startRequestedUnixNs": start, "startAcknowledgedUnixNs": ready, "stopRequestedUnixNs": stop,
            "stopAcknowledgedUnixNs": time.time_ns(), "commonMonotonicCaptureNs": common}


def run(command, delay, duration):
    script = Path(os.environ["SRT_NSYS_CONTROL_SCRIPT"])
    control_root = Path(os.environ["SRT_NSYS_CONTROL_DIR"])
    if sha256(script.read_bytes()).hexdigest() != SRT_CONTROL_SHA256:
        raise ValueError("SRT's interactive Nsight controller differs from the pinned release")
    if os.environ.get("SRTCTL_NSYS_BIN") != str(Path(__file__).with_name("nsys-phase")):
        raise ValueError("the SRT job needs the sealed nsys-phase wrapper available to the orchestrator")
    timeout = int(os.environ["SRT_NSYS_CONTROL_TIMEOUT"])
    job = os.environ["SLURM_JOB_ID"]
    receipt_path = Path(PHASE_LOG) / RECEIPT

    def control(action):
        subprocess.run([sys.executable, "-B", "-S", str(script), action], check=True,
                       timeout=(min(5, timeout) if action == "start" else timeout) + 1,
                       env={**os.environ, "SRT_NSYS_CONTROL_TIMEOUT": str(min(5, timeout) if action == "start" else timeout)})

    with subprocess.Popen(command, start_new_session=True) as proc:
        try:
            receipt = control_capture(proc, control, Path(PHASE_LOG), job, delay, duration)
            sessions = acknowledged_sessions(control_root)
            receipt.update(participants=len(sessions), acknowledgedSessions=sessions)
            checked_window(receipt, job, delay, duration)
            with receipt_path.open("x", encoding="utf-8") as stream:
                json.dump(receipt, stream, indent=2)
                stream.write("\n")
            status = proc.wait()
            if status == 0 and phase_origin(Path(PHASE_LOG), job) != receipt["phaseOriginUnixNs"]:
                raise ValueError("the native profiling phase changed during the capture")
            return status
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset-secs", type=seconds_ns, required=True)
    parser.add_argument("--duration-secs", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.offset_secs < 0 or not 0 < args.duration_secs <= 240:
        parser.error("use a benchmark command, nonnegative offset, and a duration of 1 to 240 seconds")
    raise SystemExit(run(command, args.offset_secs, args.duration_secs * NS))
