"""Replay Lean-generated active-wait schedules through KVCR's real progress loop.

The fixture keeps one operation or transfer pending so the loop takes its busy
path.  Its wait boundary and fake native completion are controlled, while
``_KVCRProgress._run``, ``_wait_for_work``, ``_run_one_iteration``, and
``poll_transfer`` remain the source implementations under test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time as _time
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEAN = ROOT / ".lake" / "build" / "bin" / "dyno-lean"
DEFAULT_STOCK_SOURCE = ROOT / ".lake" / "kvcr-lean-campaign"
DEFAULT_CANDIDATE_SOURCE = ROOT / ".lake" / "kvcr-active-wake"
DEFAULT_PYTHON = ROOT / ".lake" / "kvcr-venv" / "bin" / "python"
STOCK_REVISION = "4efd043359cfa6971125f105cb4a8604c7a28479"
PLAN_KIND = "kvcr-active-wake-test"
CAPTURE_KIND = "kvcr-active-wake-captures"
TIMEOUT_US = 1000
CASES = {
    "submit-before-wait", "submit-during-wait", "peer-during-wait",
    "no-signal", "stale-wake", "coalesced-wake", "stop-during-wait",
}


class ReplayError(RuntimeError):
    """The source, Lean plan, or native replay did not match the contract."""


def run_process(command, *, stdin=None, env=None, timeout=90):
    return subprocess.run(
        [str(part) for part in command],
        input=stdin,
        text=True,
        capture_output=True,
        timeout=timeout,
        env=env,
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_snapshot(source: Path) -> dict:
    source = source.resolve(strict=True)
    progress = source / "src" / "kvcr" / "runtime" / "progress.py"
    if not progress.is_file():
        raise ReplayError(f"KVCR progress source is missing: {progress}")

    def git(*args):
        result = run_process(["git", "-C", source, *args], timeout=15)
        if result.returncode:
            raise ReplayError(result.stderr.strip() or f"git {' '.join(args)} failed")
        return result.stdout.strip()

    return {
        "path": str(source),
        "revision": git("rev-parse", "HEAD"),
        "trackedChanges": git("status", "--porcelain", "--untracked-files=no").splitlines(),
        "progressSha256": sha256(progress),
    }


def generated_plans(lean: Path) -> list[dict]:
    result = run_process([lean, "generate-kvcr-active-wake"], timeout=30)
    if result.returncode:
        raise ReplayError(result.stderr.strip() or result.stdout.strip() or "Lean plan generation failed")
    try:
        plans = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    except json.JSONDecodeError as error:
        raise ReplayError(f"Lean emitted malformed active-wake JSON: {error}") from error
    if len(plans) != len(CASES) or {plan.get("caseId") for plan in plans} != CASES:
        raise ReplayError("Lean did not emit the exact seven active-wake plans")
    return plans


def _capture_plan(plan: dict) -> dict:
    """Run one generated scenario in the actual progress loop."""
    from kvcr.runtime import progress as progress_module

    if (plan.get("kind") != PLAN_KIND or plan.get("timeoutUs") != TIMEOUT_US
            or plan.get("caseId") not in CASES):
        raise ValueError("worker received a non-active-wake plan")
    case_id = plan["caseId"]

    events: list[str] = []
    waits: list[dict] = []
    native_done = False
    stale_poll_pending = False
    wait_index = 0
    progress = None
    native_agent = None
    peer_channel = None
    transfer_id = 701
    stop_case = case_id == "stop-during-wait"

    def note(name: str) -> None:
        events.append(name)

    class FakeNativeAgent:
        """Controllable completion handle observed through poll_transfer."""

        def __init__(self):
            self.checks = 0
            self.releases = 0

        def check_xfer_state(self, handle):
            self.checks += 1
            return "DONE" if native_done else "PROC"

        def release_xfer_handle(self, handle):
            self.releases += 1
            return True

    class PendingCloseOperation(progress_module._ProgressOp):
        """A real progress operation held until STOP invokes its close hook."""

        def progress(self, _progress, _event):
            return False, False

        def close(self, _progress):
            note("close-pending")
            return True

    operation = PendingCloseOperation(op_id=("lean-active-wake", 1), keys=frozenset())

    def initialize(owner):
        nonlocal native_agent, peer_channel
        note("pending")
        if stop_case:
            owner._in_flight_ops[operation.op_id] = operation
            return
        if case_id == "peer-during-wait":
            from kvcr.runtime.control_channels import ZmqPeerControlChannel

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            peer_channel = ZmqPeerControlChannel("127.0.0.1", port, "127.0.0.1")
            peer_channel.initialize()
            if not peer_channel.send(peer_channel.endpoint, b"lean-active-wake-warmup"):
                raise RuntimeError("could not queue the loopback ZMQ warmup message")
            deadline = _time.monotonic() + 3
            wake_fd = owner._wake_pipe[0].fileno()
            while _time.monotonic() < deadline:
                if any(message == b"lean-active-wake-warmup" for message, _ in peer_channel.recv()):
                    break
                peer_channel.wait_for_input(wake_fd, 0.01)
            else:
                raise TimeoutError("loopback ZMQ warmup did not reach the peer channel")
        native_agent = FakeNativeAgent()
        owner._nixl_agent = native_agent
        owner._active_transfers[transfer_id] = progress_module._TransferState(
            handle=object(), remote_side_agent="lean-peer"
        )

    def enqueue(item: object) -> None:
        assert progress is not None
        progress._submissions.put(item)
        progress._signal_wake()

    def inject_during_wait() -> None:
        assert progress is not None
        if case_id == "submit-during-wait" and wait_index == 0:
            note("submit")
            progress.submit("submit")
        elif case_id == "peer-during-wait" and wait_index == 0:
            note("peer")
            if peer_channel is None or not peer_channel.send(
                peer_channel.endpoint, b"lean-active-wake-peer"
            ):
                raise RuntimeError("could not queue the loopback ZMQ peer message")
        elif case_id == "coalesced-wake" and wait_index == 0:
            note("submit-a")
            progress.submit("submit-a")
            note("submit-b")
            progress.submit("submit-b")
        elif case_id == "stop-during-wait" and wait_index == 0:
            note("stop")
            enqueue(progress_module._STOP)

    def finish_without_signal_if_due(result: str) -> None:
        nonlocal native_done
        if result == "timeout" and (
            case_id == "no-signal" or (case_id == "stale-wake" and wait_index == 1)
        ):
            native_done = True

    def wait_for_peer_transport(wake_fd: int) -> None:
        """Gate the fixture until the loopback peer message is actually readable.

        The gate does not dequeue the message. In the stock arm it prevents the
        no-op sleep instrumentation from racing ZMQ's asynchronous localhost
        delivery; `_run` still consumes the message through the normal poll path.
        """
        if peer_channel is None:
            raise RuntimeError("peer transport was not initialized")
        deadline = _time.monotonic() + 3
        while _time.monotonic() < deadline:
            remaining = deadline - _time.monotonic()
            if peer_channel.wait_for_input(wake_fd, min(0.01, remaining)):
                return
        raise TimeoutError("loopback ZMQ peer message did not become readable")

    def scripted_wait(wake_fd: int, timeout: float) -> bool:
        nonlocal wait_index
        note("wait-enter")
        inject_during_wait()
        wait = (
            peer_channel.wait_for_input
            if case_id == "peer-during-wait" and peer_channel is not None
            else progress_module._wait_for_wake
        )
        result = "ready" if wait(wake_fd, timeout) else "timeout"
        waits.append({"mode": "poll", "timeoutUs": round(timeout * 1_000_000), "result": result})
        note("wait-exit")
        if case_id == "stale-wake" and wait_index == 0:
            nonlocal stale_poll_pending
            stale_poll_pending = True
        finish_without_signal_if_due(result)
        wait_index += 1
        return result == "ready"

    def scripted_sleep(timeout: float) -> None:
        nonlocal wait_index
        note("wait-enter")
        inject_during_wait()
        if case_id == "peer-during-wait" and wait_index == 0:
            assert progress is not None and progress._wake_pipe is not None
            wait_for_peer_transport(progress._wake_pipe[0].fileno())
        waits.append({"mode": "sleep", "timeoutUs": round(timeout * 1_000_000), "result": "timeout"})
        note("wait-exit")
        if case_id == "stale-wake" and wait_index == 0:
            nonlocal stale_poll_pending
            stale_poll_pending = True
        finish_without_signal_if_due("timeout")
        wait_index += 1

    def poll(owner, items):
        nonlocal native_done, stale_poll_pending
        if case_id == "submit-before-wait" and not any(
            name == "submit" for name in events
        ):
            note("submit")
            owner.submit("submit")

        if owner._stop_requested and stop_case and "handle-stop" not in events:
            note("handle-stop")

        handled = False
        for item in items:
            if item == "submit":
                note("handle-submit")
                handled = True
            elif item == "submit-a":
                note("handle-submit-a")
                handled = True
            elif item == "submit-b":
                note("handle-submit-b")
                handled = True
            else:
                raise ValueError(f"unexpected backend item: {item!r}")

        if case_id == "peer-during-wait" and peer_channel is not None:
            messages = peer_channel.recv()
            if any(message == b"lean-active-wake-peer" for message, _ in messages):
                note("handle-peer")
                handled = True

        if stale_poll_pending and not native_done:
            note("poll-empty")
            stale_poll_pending = False

        completed = False
        if (
            not stop_case
            and native_agent is not None
            and transfer_id in owner._active_transfers
        ):
            if handled:
                native_done = True
            result = owner.poll_transfer(transfer_id)
            if result is not None:
                completed = True
                if case_id in ("no-signal", "stale-wake"):
                    note("native-done")
                # End the deterministic fixture without adding an unplanned wait.
                owner._submissions.put(progress_module._STOP)

        return {}, handled or completed

    real_time = progress_module.time
    progress_module.time = SimpleNamespace(
        **{**vars(real_time), "sleep": scripted_sleep}
    )
    try:
        progress = progress_module._KVCRProgress(
            initialize,
            poll,
            list,
            lambda: peer_channel.close() if peer_channel is not None else None,
            wait_for_input=scripted_wait,
            startup_timeout_seconds=1,
        )
        # Activate the synchronous replay path before the source loop begins.
        progress._activate.set()
        if case_id == "stale-wake":
            # The byte is stale: the next poll still sees the native handle pending.
            # Install it just after the source creates its private pipe below.
            original_initialize = initialize

            def initialize_with_stale_wake(owner):
                original_initialize(owner)
                if owner._wake_pipe is None:
                    raise RuntimeError("progress source did not create its wake pipe")
                note("stale-wake")
                os.write(owner._wake_pipe[2], b"\0")

            progress._initialize = initialize_with_stale_wake
        progress._run()
        progress.raise_if_failed()
        if stop_case:
            note("thread-stopped")
        return {
            "waits": waits,
            "events": events,
            "nativeCompletionChecks": 0 if native_agent is None else native_agent.checks,
            "nativeHandleReleases": 0 if native_agent is None else native_agent.releases,
        }
    finally:
        progress_module.time = real_time


def _worker_main(source: Path) -> int:
    sys.path.insert(0, str(source.resolve() / "src"))
    try:
        plans = [json.loads(line) for line in sys.stdin if line.strip()]
        for plan in plans:
            print(json.dumps(_capture_plan(plan), separators=(",", ":")))
        return 0
    except Exception as error:
        print(f"KVCR active-wake worker error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


def capture_arm(python: Path, source: Path, plans: list[dict], arm: str) -> list[dict]:
    payload = "".join(json.dumps(plan, separators=(",", ":")) + "\n" for plan in plans)
    result = run_process(
        [python, "-B", Path(__file__).resolve(), "--worker-source", source],
        stdin=payload,
        timeout=120,
    )
    if result.returncode:
        raise ReplayError(result.stderr.strip() or result.stdout.strip() or f"{arm} replay failed")
    try:
        captures = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    except json.JSONDecodeError as error:
        raise ReplayError(f"{arm} worker emitted malformed JSON: {error}") from error
    if len(captures) != len(plans):
        raise ReplayError(f"{arm} worker returned {len(captures)} traces for {len(plans)} plans")
    return captures


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-source", type=Path, default=DEFAULT_STOCK_SOURCE)
    parser.add_argument("--candidate-source", type=Path, default=DEFAULT_CANDIDATE_SOURCE)
    parser.add_argument("--lean", type=Path, default=DEFAULT_LEAN)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker-source", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_source:
        return _worker_main(args.worker_source)
    if not args.output:
        parser.error("--output is required")

    output = args.output.expanduser().resolve()
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        stock_source = args.stock_source.expanduser().resolve()
        candidate_source = args.candidate_source.expanduser().resolve()
        python = args.python.expanduser().absolute()
        lean = args.lean.expanduser().resolve()
        stock_before = source_snapshot(stock_source)
        candidate_before = source_snapshot(candidate_source)
        if stock_before["revision"] != STOCK_REVISION:
            raise ReplayError(f"stock source is {stock_before['revision']}, expected {STOCK_REVISION}")
        if stock_before["trackedChanges"] or candidate_before["trackedChanges"]:
            raise ReplayError("stock and candidate source checkouts must have clean tracked files")
        if stock_before["progressSha256"] == candidate_before["progressSha256"]:
            raise ReplayError("candidate progress.py is identical to the stock source")

        plans = generated_plans(lean)
        stock_rows = capture_arm(python, stock_source, plans, "stock")
        candidate_rows = capture_arm(python, candidate_source, plans, "candidate")
        rows = [
            {"plan": plan, "stock": stock, "candidate": candidate}
            for plan, stock, candidate in zip(plans, stock_rows, candidate_rows, strict=True)
        ]
        receipt = {
            "schemaVersion": 1,
            "kind": CAPTURE_KIND,
            "sources": {"stock": stock_before, "candidate": candidate_before},
            "rows": rows,
        }
        write_json(output, receipt)
        stock_after = source_snapshot(stock_source)
        candidate_after = source_snapshot(candidate_source)
        if stock_after != stock_before or candidate_after != candidate_before:
            raise ReplayError("KVCR source identity changed during replay")
        check = run_process([lean, "check-kvcr-active-wake", output], timeout=30)
        if check.returncode:
            raise ReplayError(check.stderr.strip() or check.stdout.strip() or "Lean rejected the replay")
        print(json.dumps({"status": "accepted", "receipt": str(output), "lean": json.loads(check.stdout)}))
        return 0
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, ReplayError) as error:
        print(json.dumps({"status": "error", "error": str(error), "receipt": str(output)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
