"""Passive receive timing for the sealed GB300 vLLM image."""

import argparse
import ast
from dataclasses import dataclass
import os
from pathlib import Path
from threading import Thread
from time import monotonic_ns

from dynosim.capture import json_bytes, rows_bytes, sha256


SOURCE_SHA256 = "2a7cfaaedae6ef3e3b9fb6b43f3042a57f34de387015e283a2f19c5ae3df5a58"
MAX_ATTEMPTS = 1024


def clock_domain() -> dict:
    offsets = Path("/proc/self/timens_offsets").read_text().splitlines()
    monotonic = next(line.split()[1:] for line in offsets if line.split()[0] == "monotonic")
    return {"clock": "CLOCK_MONOTONIC", "bootId": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "timeNamespace": os.readlink("/proc/self/ns/time"), "monotonicOffset": " ".join(monotonic)}


@dataclass
class PollBounds:
    last_pending_start_ns: int | None = None
    last_done_return_ns: int = 0
    handles_done: int = 0


class ReceiveTrace:
    def __init__(self, path: Path | None, fifo: Path | None, capacity: int = MAX_ATTEMPTS):
        if (path is None) != (fifo is None) or capacity < 1:
            raise ValueError("the receive probe requires a trace path, flush FIFO and a positive limit")
        self.path, self.fifo, self.capacity = path, fifo, capacity
        self.pending: dict[str, PollBounds] = {}
        self.terminal: dict[str, dict] = {}
        self.overflow = False
        self.invalid = 0
        self.closed = False
        self.thread: Thread | None = None

    @property
    def enabled(self) -> bool:
        return self.path is not None and not self.closed

    def observe_poll(self, request_id: str, state: str, start_ns: int, return_ns: int) -> None:
        if self.closed:
            return
        if self.path is None or not request_id or not 0 < start_ns <= return_ns or request_id in self.terminal:
            self.invalid += 1
            return
        bounds = self.pending.get(request_id)
        if bounds is None:
            if len(self.pending) + len(self.terminal) >= self.capacity:
                self.overflow = True
                return
            bounds = self.pending[request_id] = PollBounds()
        if state == "PROC":
            bounds.last_pending_start_ns = max(bounds.last_pending_start_ns or 0, start_ns)
        elif state == "DONE":
            bounds.last_done_return_ns = max(bounds.last_done_return_ns, return_ns)
            bounds.handles_done += 1

    def publish(self, completed: set[str], failed: set[str], time_ns: int) -> None:
        if self.closed:
            return
        if failed - completed:
            self.invalid += 1
        for request_id in sorted(completed):
            if not request_id or request_id in self.terminal:
                self.invalid += 1
                continue
            bounds = self.pending.pop(request_id, None)
            if bounds is None:
                if len(self.pending) + len(self.terminal) >= self.capacity:
                    self.overflow = True
                    continue
                bounds = PollBounds()
            ok = request_id not in failed
            done = bounds.last_done_return_ns if ok and bounds.handles_done else None
            lower = bounds.last_pending_start_ns if done is not None else None
            if done is not None and (done > time_ns or (lower is not None and lower >= done)):
                self.invalid += 1
            self.terminal[request_id] = {"engineRequestId": request_id, "workerPid": os.getpid(),
                                         "lastPendingPollStartNs": lower, "allDoneObservedNs": done,
                                         "workerPublishNs": time_ns, "handlesDone": bounds.handles_done, "success": ok}
        if self.terminal and self.thread is None and self.fifo is not None:
            self.thread = Thread(target=self.flush, daemon=True, name="dyno-lean-nixl-flush")
            self.thread.start()

    def flush(self) -> None:
        assert self.path is not None and self.fifo is not None
        self.fifo.with_suffix(".armed").touch(exist_ok=False)
        with self.fifo.open("rb", buffering=0) as command:
            if command.read(1) != b"F":
                return
        self.closed = True
        rows = list(self.terminal.values())
        raw = rows_bytes(rows)
        self.path.write_bytes(raw)
        receipt = self.path.with_suffix(".receipt.json")
        temp = receipt.with_suffix(".tmp")
        temp.write_bytes(json_bytes({"schemaVersion": 1, "kind": "nixl-receive-poll-bracket", "workerPid": os.getpid(),
                                     "clockDomain": clock_domain(), "traceSha256": sha256(raw), "eventCount": len(rows),
                                     "invalidObservations": self.invalid, "overflow": self.overflow,
                                     "pendingAttempts": len(self.pending)}))
        temp.replace(receipt)


trace_path = os.environ.get("DYNO_LEAN_NIXL_RECEIVE_FILE")
trace_fifo = os.environ.get("DYNO_LEAN_NIXL_RECEIVE_FLUSH_FIFO")
trace = ReceiveTrace(Path(trace_path) if trace_path else None, Path(trace_fifo) if trace_fifo else None)


def prepare(source: Path, output: Path) -> None:
    raw = source.read_bytes()
    if sha256(raw) != SOURCE_SHA256:
        raise ValueError("the NIXL base worker does not match the sealed GB300 image source")
    imports = "from vllm.logger import init_logger"
    poll = "                    xfer_state = self.nixl_wrapper.check_xfer_state(handle)"
    publish = "        return KVConnectorTransferResults(\n            finished_sending=done_sending,"
    probes = (
        (imports, "from experiments.vllm_nixl_receive_probe import monotonic_ns as _nixl_clock, trace as _nixl_trace\n" + imports),
        (poll, "                    capture_rx = _nixl_trace.enabled and transfers is self._recving_transfers\n"
               "                    start_ns = _nixl_clock() if capture_rx else 0\n" + poll + "\n"
               "                    if capture_rx:\n"
               "                        _nixl_trace.observe_poll(req_id, xfer_state, start_ns, _nixl_clock())"),
        (publish, "        if _nixl_trace.enabled and done_recving:\n"
                  "            _nixl_trace.publish(done_recving, failed_recv_reqs, _nixl_clock())\n" + publish),
    )
    code = raw.decode()
    for anchor, replacement in probes:
        if code.count(anchor) != 1:
            raise ValueError("ambiguous NIXL receive hook")
        code = code.replace(anchor, replacement, 1)
    ast.parse(code, filename=source.name)
    output.mkdir()
    instrumented = code.encode()
    (output / "base_worker.py").write_bytes(instrumented)
    (output / "nixl-probe-receipt.json").write_bytes(json_bytes({
        "kind": "vllm-nixl-receive-probe-source", "schemaVersion": 1, "sourceSha256": SOURCE_SHA256,
        "instrumentedSha256": sha256(instrumented), "probeSha256": sha256(Path(__file__).read_bytes()),
    }))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
