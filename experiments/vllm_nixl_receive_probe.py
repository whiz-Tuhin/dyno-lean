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
CORE_SOURCE_SHA256 = "246bfaa944c6229aa5c75a66a0cfa94152014cfc1cb696a61e4bdbb1f5ac5bae"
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
        self.core_timing = os.environ.get("DYNO_LEAN_NIXL_CORE_TIMING") == "1"
        self.enqueued: dict[int, tuple[int, int, int]] = {}

    @property
    def enabled(self) -> bool:
        return self.path is not None and not self.closed

    @property
    def core_enabled(self) -> bool:
        return self.core_timing and self.enabled

    def enqueue(self, batch, step_ns: int, executed_ns: int, enqueued_ns: int) -> None:
        identity = id(batch)
        if identity in self.enqueued:
            self.invalid += 1
        self.enqueued[identity] = (step_ns, executed_ns, enqueued_ns)

    def dequeue(self, batch, step_ns: int, scheduled_ns: int, executed_ns: int, dequeued_ns: int) -> dict | None:
        submission = self.enqueued.pop(id(batch), None)
        if submission is None:
            self.invalid += 1
            return None
        submitted, returned, enqueued = submission
        return {"submitStepNs": submitted, "submitExecuteReturnedNs": returned, "futureEnqueuedNs": enqueued,
                "consumeStepNs": step_ns, "consumeScheduleReturnedNs": scheduled_ns,
                "consumeExecuteReturnedNs": executed_ns, "futureDequeuedNs": dequeued_ns}

    def record_core_output(self, request_ids, path: str, queued_batches: int, scheduled_tokens: int,
                           wait_started_ns: int, retrieved_ns: int, queue_phases: dict | None = None) -> None:
        for request_id in request_ids:
            row = self.terminal.get(request_id)
            if row is None or "modelOutputRetrievedNs" in row:
                self.invalid += 1
                continue
            row.update(engineStepPath=path, queuedBatches=queued_batches, scheduledTokens=scheduled_tokens,
                       outputWaitStartedNs=wait_started_ns, modelOutputRetrievedNs=retrieved_ns)
            if queue_phases is not None:
                row["queuePhases"] = queue_phases

    def record_scheduler_boundary(self, request_ids, field: str, time_ns: int) -> None:
        if not self.core_enabled:
            return
        for request_id in request_ids:
            row = self.terminal.get(request_id)
            if row is None or field in row:
                self.invalid += 1
                continue
            row[field] = time_ns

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


def patch_source(code: str, probes: tuple, filename: str) -> bytes:
    for anchor, replacement in probes:
        if code.count(anchor) != 1:
            raise ValueError(f"ambiguous receive timing hook in {filename}")
        code = code.replace(anchor, replacement, 1)
    ast.parse(code, filename=filename)
    return code.encode()


def queue_timing_hooks() -> tuple[tuple[str, str], ...]:
    queue = "        batch_queue = self.batch_queue"
    schedule = "            scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())"
    execute = "            if not self.is_mm_encoder_only:"
    pop = "        future, scheduler_output, exec_model_fut = batch_queue.pop()"
    enqueue_hooks = []
    for indent, batch in (("                ", "scheduler_output"), ("            ", "deferred_scheduler_output")):
        append = f"{indent}batch_queue.appendleft((future, {batch}, exec_future))"
        enqueue_hooks.append((append, f"{append}\n{indent}if receive_queue_active:\n"
                                    f"{indent}    _receive_trace.enqueue({batch}, receive_step, receive_execute, _receive_clock())"))
    return (
        (queue, "        receive_queue_active = _receive_trace.core_enabled\n"
                "        receive_step = _receive_clock() if receive_queue_active else 0\n"
                "        receive_schedule = receive_execute = receive_step\n" + queue),
        (schedule, schedule + "\n            if receive_queue_active:\n                receive_schedule = _receive_clock()"),
        (execute, "            if receive_queue_active:\n                receive_execute = _receive_clock()\n" + execute),
        (pop, pop + "\n        receive_queue = (_receive_trace.dequeue(scheduler_output, receive_step, receive_schedule,\n"
                    "                                                receive_execute, _receive_clock()) if receive_queue_active else None)"),
        *enqueue_hooks,
    )


def prepare_core(source: Path, *, queue_phases: bool = False) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != CORE_SOURCE_SHA256:
        raise ValueError("EngineCore does not match the sealed GB300 image source")
    imports = "import vllm.envs as envs"
    code = raw.decode()
    if code.count(imports) != 1:
        raise ValueError("ambiguous EngineCore probe import")
    code = code.replace(imports, "from experiments.vllm_nixl_receive_probe import monotonic_ns as _receive_clock, trace as _receive_trace\n" + imports)
    for method, next_method, label, queue_size in (
        ("step", "_wait_for_output", "direct", "0"),
        ("step_with_batch_queue", "", "batch-queue", "len(batch_queue)"),
    ):
        start = code.index(f"    def {method}(")
        end = (code.index(f"    def {next_method}(", start + 1) if next_method
               else code.index("\n    def ", start + 1))
        wait = "            model_output = self._wait_for_output(future)"
        aborts = "        self._process_aborts_queue()"
        update = "        engine_core_outputs = self.scheduler.update_from_output(\n            scheduler_output, model_output\n        )"
        queue_argument = ", receive_queue" if queue_phases and label == "batch-queue" else ""
        probes = (
            (wait, "            receive_clock_active = _receive_trace.core_enabled\n"
                   "            receive_wait_started = _receive_clock() if receive_clock_active else 0\n" + wait),
            (aborts, "        receive_retrieved = _receive_clock() if receive_clock_active else 0\n"
                     "        connector_result = model_output.kv_connector_output if receive_clock_active else None\n" + aborts),
            (update, "        if connector_result and connector_result.finished_recving:\n"
                     "            _receive_trace.record_core_output(connector_result.finished_recving, "
                     f"{label!r}, {queue_size}, scheduler_output.total_num_scheduled_tokens,\n"
                     f"                                              receive_wait_started, receive_retrieved{queue_argument})\n" + update),
        )
        if queue_argument:
            probes += queue_timing_hooks()
        # A method fragment is indented inside EngineCore. Validate syntax after restoring it.
        fragment = code[start:end]
        for anchor, replacement in probes:
            if fragment.count(anchor) != 1:
                raise ValueError(f"ambiguous EngineCore receive timing hook for {method}")
            fragment = fragment.replace(anchor, replacement, 1)
        code = code[:start] + fragment + code[end:]
    ast.parse(code, filename=source.name)
    return code.encode()


def prepare(source: Path, output: Path, core_source: Path | None = None, *, queue_phases: bool = False) -> None:
    if queue_phases and core_source is None:
        raise ValueError("queue phases require the sealed EngineCore source")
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
    instrumented = patch_source(raw.decode(), probes, source.name)
    instrumented_core = prepare_core(core_source, queue_phases=queue_phases) if core_source is not None else None
    output.mkdir()
    (output / "base_worker.py").write_bytes(instrumented)
    receipt = {
        "kind": "vllm-nixl-receive-probe-source", "schemaVersion": 1, "sourceSha256": SOURCE_SHA256,
        "instrumentedSha256": sha256(instrumented), "probeSha256": sha256(Path(__file__).read_bytes()),
    }
    if instrumented_core is not None:
        (output / "core.py").write_bytes(instrumented_core)
        receipt.update(coreSourceSha256=CORE_SOURCE_SHA256, instrumentedCoreSha256=sha256(instrumented_core))
    if queue_phases:
        receipt["queuePhases"] = True
    (output / "nixl-probe-receipt.json").write_bytes(json_bytes(receipt))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
