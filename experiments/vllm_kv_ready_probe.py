"""Prepare and run the GB300 vLLM decode-readiness qualification probe."""

import argparse
import ast
import json
import os
from pathlib import Path
from threading import Thread
import time

from dynosim.capture import json_bytes, rows_bytes, sha256


TRACE_FILE = os.environ.get("DYNO_LEAN_KV_READY_FILE")
TRACE_FLUSH_FIFO = os.environ.get("DYNO_LEAN_KV_READY_FLUSH_FIFO")
HANDOFF = os.environ.get("DYNO_LEAN_KV_READY_HANDOFF") == "1"
if HANDOFF and TRACE_FILE and not TRACE_FLUSH_FIFO:
    raise ValueError("the decoder handoff probe requires buffered capture")
EXTERNAL_HEADER = "x-dyno-lean-dynamo-id"
MAX_ATTEMPTS = 256
MAX_BUFFERED_ATTEMPTS = 1024
_attempts = {}
_overflow_recorded = False
_invalid_transitions = 0
_events = []
_closed = False
SOURCE_SHA256 = {
    "async_llm.py": "bd4368ed97b9b1b10b9cf32bd043089f788b078e047233f186811c6ed0355601",
    "scheduler.py": "8f5bd5d0a4ee344d23466fdb842716042673f6c9a081d5c80bae565a9d514b41",
}


def carry_dynamo_id(request) -> None:
    if TRACE_FILE and request.external_req_id:
        request.trace_headers = {**(request.trace_headers or {}), EXTERNAL_HEADER: request.external_req_id}


def readiness_receipt(trace: Path) -> Path:
    return trace.with_name(f"{trace.stem}-receipt.json")


def flush_after_capture() -> None:
    global _closed
    # One EngineCore owns this FIFO. The reader waits in the kernel while offers run.
    Path(TRACE_FLUSH_FIFO).with_suffix(".armed").touch(exist_ok=False)
    with open(TRACE_FLUSH_FIFO, "rb", buffering=0) as command:
        if command.read(1) != b"F":
            return
    _closed = True
    events = _events.copy()
    trace = Path(TRACE_FILE)
    raw = rows_bytes(events)
    trace.write_bytes(raw)
    receipt = readiness_receipt(trace)
    temporary = receipt.with_suffix(".tmp")
    receipt_data = {"schemaVersion": 1, "mode": "buffered", "enginePid": os.getpid(),
                    "eventCount": len(events), "traceSha256": sha256(raw)}
    if HANDOFF:
        receipt_data["invalidAttemptTransitions"] = _invalid_transitions
    if os.environ.get("DYNO_LEAN_NIXL_RECEIVE_FILE"):
        from .vllm_nixl_receive_probe import clock_domain

        receipt_data["clockDomain"] = clock_domain()
    temporary.write_bytes(json_bytes(receipt_data))
    temporary.replace(receipt)


def write_event(event: dict) -> None:
    if _closed:
        return
    event = {"enginePid": os.getpid(), **event}
    if TRACE_FLUSH_FIFO:
        _events.append(event)
        if len(_events) == 1:
            Thread(target=flush_after_capture, daemon=True, name="dyno-lean-ready-flush").start()
    else:
        with open(TRACE_FILE, "a", encoding="utf-8") as output:
            output.write(json.dumps(event, separators=(",", ":")) + "\n")


def space_for_attempt() -> bool:
    global _overflow_recorded
    limit = MAX_BUFFERED_ATTEMPTS if TRACE_FLUSH_FIFO else MAX_ATTEMPTS
    if len(_attempts) < limit:
        return True
    if not _overflow_recorded:
        write_event({"event": "overflow", "limit": limit})
        _overflow_recorded = True
    return False


def write_attempt_event(request, external_id, event: str, time_ns: int | None = None) -> None:
    write_event({"event": event, "engineRequestId": request.request_id, "dynamoRequestId": external_id,
                 "timeNs": time.clock_gettime_ns(time.CLOCK_MONOTONIC) if time_ns is None else time_ns})


def record_enqueue(request) -> None:
    global _invalid_transitions
    if not (HANDOFF and TRACE_FILE) or _closed:
        return
    if request.request_id in _attempts:
        # This source hook is only reached for a new scheduler request.
        _invalid_transitions += 1
        return
    if not space_for_attempt():
        return
    external_id = (request.trace_headers or {}).get(EXTERNAL_HEADER)
    # Preserve even unjoinable attempts so the entire cohort can be audited.
    _attempts[request.request_id] = (external_id, "decode_enqueue")
    write_attempt_event(request, external_id, "decode_enqueue")


def handoff_transition(request, previous: str, event: str, time_ns: int | None = None) -> None:
    global _invalid_transitions
    attempt = _attempts.get(request.request_id)
    if attempt is None:
        _invalid_transitions += 1
        return
    external_id, stage = attempt
    if stage == event:
        return
    if stage != previous:
        _invalid_transitions += 1
        return
    _attempts[request.request_id] = (external_id, event)
    write_attempt_event(request, external_id, event, time_ns)


def record_async_wait_started(request) -> None:
    if HANDOFF and TRACE_FILE and not _closed:
        handoff_transition(request, "decode_enqueue", "async_kv_wait_started")


def record_ready(request, failed: bool) -> None:
    if not TRACE_FILE or _closed:
        return
    event = "kv_failed" if failed else "kv_ready"
    if HANDOFF:
        handoff_transition(request, "async_kv_wait_started", event)
        return
    if request.request_id in _attempts:
        return
    external_id = (request.trace_headers or {}).get(EXTERNAL_HEADER)
    if not external_id or not space_for_attempt():
        return
    _attempts[request.request_id] = None if failed else external_id
    write_attempt_event(request, external_id, event)


def record_scheduled(request, scheduled_timestamp: float) -> None:
    if not TRACE_FILE or _closed:
        return
    if HANDOFF:
        attempt = _attempts.get(request.request_id)
        stage = attempt[1] if attempt else None
        if stage in ("first_scheduled_after_ready", "first_scheduled_without_async_kv", "kv_failed"):
            return
        if stage == "decode_enqueue":
            handoff_transition(request, stage, "first_scheduled_without_async_kv", round(scheduled_timestamp * 1e9))
        else:
            handoff_transition(request, "kv_ready", "first_scheduled_after_ready", round(scheduled_timestamp * 1e9))
        return
    if not (external_id := _attempts.get(request.request_id)):
        return
    _attempts[request.request_id] = None
    write_attempt_event(request, external_id, "first_scheduled_after_ready", round(scheduled_timestamp * 1e9))


def prepare(source: Path, output: Path, core_receive: bool = False) -> None:
    imports = "from experiments import vllm_kv_ready_probe as _dyno_kv_probe\n\n"
    ipc = "        # Add the EngineCoreRequest to EngineCore (separate process).\n        await self.engine_core.add_request_async(request)"
    enqueue = "            self._enqueue_waiting_request(request)\n            self.requests[request.request_id] = request"
    wait = "                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS"
    ready = "                self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)\n            else:"
    schedule = "                # A resumed request is re-sent in full, like a new one: its"
    patches = {
        "async_llm.py": (("import vllm.envs as envs", imports + "import vllm.envs as envs"),
                         (ipc, "        _dyno_kv_probe.carry_dynamo_id(request)\n" + ipc)),
        "scheduler.py": (("from vllm.compilation.cuda_graph import CUDAGraphStat",
                          imports + "from vllm.compilation.cuda_graph import CUDAGraphStat"),
                         (enqueue, enqueue + "\n            _dyno_kv_probe.record_enqueue(request)"),
                         (wait, wait + "\n                    _dyno_kv_probe.record_async_wait_started(request)"),
                         (ready, "                _dyno_kv_probe.record_ready(req, req_id in self.failed_recving_kv_req_ids)\n" + ready),
                         (schedule, "                _dyno_kv_probe.record_scheduled(request, scheduled_timestamp)\n" + schedule)),
    }
    if core_receive:
        entered = "        sampled_token_ids = model_runner_output.sampled_token_ids"
        consume = "            self._update_from_kv_xfer_finished(kv_connector_output)"
        patches["scheduler.py"] += (
            (entered, "        _dyno_kv_probe.record_receive_boundary(model_runner_output.kv_connector_output, "
                      "'schedulerUpdateEnteredNs')\n" + entered),
            (consume, "            _dyno_kv_probe.record_receive_boundary(kv_connector_output, 'connectorConsumeNs')\n" + consume),
        )
    patched = {}
    for name, replacements in patches.items():
        raw = (source / name).read_bytes()
        if sha256(raw) != SOURCE_SHA256[name]:
            raise ValueError(f"{name} does not match the sealed GB300 image source")
        code = raw.decode()
        for anchor, replacement in replacements:
            if code.count(anchor) != 1:
                raise ValueError(f"ambiguous probe hook in {name}")
            code = code.replace(anchor, replacement, 1)
        ast.parse(code, filename=name)
        patched[name] = code.encode()
    output.mkdir()
    for name, raw in patched.items():
        (output / name).write_bytes(raw)
    (output / "probe-receipt.json").write_bytes(json_bytes({
        "schemaVersion": 1, "kind": "vllm-kv-ready-probe-source", "sourceSha256": SOURCE_SHA256,
        "instrumentedSha256": {name: sha256(raw) for name, raw in patched.items()},
        "probeSha256": sha256(Path(__file__).read_bytes()),
    }))


def record_receive_boundary(connector_output, field: str) -> None:
    if not TRACE_FILE or _closed or not connector_output or not os.environ.get("DYNO_LEAN_NIXL_CORE_TIMING"):
        return
    from .vllm_nixl_receive_probe import trace

    if connector_output.finished_recving:
        trace.record_scheduler_boundary(connector_output.finished_recving, field, time.monotonic_ns())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
