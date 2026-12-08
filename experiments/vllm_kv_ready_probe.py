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
EXTERNAL_HEADER = "x-dyno-lean-dynamo-id"
MAX_ATTEMPTS = 256
MAX_BUFFERED_ATTEMPTS = 1024
_attempts = {}
_overflow_recorded = False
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
    temporary.write_bytes(json_bytes({"schemaVersion": 1, "mode": "buffered", "enginePid": os.getpid(),
                                      "eventCount": len(events), "traceSha256": sha256(raw)}))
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


def record_ready(request, failed: bool) -> None:
    global _overflow_recorded
    if not TRACE_FILE or _closed or request.request_id in _attempts:
        return
    external_id = (request.trace_headers or {}).get(EXTERNAL_HEADER)
    if not external_id:
        return
    limit = MAX_BUFFERED_ATTEMPTS if TRACE_FLUSH_FIFO else MAX_ATTEMPTS
    if len(_attempts) == limit:
        if not _overflow_recorded:
            write_event({"event": "overflow", "limit": limit})
            _overflow_recorded = True
        return
    _attempts[request.request_id] = None if failed else external_id
    write_event({"event": "kv_failed" if failed else "kv_ready", "engineRequestId": request.request_id,
                 "dynamoRequestId": external_id, "timeNs": time.clock_gettime_ns(time.CLOCK_MONOTONIC)})


def record_scheduled(request, scheduled_timestamp: float) -> None:
    if not TRACE_FILE or not (external_id := _attempts.get(request.request_id)):
        return
    _attempts[request.request_id] = None
    write_event({"event": "first_scheduled_after_ready", "engineRequestId": request.request_id,
                 "dynamoRequestId": external_id, "timeNs": round(scheduled_timestamp * 1_000_000_000)})


def prepare(source: Path, output: Path) -> None:
    imports = "from experiments import vllm_kv_ready_probe as _dyno_kv_probe\n\n"
    ipc = "        # Add the EngineCoreRequest to EngineCore (separate process).\n        await self.engine_core.add_request_async(request)"
    ready = "                self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)\n            else:"
    schedule = "                # A resumed request is re-sent in full, like a new one: its"
    patches = {
        "async_llm.py": (("import vllm.envs as envs", imports + "import vllm.envs as envs"),
                         (ipc, "        _dyno_kv_probe.carry_dynamo_id(request)\n" + ipc)),
        "scheduler.py": (("from vllm.compilation.cuda_graph import CUDAGraphStat",
                          imports + "from vllm.compilation.cuda_graph import CUDAGraphStat"),
                         (ready, "                _dyno_kv_probe.record_ready(req, req_id in self.failed_recving_kv_req_ids)\n" + ready),
                         (schedule, "                _dyno_kv_probe.record_scheduled(request, scheduled_timestamp)\n" + schedule)),
    }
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
