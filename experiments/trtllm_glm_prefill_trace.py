"""Bounded diagnostic events installed only in the pinned GLM prefill image."""

from contextlib import nullcontext
from hashlib import blake2b
import json
import os
import socket
from threading import Lock
from time import monotonic_ns, time_ns

from tensorrt_llm.logger import logger


MARKER = "DYNO_LEAN_GLM_PREFILL "
NS_RANGE = "dyno_lean.glm_prefill"
SCOPE = os.environ.get("DYNO_LEAN_GLM_TRACE_SCOPE")
ENABLED = os.environ.get("DYNO_LEAN_GLM_PREFILL_TRACE") == "1" and bool(SCOPE)
NVTX = ENABLED and os.environ.get("DYNO_LEAN_GLM_PREFILL_NVTX") == "1"
STRIDE = 8
EVENT_LIMIT = 100_000
_lock = Lock()
_pid = None
_epoch = None
_rows = 0
_host = socket.gethostname() if ENABLED else None


def selected(native_id):
    return ENABLED and blake2b(str(native_id).encode(), digest_size=1).digest()[0] < 256 // STRIDE


def emit(event, **fields):
    global _pid, _epoch, _rows
    if not ENABLED:
        return
    with _lock:
        pid = os.getpid()
        if pid != _pid:
            _pid, _epoch, _rows = pid, time_ns(), 0
        if _rows > EVENT_LIMIT:
            return
        if _rows == EVENT_LIMIT:
            event, fields = "limit", {}
        _rows += 1
        row = {"schemaVersion": 1, "event": event, "scope": SCOPE, "hostname": _host,
               "pid": _pid, "processEpoch": _epoch, "sequence": _rows, **fields}
    logger.info(MARKER + json.dumps(row, separators=(",", ":")))


def rpc(request_id, client_id, trace_headers):
    headers = trace_headers or {}
    emit("rpc", requestId=request_id, clientId=int(client_id),
         traceparent=headers.get("traceparent"), timestampNs=monotonic_ns())


def context_rows(scheduled):
    return [{"nativeId": int(req.request_id), "clientId": int(req.py_client_id)}
            for req in scheduled.context_requests if req.is_first_context_chunk and not req.is_dummy
            and req.py_client_id is not None and selected(int(req.request_id))]


def scheduled(executor, batch):
    if rows := context_rows(batch):
        emit("scheduled", rank=executor.global_rank, iteration=executor.iter_counter,
             timestampNs=monotonic_ns(), requests=rows)


def forward(executor, batch):
    if not (rows := context_rows(batch)):
        return nullcontext()
    key = f"{NS_RANGE}/{SCOPE}/{os.getpid()}/{executor.global_rank}/{executor.iter_counter}"
    emit("forward", rank=executor.global_rank, iteration=executor.iter_counter,
         timestampNs=monotonic_ns(), marker=key if NVTX else None, requests=rows)
    if NVTX:
        from torch.cuda import nvtx

        return nvtx.range(key)
    return nullcontext()
