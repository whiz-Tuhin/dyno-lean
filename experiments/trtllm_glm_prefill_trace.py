"""Bounded diagnostic events installed only in the pinned GLM prefill image."""

from contextlib import contextmanager, nullcontext
from hashlib import blake2b
import json
import os
import socket
from threading import Lock, get_native_id
from time import monotonic_ns, time_ns

from tensorrt_llm.logger import logger


MARKER = "DYNO_LEAN_GLM_PREFILL "
NS_RANGE = "dyno_lean.glm_prefill"
SCOPE = os.environ.get("DYNO_LEAN_GLM_TRACE_SCOPE")
ENABLED = os.environ.get("DYNO_LEAN_GLM_PREFILL_TRACE") == "1" and bool(SCOPE)
NVTX = ENABLED and os.environ.get("DYNO_LEAN_GLM_PREFILL_NVTX") == "1"
GRAPH_LAUNCH_STREAMS = NVTX and os.environ.get("DYNO_LEAN_GLM_GRAPH_LAUNCH_STREAMS") == "1"
NATIVE_TRANSFERS = ENABLED and os.environ.get("DYNO_LEAN_GLM_NATIVE_TRANSFERS") == "1"
STRIDE = 8
WORKSPACE_STRIDE = 64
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


def workspace_sample(executor):
    return ENABLED and not executor.is_warmup and executor.iter_counter % WORKSPACE_STRIDE == 0


def workspace(executor, candidates, admitted, generation):
    # Read the native workspace gate while the dropped chunks still carry their prior size.
    contexts = [
        {"nativeId": int(req.request_id), "clientId": int(req.py_client_id) if req.py_client_id is not None else None,
         "attended": executor._context_attended_kv_len(req),
         "estimatedCompute": executor._compute_scheduled_tokens([req], [])}
        for req in candidates
    ]
    emit("workspace", rank=executor.global_rank, iteration=executor.iter_counter,
         timestampNs=monotonic_ns(), workspaceCap=executor._get_ctx_mla_kv_len_cap(),
         tokenBudget=executor.max_num_tokens, generationEstimate=executor._compute_scheduled_tokens([], generation),
         candidates=contexts, admitted=[int(req.request_id) for req in admitted])


def forward_marker(executor):
    return f"{NS_RANGE}/{SCOPE}/{os.getpid()}/{executor.global_rank}/{executor.iter_counter}/{monotonic_ns()}"


@contextmanager
def executor_ordering_wait(executor, batch):
    if not GRAPH_LAUNCH_STREAMS or not context_rows(batch):
        yield None
        return
    from torch.cuda import nvtx
    from tensorrt_llm.dyno_lean_glm_graph_launch_marker import ORDERING_WAIT_PREFIX

    marker = forward_marker(executor)
    with nvtx.range(ORDERING_WAIT_PREFIX + marker):
        yield marker


@contextmanager
def forward(executor, batch, ordering_marker=None):
    rows = context_rows(batch)
    sampled_workspace = bool(batch.context_requests) and workspace_sample(executor)
    if not rows and not sampled_workspace:
        yield
        return
    if sampled_workspace:
        emit("workspaceForward", rank=executor.global_rank, iteration=executor.iter_counter,
             timestampNs=monotonic_ns(), issued=[int(req.request_id) for req in batch.context_requests])
    if not rows:
        yield
        return
    marker = None
    enclosing = nullcontext()
    graph_replays = nullcontext()
    if NVTX:
        from torch.cuda import nvtx

        marker = ordering_marker or forward_marker(executor)
        enclosing = nvtx.range(marker)
    if GRAPH_LAUNCH_STREAMS:
        import torch
        from tensorrt_llm.dyno_lean_glm_graph_launch_marker import mark_graph_replays

        graph_replays = mark_graph_replays(torch)
    with graph_replays:
        tid, started = get_native_id(), monotonic_ns()
        marker_pushed = None
        try:
            with enclosing:
                if marker is not None:
                    marker_pushed = monotonic_ns()
                yield
        finally:
            # Keep logging outside the measured range and preserve the pre-forward host timestamp.
            emit("forward", rank=executor.global_rank, iteration=executor.iter_counter,
                 timestampNs=started, threadId=tid, marker=marker, markerPushedNs=marker_pushed, requests=rows)
