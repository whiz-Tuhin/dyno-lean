"""Collect actual decode replay buckets with CPU scheduler membership."""

import os
from pathlib import Path
import re
from threading import Lock

from dynosim.capture import json_bytes
from .sglang_decode_graph import AFTER, BEFORE, CAPTURE_SIZES


TRACE_ENV = "DYNO_LEAN_SGLANG_DECODE_STEPS"
TRACE_NAME = "sglang-decode-steps.json"
GPU_UUID = re.compile(r"(?:GPU-)?([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})", re.I)
MAX_STEPS = 12_000
_lock = Lock()
_rows = None
_worker_uuid = None


def snapshot(name: str, directory: Path) -> None:
    global _rows, _worker_uuid
    if os.environ.get(TRACE_ENV) != "1":
        return
    with _lock:
        if name == BEFORE and _rows is None:
            _rows = []
            return
        if name != AFTER or not _rows or _worker_uuid is None:
            raise RuntimeError("SGLang step trace failed to observe an armed decode window")
        payload = {"schemaVersion": 1, "kind": "sglang-decode-step-trace", "pid": os.getpid(),
                   "gpuUuid": _worker_uuid, "steps": _rows}
        _rows = None
        _worker_uuid = None
    path = directory / TRACE_NAME
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(json_bytes(payload))
    temporary.replace(path)


def record(torch, runner, batch, forward_batch, output) -> None:
    """Called immediately after the target's actual forward returns."""
    if _rows is None or not forward_batch.forward_mode.is_decode():
        return
    global _worker_uuid
    with _lock:
        if _rows is None:
            return
        if len(_rows) >= MAX_STEPS:
            raise RuntimeError("SGLang step trace exceeded the sealed diagnostic budget")
        if (batch is None or runner.is_draft_worker or runner.device != "cuda"
                or runner.ps.tp_size != 1 or runner.ps.pp_size != 1
                or not runner.spec_algorithm.is_none()):
            raise RuntimeError("SGLang step trace requires single-rank, non-speculative CUDA decode")
        if _worker_uuid is None:
            if torch.cuda.device_count() != 1:
                raise RuntimeError("SGLang step trace requires exactly one visible GPU")
            uuid = GPU_UUID.fullmatch(str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid))
            if uuid is None:
                raise RuntimeError("SGLang worker did not expose an actual GPU UUID")
            _worker_uuid = "GPU-" + uuid[1].lower()
        # Read the original ScheduleBatch CPU vector, not a graph's padded ForwardBatch view.
        real = forward_batch.batch_size
        lengths = batch.seq_lens_cpu
        if lengths is None or lengths.device.type != "cpu" or len(lengths) != real or len(batch.reqs) != real:
            raise RuntimeError("SGLang CPU decode membership differs from the logical forward rows")
        bucket = None
        if output.can_run_graph:
            graph = runner.decode_cuda_graph_runner
            bucket = graph.bs
            if (graph.raw_bs != real or bucket < real or bucket not in CAPTURE_SIZES
                    or graph._replay_graph_key.size != bucket):
                raise RuntimeError("SGLang full replay key differs from the executed logical batch")
        members = []
        for request, seq_len in zip(batch.reqs, lengths.tolist(), strict=True):
            prompt_len = len(request.origin_input_ids)
            position = seq_len - prompt_len + 1
            if not isinstance(request.rid, str) or position < 2:
                raise RuntimeError("SGLang decode member does not have a valid generated-token position")
            members.append({"sglangRequestId": request.rid, "inputTokens": prompt_len,
                            "sequenceTokens": seq_len, "generatedTokenPosition": position})
        _rows.append({"modelForwardId": runner.forward_pass_id, "scheduleForwardIter": batch.forward_iter,
                      "logicalBatchSize": real, "replayMode": "FULL" if output.can_run_graph else "NONE",
                      "actualGraphBucket": bucket, "members": members})
