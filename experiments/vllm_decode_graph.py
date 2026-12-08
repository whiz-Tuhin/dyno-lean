"""Sealed decode-only CUDA graph settings and replay counters."""

import json
import os
from pathlib import Path

from dynosim.capture import sha256
from .vllm_forward_events import SOURCE_SHA256
from .vllm_nixl_receive_probe import patch_source


ENV = "DYNO_LEAN_DECODE_GRAPH"
CAPTURE_SIZES = [1, 2, 4, 8, 12, 16]
DECODE_KV_BLOCKS = 36608
FIELDS = ("FULL", "NONE", "PIECEWISE")
enabled = os.environ.get(ENV) in {"0", "1"}
dispatches = dict.fromkeys(FIELDS, 0)


def settings(candidate: bool) -> dict:
    return {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY" if candidate else "NONE",
            "cudagraph_capture_sizes": CAPTURE_SIZES, "max_cudagraph_capture_size": max(CAPTURE_SIZES)}


def decode_arguments(worker: list[str], candidate: bool) -> list[str]:
    return [*(arg for arg in worker if arg != "--enforce-eager"),
            "--compilation-config", json.dumps(settings(candidate)),
            "--kernel-config", json.dumps({"enable_jit_warmup": False}),
            "--num-gpu-blocks-override", str(DECODE_KV_BLOCKS)]


def check_arguments(workers: dict, candidate: bool, blocks: list[int]) -> None:
    prefill, decode = workers["prefill"], workers["decode"]
    expected = {"--compilation-config": settings(candidate), "--kernel-config": {"enable_jit_warmup": False},
                "--num-gpu-blocks-override": DECODE_KV_BLOCKS}
    if ("--enforce-eager" not in prefill or "--enforce-eager" in decode or blocks != [DECODE_KV_BLOCKS] * 2
            or any(decode.count(flag) != 1 or json.loads(decode[decode.index(flag) + 1]) != value
                   for flag, value in expected.items())):
        raise ValueError("the measured workers did not use the sealed decode graph and KV settings")


def record(mode: str) -> None:
    dispatches[mode] += 1


def instrument_runner(source: Path) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != SOURCE_SHA256:
        raise ValueError("GPU model runner differs from the pinned graph source")
    imports = "from vllm.logger import init_logger"
    finish = "        self.kv_connector.finish_forward()\n\n        if self.is_last_pp_rank:"
    return patch_source(raw.decode(), (
        (imports, "from experiments import vllm_decode_graph as _graph_dispatch\n" + imports),
        (finish, "        if _graph_dispatch.enabled and not dummy_run:\n"
                 "            _graph_dispatch.record(batch_desc.cg_mode.name)\n" + finish),
    ), source.name)
