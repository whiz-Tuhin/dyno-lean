"""Sealed decode-only CUDA graph settings and replay counters."""

import json
import os
import re
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .vllm_forward_events import SOURCE_SHA256
from .vllm_nixl_receive_probe import patch_source


ENV = "DYNO_LEAN_DECODE_GRAPH"
BOUND_ENV = "DYNO_LEAN_DECODE_GRAPH_CAPTURE_BOUND"
CAPTURE_SIZES = [1, 2, 4, 8, 12, 16]
DECODE_KV_BLOCKS = 36608
SERVICE_CONTEXT_TOKENS = 4096
MODEL_STATE_SHA256 = "bb56dd4064fbef708ae09117c6b39adc168f70f1adc32e777ad1d9907812f1c9"
FIELDS = ("FULL", "NONE", "PIECEWISE")
enabled = os.environ.get(ENV) in {"0", "1"}
dispatches = dict.fromkeys(FIELDS, 0)
capture_bound = int(os.environ[BOUND_ENV]) if BOUND_ENV in os.environ else None
capture_calls = 0
context_batches = []


def settings(candidate: bool) -> dict:
    return {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY" if candidate else "NONE",
            "cudagraph_capture_sizes": CAPTURE_SIZES, "max_cudagraph_capture_size": max(CAPTURE_SIZES)}


def decode_arguments(worker: list[str], candidate: bool, *, native_attention: bool = False,
                     context_cap: int | None = None) -> list[str]:
    arguments = [*(arg for arg in worker if arg != "--enforce-eager"),
                 "--compilation-config", json.dumps(settings(candidate)),
                 "--kernel-config", json.dumps({"enable_jit_warmup": False}),
                 "--num-gpu-blocks-override", str(DECODE_KV_BLOCKS)]
    if native_attention:
        arguments.extend(["--attention-config", json.dumps({"use_trtllm_attention": False})])
    if context_cap is not None:
        arguments[arguments.index("--max-model-len") + 1] = str(context_cap)
    return arguments


def check_arguments(workers: dict, candidate: bool, blocks: list[int], *, native_attention: bool = False,
                    context_cap: int | None = None) -> None:
    prefill, decode = workers["prefill"], workers["decode"]
    expected = {"--compilation-config": settings(candidate), "--kernel-config": {"enable_jit_warmup": False},
                "--num-gpu-blocks-override": DECODE_KV_BLOCKS}
    if native_attention:
        expected["--attention-config"] = {"use_trtllm_attention": False}
    if context_cap is not None:
        expected["--max-model-len"] = context_cap
    if ("--enforce-eager" not in prefill or "--enforce-eager" in decode or blocks != [DECODE_KV_BLOCKS] * 2
            or any(decode.count(flag) != 1 or json.loads(decode[decode.index(flag) + 1]) != value
                   for flag, value in expected.items())):
        raise ValueError("the measured workers did not use the sealed decode graph and KV settings")


def check_decode_backend(log: Path, expected: str, context_cap: int | None = None) -> str:
    text = log.read_text(errors="replace")
    modes = set(re.findall(r"FlashInfer resolved query dtypes: .*?decode_backend=([\w-]+),", text))
    if modes != {expected}:
        raise ValueError(f"expected {expected} FlashInfer decode, observed {sorted(modes)}")
    if context_cap is not None:
        limits = set(re.findall(r"Initializing a V1 LLM engine .*?max_seq_len=(\d+)", text))
        if limits != {str(context_cap)}:
            raise ValueError(f"expected decode context limit {context_cap}, observed {sorted(limits)}")
    return expected


def record(mode: str) -> None:
    dispatches[mode] += 1


def check_capture_scope(runner) -> None:
    if (not enabled or capture_bound is None or not 0 < capture_bound < SERVICE_CONTEXT_TOKENS
            or runner.max_model_len != SERVICE_CONTEXT_TOKENS
            or runner.parallel_config.tensor_parallel_size != 1 or runner.dp_size != 1
            or runner.use_pp or runner.dcp_size != 1 or runner.pcp_manager is not None
            or runner.speculative_config is not None or runner.lora_config is not None
            or runner.is_encoder_decoder or runner.supports_mm_inputs or runner.ubatch_runner is not None):
        raise ValueError("guarded decode graphs require the sealed single-rank 4,096-token decoder")


def capture_context_limit(service_limit: int) -> int:
    if capture_bound is None:
        return service_limit
    if service_limit != SERVICE_CONTEXT_TOKENS:
        raise ValueError("guarded decode graphs must retain the stock context limit")
    global capture_calls
    capture_calls += 1
    return capture_bound


def record_context(mode: str, computed, scheduled) -> None:
    context_batches.append([mode, computed.tolist(), scheduled.tolist()])


def context_snapshot() -> dict | None:
    if capture_bound is None:
        return None
    return {"bound": capture_bound, "captureCalls": capture_calls, "batches": context_batches.copy()}


def output_profile(reference: list[dict], outcomes: list[dict]) -> dict:
    """Summarize prompt-level agreement without retaining token IDs in the receipt."""
    prompts = {row["offerId"]: (ordinal, row["tokenIds"]) for ordinal, row in enumerate(reference, 1)}
    variants = {ordinal: set() for ordinal, _ in prompts.values()}
    differences = {}
    completed = 0
    for row in outcomes:
        if row["status"] != "completed":
            continue
        stimulus, marker, repeat = row["id"].rpartition("-repeat")
        prompt, load_marker, rate = stimulus.rpartition("-load")
        if not marker or not load_marker or not rate.isdecimal() or not repeat.isdecimal() or prompt not in prompts:
            raise ValueError("decode graph output does not match the frozen repeated prompt set")
        ordinal, expected = prompts[prompt]
        tokens = row["tokenIds"]
        completed += 1
        variants[ordinal].add(sha256(json_bytes(tokens)))
        if tokens != expected:
            position = next((index for index, (old, new) in enumerate(zip(expected, tokens), 1) if old != new),
                            min(len(expected), len(tokens)) + 1)
            differences.setdefault(ordinal, []).append(position)
    return {"stableAcrossRepeats": completed == len(outcomes) and all(len(digests) == 1 for digests in variants.values()),
            "profileSha256": sha256(json_bytes([sorted(digests) for digests in variants.values()])),
            "changedPrompts": [{"promptOrdinal": ordinal, "changedOffers": len(positions),
                                 "firstDifferingTokenPositions": sorted(set(positions))}
                                for ordinal, positions in sorted(differences.items())]}


def paired_outputs(control: list[dict], candidate: list[dict]) -> dict:
    baseline = {row["id"]: row["tokenIds"] for row in control if row["status"] == "completed"}
    treatment = {row["id"]: row["tokenIds"] for row in candidate if row["status"] == "completed"}
    common = baseline.keys() & treatment.keys()
    return {"comparedOffers": len(common), "changedOffers": sum(baseline[key] != treatment[key] for key in common)}


def instrument_runner(source: Path, *, guarded: bool = False) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != SOURCE_SHA256:
        raise ValueError("GPU model runner differs from the pinned graph source")
    imports = "from vllm.logger import init_logger"
    finish = "        self.kv_connector.finish_forward()\n\n        if self.is_last_pp_rank:"
    record_forward = "        if _graph_dispatch.enabled and not dummy_run:\n            _graph_dispatch.record(batch_desc.cg_mode.name)\n"
    if guarded:
        record_forward += ("            if graph_computed is not None:\n"
                           "                _graph_dispatch.record_context(batch_desc.cg_mode.name, graph_computed, graph_scheduled)\n")
    changes = (
        (imports, "from experiments import vllm_decode_graph as _graph_dispatch\n" + imports),
        (finish, record_forward + finish),
    )
    if guarded:
        capture = "        assert self.cudagraph_manager is not None\n        capture_encoder = ("
        dispatch = "        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp("
        eager = "            need_eager=is_profile or skip_compiled,"
        empty = "        if batch_desc.num_tokens == 0:\n            # All DP ranks have zero tokens to run."
        changes += (
            (capture, "        if _graph_dispatch.capture_bound is not None:\n"
                      "            _graph_dispatch.check_capture_scope(self)\n" + capture),
            (dispatch, "        graph_computed = graph_scheduled = None\n"
                       "        outside_graph_context = False\n"
                       "        if _graph_dispatch.capture_bound is not None and not dummy_run:\n"
                       "            graph_computed = self.req_states.num_computed_tokens_np[batch_req_state.idx_mapping_np]\n"
                       "            graph_scheduled = batch_req_state.num_scheduled_tokens\n"
                       "            outside_graph_context = (graph_computed + graph_scheduled).max() > _graph_dispatch.capture_bound\n"
                       + dispatch),
            (eager, "            need_eager=is_profile or skip_compiled or outside_graph_context,"),
            (empty, "        if outside_graph_context and batch_desc.cg_mode != CUDAGraphMode.NONE:\n"
                    "            raise RuntimeError('oversized decode batch did not select eager execution')\n\n" + empty),
        )
    return patch_source(raw.decode(), changes, source.name)


def instrument_model_state(source: Path) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != MODEL_STATE_SHA256:
        raise ValueError("model state differs from the pinned graph capture source")
    imports = "from typing import Any"
    limit = "            max_seq_len = self.max_model_len"
    return patch_source(raw.decode(), (
        (imports, imports + "\n\nfrom experiments.vllm_decode_graph import capture_context_limit"),
        (limit, "            max_seq_len = capture_context_limit(self.max_model_len)"),
    ), source.name)
