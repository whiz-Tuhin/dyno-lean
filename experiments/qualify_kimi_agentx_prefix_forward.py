"""Qualify the exact AgentX model call sites using scripted CUDA completions."""

import argparse
import ast
from copy import deepcopy
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from dynosim.capture import json_bytes
from . import vllm_prefill_reuse_shadow as shadow
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .check_kimi_agentx_stock_prefill import prefix_forward_rows
from .check_prefill_reuse_shadow import join
from .qualify_kimi_agentx_prefix_replay import CASES, CONTEXT, SCOPE, exercise, scheduler_paths
from .stage_kimi_prefill_reuse import MODEL_RUNNER, SCHEDULER, stage
from .vllm_ranked_forward_events import ForwardCompletionBounds


OFFER = "local-bounded"
LAYOUT = {(SCOPE, 0): (1, 0)}
TARGETS = {"eager": "self.model", "piecewise": "self.cudagraph_manager.run_pw_graph",
           "full": "self.cudagraph_manager.run_fullgraph"}


def call_sites(path, observed):
    tree = ast.parse(path.read_bytes())
    execute, = (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "execute_model")
    compiled = {}
    for mode, target in TARGETS.items():
        call, = (node for node in ast.walk(execute) if isinstance(node, ast.Assign)
                 and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == target)
        if observed:
            call, = (node for node in ast.walk(execute) if isinstance(node, ast.With) and node.body == [call]
                     and "prefix_forward_region" in ast.unparse(node.items[0].context_expr))
        compiled[mode] = compile(ast.Module(body=[call], type_ignores=[]), str(path), "exec")
    return compiled


def run_call(code, rank, mode, *, capture=True, dummy=False, has_drafts=False, wrong_stream=False,
             offer=OFFER, installer=None, installed_block=7):
    emitted, calls = [], []
    clock = count(1500 if installer is not None else 100).__next__
    stream = object()
    complete = False

    def event():
        return Record(record=lambda _: None, query=lambda: complete)

    def run(*args, **kwargs):
        calls.append(mode)
        return ("stock-output", rank)

    cuda = Record(Event=event, current_stream=lambda _: stream if not wrong_stream else object())
    runner = Record(device=rank, model=run, cudagraph_manager=Record(run_pw_graph=run, run_fullgraph=run),
                    dyno_lean_prefix_cuda=cuda, dyno_lean_prefix_capture=ForwardCompletionBounds(cuda, stream, 1, clock=clock),
                    dyno_lean_prefix_coordinates={"dpRank": 0, "tpRank": rank, "dcpRank": rank,
                                                  "clock": "a" * 64, "pid": 1 + rank},
                    kv_cache_config=Record(prefix_cacheable_group_ids=[0]), pcp_manager=None,
                    block_tables=Record(append_block_ids=lambda *args, **kwargs: None))
    batch = Record(req_ids=[offer, "other"], num_computed_tokens_np=[40, 64],
                   num_scheduled_tokens=[6, 4], is_prefilling_np=[True, False], is_padding=False, num_tokens=10)
    schedule = Record(scheduled_new_reqs=[Record(req_id=offer)], num_scheduled_tokens={offer: 6},
                      scheduled_spec_decode_tokens={offer: [7]} if has_drafts else {})
    env = {"prefill_shadow": shadow, "self": runner, "input_batch": batch, "scheduler_output": schedule,
           "dummy_run": dummy, "batch_desc": object(), "model_inputs": {}}
    with (patch.object(shadow, "SCOPE", SCOPE), patch.object(shadow, "CAPTURE_PREFIX_FORWARD", capture),
          patch.object(shadow, "monotonic_ns", clock),
          patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, body: emitted.append(marker + body))):
        if installer is not None:
            exec(installer, {**env, "req_index": 0, "req_id": offer, "new_req_data": Record(block_ids=([installed_block],))})
        exec(code, env)
        shadow.poll_prefix_forward(runner)
        if any(line.startswith(shadow.PREFIX_FORWARD_MARKER) for line in emitted):
            raise ValueError("worker emitted a bracket before the scripted CUDA event completed")
        complete = True
        shadow.poll_prefix_forward(runner)
    return env["model_output"], calls, emitted


def verify_record(lean, native, logs, status):
    rows, _ = join({OFFER: {"request_id": OFFER, "input_tokens": CONTEXT,
                            "worker": {"prefill_worker_id": 1, "prefill_dp_rank": 0}}},
                   b"", ["\n".join(native).encode()], LAYOUT,
                   prefix_forwards=prefix_forward_rows(["\n".join(logs).encode()], LAYOUT))
    artifact = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "offers": rows}
    return artifact, check(lean, artifact, status, command="check-prefill-reuse-shadow")


def qualify(source, lean):
    verified = {}
    with TemporaryDirectory(prefix="kimi-agentx-prefix-forward-") as temp:
        overlay = Path(temp) / "observer"
        manifest = stage(source, overlay, agentx_stock=True, prefix_forward=True, store_load_timing=True)
        stock, observed = call_sites(source / MODEL_RUNNER, False), call_sites(overlay / MODEL_RUNNER, True)
        scheduler = scheduler_paths(overlay / SCHEDULER)
        _, native = exercise(scheduler, OFFER, CASES[OFFER], True)
        for mode in TARGETS:
            logs = []
            for rank in range(8):
                baseline = run_call(stock[mode], rank, mode)
                enabled = run_call(observed[mode], rank, mode)
                disabled = run_call(observed[mode], rank, mode, capture=False)
                if enabled[:2] != baseline[:2] or disabled != baseline or len(enabled[2]) != 1:
                    raise ValueError(f"native {mode} model call changed or lacks the scripted completion")
                logs.extend(enabled[2])
            for condition in ("dummy", "has_drafts", "wrong_stream"):
                if run_call(observed[mode], 0, mode, **{condition: True})[2]:
                    raise ValueError(f"{condition} qualified as native model work")
            artifact, complete = verify_record(lean, native, logs, "inconclusive")
            summary = complete["details"]["prefixForward"]
            if summary != {"checkedAttempts": 1, "allEightRanksCompleted": 1, "missingRankEvidence": 0,
                           "allRankFirstBatchPrefixOverlapTokens": 6}:
                raise ValueError("Lean did not join all eight scripted worker completions")
            _, partial = verify_record(lean, native, logs[:-1], "inconclusive")
            if partial["details"]["prefixForward"]["missingRankEvidence"] != 1:
                raise ValueError("a missing rank received complete batch evidence")
            for key, mutation in (("firstScheduledPosition", 41), ("batchDigest", "b" * 64), ("tpRank", 1),
                                  ("streamEndSeenNs", 0)):
                altered = deepcopy(artifact)
                altered["offers"][0]["native"]["prefixForward"][0][key] = mutation
                rejected = check(lean, altered, "rejected", command="check-prefill-reuse-shadow")
                if rejected["reason"] != "invalid_prefill_reuse_shadow_evidence":
                    raise ValueError(f"wrong rejection for altered forward field {key}")
            verified[mode] = summary
    return {"schemaVersion": 1, "kind": "kimi-agentx-prefix-forward-fixture", "engineRevision": manifest["engineRevision"],
            "scope": "Pinned model-runner call sites and scheduler decision with scripted CUDA events",
            "nativeOutputsPreserved": True, "incompleteRankStayedIncomplete": True,
            "wrongPositionBatchRankAndClockRejected": True, "verifiedModes": verified}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))
