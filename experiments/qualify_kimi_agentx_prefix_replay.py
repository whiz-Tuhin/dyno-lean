"""Check prefix replay observations against two native paths in pinned AgentX vLLM."""

import argparse
import ast
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from dynosim.capture import json_bytes, rows_bytes
from . import vllm_prefill_reuse_shadow as shadow
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .check_prefill_reuse_shadow import ROUTER_MARKER, join
from .stage_kimi_prefill_reuse import SCHEDULER, stage


SCOPE = "prefix-replay-fixture"
CONTEXT = 64
# Each case declares the expected scheduler position and first-batch overlap.
CASES = {
    "local-bounded": (False, False, False, 8, 48, 6, 40, 6),
    "cold": (False, False, False, 8, 0, 8, 0, 0),
    "remote-bounded": (True, False, False, 8, 48, 16, 40, 8),
    "remote-restored": (True, False, True, 8, 48, 16, 48, 0),
    "remote-full-hit": (True, False, True, 8, CONTEXT, 1, 63, 1),
    "remote-failed": (True, True, True, 8, 16, 12, 8, 8),
}


def scheduler_paths(path):
    tree = ast.parse(path.read_bytes())
    scheduler = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Scheduler")
    methods = {node.name: node for node in scheduler.body if isinstance(node, ast.FunctionDef)}
    methods_for_fixture = [methods[name] for name in ("_mark_prefix_replay", "_update_waiting_for_remote_kv")]
    sync, = [node for node in ast.walk(methods["schedule"]) if isinstance(node, ast.If)
             and ast.unparse(node.test) == "did_prefix_cache_lookup"
             and any("self._mark_prefix_replay(" in ast.unparse(child) for child in node.body)]
    module = ast.parse("from __future__ import annotations")
    module.body.extend(methods_for_fixture)
    namespace = {"dyno_lean_prefill_reuse_shadow": shadow}
    exec(compile(module, str(path), "exec"), namespace)
    sync_path = compile(ast.Module(body=sync.body, type_ignores=[]), str(path), "exec")
    return namespace, sync_path


def exercise(paths, name, case, capture, *, with_result=False, scheduled_drafts=()):
    methods, sync = paths
    remote, failed, restored, window, hit, scheduled, _, _ = case
    request = Record(request_id=name, num_tokens=CONTEXT, num_prompt_tokens=CONTEXT, num_preemptions=0,
                     num_computed_tokens=hit, replay_start=-1,
                     prefill_stats=Record(num_prompt_tokens=CONTEXT, num_local_cached_tokens=0 if remote else hit,
                                          num_external_cached_tokens=hit if remote else 0))
    touched = []
    worker = Record(connector=object(), prefix_replay_tokens=window, needs_kv_cache_zeroing=False,
                    _load_restores_replay_window=lambda _: restored, failed_recving_kv_req_ids={name} if failed else set(),
                    finished_recving_kv_req_ids={name}, parallel_config=Record(data_parallel_index=0),
                    requests={name: request},
                    kv_cache_manager=Record(cache_blocks=lambda _, tokens: touched.append(("cache", tokens)),
                                            free=lambda _: touched.append(("free", 0))))
    worker._mark_prefix_replay = lambda *args, **kwargs: methods["_mark_prefix_replay"](worker, *args, **kwargs)
    now = 10
    with (patch.object(shadow, "SCOPE", SCOPE), patch.object(shadow, "CAPTURE_PREFILL_WINDOW", capture),
          patch.object(shadow, "CAPTURE_PREFIX_FORWARD", bool(scheduled_drafts)),
          patch.object(shadow, "CAPTURE_TIMING", with_result), patch.object(shadow, "monotonic_ns", lambda: now),
          patch.object(shadow, "clock_domain", return_value="a" * 64),
          patch.object(shadow.LOGGER, "info") as info):
        shadow.remember(request, Record(external_req_id=name, resumable=False))
        shadow.enqueued(request)
        shadow.considered(request)
        if remote:
            methods["_update_waiting_for_remote_kv"](worker, request)
        else:
            namespace = {"dyno_lean_prefill_reuse_shadow": shadow, "self": worker, "request": request,
                         "num_computed_tokens": hit, "window_loaded": restored}
            exec(sync, namespace)
            request.num_computed_tokens = namespace["num_computed_tokens"]
        output = Record(scheduled_new_reqs=[Record(req_id=name, num_computed_tokens=request.num_computed_tokens)],
                        num_scheduled_tokens={name: scheduled + len(scheduled_drafts)},
                        scheduled_spec_decode_tokens={name: scheduled_drafts} if scheduled_drafts else {})
        now = 20
        shadow.scheduled(request)
        shadow.record(worker, output)
        if with_result:
            now = 1_000
            shadow.prefill_result(request, [1], False, False, scheduler=worker)
    state = request.num_computed_tokens, request.replay_start, touched, worker.failed_recving_kv_req_ids
    lines = ["".join(call.args[1:]) for call in info.call_args_list]
    return state, lines


def qualify(source, lean):
    frontend, routes, captured, expected = {}, [], [], {}
    with TemporaryDirectory(prefix="kimi-agentx-prefix-replay-") as temp:
        overlay = Path(temp) / "observer"
        manifest = stage(source, overlay, agentx_stock=True, store_load_timing=True)
        stock, observed = (scheduler_paths(root / SCHEDULER) for root in (source, overlay))
        for name, case in CASES.items():
            original, _ = exercise(stock, name, case, True)
            instrumented, native = exercise(observed, name, case, True)
            disabled, quiet = exercise(observed, name, case, False)
            if instrumented != original or disabled != original or instrumented[0] != case[-2]:
                raise ValueError(f"native scheduler state changed under observation for {name}")
            if len(native) != 1 or any("prefixReplay" in line for line in quiet):
                raise ValueError(f"unexpected native emission for {name}")
            frontend[name] = {"request_id": name, "input_tokens": CONTEXT,
                              "worker": {"prefill_worker_id": 1, "prefill_dp_rank": 0}}
            routes.append({"schemaVersion": 1, "requestId": name, "workerId": 1, "dpRank": 0, "promptTokens": CONTEXT,
                           "evidence": {"stage": "route", "routerSelectedTokens": 0, "routerBestTokens": 0}})
            captured.extend(native)
            expected[name] = case[-1]
    route_log = b"".join(ROUTER_MARKER.encode() + rows_bytes([event]) for event in routes)
    rows, _ = join(frontend, route_log, ["\n".join(captured).encode()], {(SCOPE, 0): (1, 0)})
    artifact = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "offers": rows}
    verdict = check(lean, artifact, "accepted", command="check-prefill-reuse-shadow")
    decisions = {row["offerId"]: row["native"]["prefixReplay"] for row in rows}
    summary = verdict["details"]["prefixReplay"]
    if summary != {"schedulerDecisions": len(CASES), "restoredWindow": 2, "boundedReplay": 3, "samplingToken": 1,
                   "failedRemoteLoad": 1, "firstBatchPrefixOverlapTokens": sum(expected.values())}:
        raise ValueError("Lean prefix classification disagrees with the native cases")
    for key, mutation in (("firstScheduledPosition", 48), ("replayTokens", 0)):
        changed = deepcopy(artifact)
        target, = (row for row in changed["offers"] if row["offerId"] == "local-bounded")
        target["native"]["prefixReplay"][key] = mutation
        bad = check(lean, changed, "rejected", command="check-prefill-reuse-shadow")
        if bad["reason"] != "invalid_prefill_reuse_shadow_evidence":
            raise ValueError(f"wrong failure for invalid {key}")
    return {"schemaVersion": 1, "kind": "kimi-agentx-prefix-replay-fixture", "engineRevision": manifest["engineRevision"],
            "scope": "Pinned native scheduler decisions executed with scripted request state and store results",
            "stockBehaviorPreserved": True, "invalidTokenPositionRejected": True, "invalidReplayCountRejected": True,
            "decisions": decisions, "leanVerdict": verdict}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))
