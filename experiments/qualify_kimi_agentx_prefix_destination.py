"""Qualify the cache allocation, Mooncake GET, and runner-table join for AgentX."""

import argparse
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
from .kimi_store_load_join import capture_join
from .qualify_kimi_agentx_prefix_forward import CONTEXT, LAYOUT, SCOPE, call_sites, run_call
from .qualify_kimi_agentx_prefix_replay import scheduler_paths
from .qualify_kimi_store_destination import excerpt, pool_methods
from .qualify_kimi_store_load_timing import exercise, worker_methods
from .stage_kimi_prefill_reuse import BLOCK_POOL, MODEL_RUNNER, SCHEDULER, STORE_WORKER, stage


CLOCK = "a" * 64
CASES = ("split-retained", "same-id-reallocated", "released-after-schedule", "runner-remapped",
         "missing-worker", "second-get-failed")


def scheduler_event(paths, reservations, allocate, case):
    methods, _ = paths
    available = []
    pool = Record(enable_caching=False, metrics_collector=None,
                  free_block_queue=Record(append_n=available.extend, remove=available.remove,
                                           prepend_n=lambda blocks: available.extend(blocks)))
    pool._weak_self = lambda: pool
    block = Record(block_id=7, is_null=False, ref_cnt=1, block_hash=None, pool=pool._weak_self)
    blocks = ([block],)
    attempt = f"attempt-{case}"
    request = Record(request_id=attempt, num_tokens=CONTEXT, num_prompt_tokens=CONTEXT, num_preemptions=0,
                     num_computed_tokens=48, replay_start=0,
                     prefill_stats=Record(num_prompt_tokens=CONTEXT, num_local_cached_tokens=0,
                                          num_external_cached_tokens=48))
    scheduler = Record(requests={attempt: request}, prefix_replay_tokens=8,
                       kv_cache_config=Record(prefix_cacheable_group_ids=[0]), parallel_config=Record(data_parallel_index=0),
                       finished_recving_kv_req_ids={attempt}, failed_recving_kv_req_ids=set(), connector=object(),
                       _load_restores_replay_window=lambda _: False, needs_kv_cache_zeroing=False,
                       kv_cache_manager=Record(get_blocks=lambda _: Record(blocks=blocks), cache_blocks=lambda *_: None))
    scheduler._mark_prefix_replay = lambda *args, **kwargs: methods["_mark_prefix_replay"](scheduler, *args, **kwargs)
    environment = {"dyno_lean_prefill_reuse_shadow": shadow, "self": scheduler, "request": request}
    events = []
    now = 20
    with (patch.object(shadow, "CAPTURE_TIMING", True), patch.object(shadow, "CAPTURE_PREFILL_WINDOW", True),
          patch.object(shadow, "SCOPE", SCOPE), patch.object(shadow, "clock_domain", return_value=CLOCK),
          patch.object(shadow, "uuid4", return_value=Record(hex="fixture-pool")),
          patch.object(shadow, "monotonic_ns", side_effect=lambda: now),
          patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, body: events.append(marker + body))):
        shadow.remember(request, Record(external_req_id=case, resumable=False))
        shadow.enqueued(request)
        now = 30
        shadow.considered(request)
        now = 50
        shadow.remote_started(request)
        exec(reservations[0], environment)
        if case == "same-id-reallocated":
            allocate["free_blocks"](pool, [block])
            allocate["touch"](pool, [block])
        now = 900
        shadow.remote_reported(request)
        methods["_update_waiting_for_remote_kv"](scheduler, request)
        now = 1000
        exec(reservations[1], environment)
        shadow.scheduled(request)
        output = Record(scheduled_new_reqs=[Record(req_id=attempt, num_computed_tokens=request.num_computed_tokens)],
                        num_scheduled_tokens={attempt: 6}, scheduled_spec_decode_tokens={})
        shadow.record(scheduler, output)
        if case == "released-after-schedule":
            allocate["free_blocks"](pool, [block])
        now = 3000
        shadow.prefill_result(request, [1], False, False, scheduler=scheduler)
    return events


def qualify(source, lean):
    results = {}
    with TemporaryDirectory(prefix="kimi-agentx-prefix-lease-") as temp:
        overlay = Path(temp) / "observer"
        manifest = stage(source, overlay, agentx_stock=True, prefix_forward=True)
        scheduler = overlay / SCHEDULER
        paths = scheduler_paths(scheduler)
        allocator = pool_methods(overlay / BLOCK_POOL)
        reservations = tuple(excerpt(scheduler, "Scheduler", "schedule",
                                     f"dyno_lean_prefill_reuse_shadow.allocation_{stage}(self, request)", 1)
                             for stage in ("reserved", "scheduled"))
        calls = call_sites(overlay / MODEL_RUNNER, True)
        install = excerpt(overlay / MODEL_RUNNER, "GPUModelRunner", "add_requests",
                          "self.block_tables.append_block_ids(req_index, new_req_data.block_ids, overwrite=True)", 2)
        store = worker_methods(overlay / STORE_WORKER, agentx_stock=True)
        original = worker_methods(source / STORE_WORKER, agentx_stock=True)
        for case in CASES:
            logs = []
            with (patch.object(shadow, "CAPTURE_DESTINATION", True), patch.object(shadow, "CAPTURE_PREFIX_FORWARD", True)):
                recorded = scheduler_event(paths, reservations, allocator, case)
                for rank in range(7 if case == "missing-worker" else 8):
                    scenario = "split-failed" if case == "second-get-failed" and rank == 7 else "split"
                    with (patch.object(shadow, "_pending_forwards", type(shadow._pending_forwards)()),
                          patch.object(shadow, "_pending_store_reports", type(shadow._pending_store_reports)())):
                        expected, _ = exercise(original, case, rank, CLOCK, scenario, False, agentx_stock=True,
                                               tensor_rank=True, scope=SCOPE)
                        action, reads = exercise(store, case, rank, CLOCK, scenario, True, agentx_stock=True,
                                                 tensor_rank=True, scope=SCOPE)
                        if action != expected or action.count("get") != 2:
                            raise ValueError(f"the observer changed or bypassed a native GET for {case}")
                        installed = 42 if case == "runner-remapped" and rank == 7 else 7
                        _, _, forwards = run_call(calls["eager"], rank, "eager", offer=f"attempt-{case}",
                                                   installer=install, installed_block=installed)
                        logs.extend(reads + forwards)
            raw = ["\n".join(logs).encode()]
            store_join = capture_join({(SCOPE, 0): {(0, 0, tp): None for tp in range(8)}}, raw)
            frontend = {case: {"request_id": case, "input_tokens": CONTEXT,
                              "worker": {"prefill_worker_id": 1, "prefill_dp_rank": 0}}}
            rows, _ = join(frontend, b"", ["\n".join(recorded).encode()], LAYOUT, store_join, {case: 0},
                           prefix_forwards=prefix_forward_rows(raw, LAYOUT))
            rows.append({"offerId": "unobserved-holdout", "prefillArrivalUs": 20_000_000})
            artifact = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "offers": rows}
            verdict = check(lean, artifact, "inconclusive", command="check-prefill-reuse-shadow")
            summary = verdict["details"]["prefixDestination"]
            expected = int(case == "split-retained")
            if summary["sameLeaseAndAllRankSlots"] != expected or summary["matchedSplitLoads"] != expected:
                raise ValueError(f"unexpected allocation and slot evidence for {case}: {summary}")
            results[case] = summary
    return {"schemaVersion": 1, "kind": "kimi-agentx-prefix-destination-fixture", "engineRevision": manifest["engineRevision"],
            "scope": "Pinned scheduler, allocator, Mooncake worker and runner paths with scripted state and CUDA completion",
            "nativeStoreOutcomesPreserved": True, "cases": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))
