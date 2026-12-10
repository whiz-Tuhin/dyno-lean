"""Qualify rank-local GET timing on the pinned Mooncake receive code."""

import argparse
import ast
from copy import deepcopy
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from dynosim.capture import json_bytes
from . import vllm_prefill_reuse_shadow as shadow
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .check_prefill_reuse_shadow import ROUTER_MARKER, join
from .kimi_store_load_join import capture_join, worker_registry
from .stage_kimi_mooncake_provenance import STORE_PATH
from .stage_kimi_prefill_reuse import stage


CLOCK_A = "a" * 64
CLOCK_B = "b" * 64
SCOPE = "fixture-kimi-prefill"
KIND = "kimi-store-load-timing-fixture"
LEAN_COMMAND = "check-prefill-reuse-shadow"


def worker_methods(path):
    tree = ast.parse(path.read_bytes())
    methods = {child.name: child for node in tree.body if isinstance(node, ast.ClassDef)
               for child in node.body if isinstance(child, ast.FunctionDef) and
               (node.name, child.name) in {("KVCacheStoreRecvingThread", "_handle_request"),
                                           ("MooncakeStoreWorker", "start_load_kv")}}
    env = {"prefill_shadow": shadow, "_K31_LT": Record(stamp=lambda *_: None), "_K31_STORE_LOAD_FENCE": False,
           "_K31_FAULT_GET": 0, "_k31_coord_tail_floor": lambda *_: -1,
           "_rotate_list": lambda seq, rotation: seq[rotation:] + seq[:rotation],
           "_sum_batch_bytes": lambda sizes: sum(map(sum, sizes)),
           "envs": Record(VLLM_MOONCAKE_STORE_TIER_LOG=False), "logger": logging.getLogger(__name__),
           "time": Record(perf_counter=lambda: 0.0)}
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=future + list(methods.values()), type_ignores=[]), str(path), "exec"), env)
    return env["start_load_kv"], env["_handle_request"]


def exercise(methods, offer, rank, clock, result, observe):
    submit, handle = methods
    native, records, queued = [], [], []
    now = 100 + rank * 10
    meta = Record(req_id=f"attempt-{offer}", num_prompt_tokens=32, block_hashes=[b"a"],
                  block_ids=([7],), load_spec=Record(can_load=True, kvpool_cached_tokens=16, vllm_cached_tokens=0,
                                                    lookup_num_tokens=32, tail_key_boundaries=()))
    worker = Record(dp_rank=0, pp_rank=rank, pcp_rank=0, tp_rank=0, _capacity_only=False,
                    load_async=True, recv_request_queue=Record(put=queued.append))

    def read(*_):
        native.append("get")
        if result == "exception":
            raise OSError("scripted transport failure")
        return [-1 if result == "failed" else 0]

    layout = Record(block_size=16, local_shard_ids=["shard"], key_for=lambda *_: "key",
                    prepare_values=lambda *_: ([[8]], [[16]], [7]) if result != "empty" else ([], [], []))
    database = Record(store_layout=layout,
                      process_tokens=lambda *_args, **_kwargs: [] if result == "empty" else [(0, 16, b"a")])
    receiver = Record(block_size=16, tp_rank=0, group_participates=[True], token_databases=[database],
                      coord=Record(load_mask=lambda *_args, **_kwargs: [[True]]),
                      usable_disk_offload_buffer_budget_bytes=None,
                      store=Record(batch_get_into_multi_buffers=read),
                      _record_operation=lambda *_, **kwargs: native.append(kwargs["status"]),
                      _report_load_error=lambda *_: native.append("error_report"),
                      set_finished_request=lambda _: native.append("finished"),
                      request_queue=Record(task_done=lambda: native.append("task_done")))
    with (patch.object(shadow, "SCOPE", SCOPE), patch.object(shadow, "CAPTURE_STORE_LOADS", observe),
          patch.object(shadow, "clock_domain", return_value=clock),
          patch.object(shadow, "monotonic_ns", side_effect=lambda: now),
          patch.object(shadow.os, "getpid", return_value=1 + rank),
          patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, body: records.append(marker + body))):
        submit(worker, Record(requests=[meta]))
        now = 200 + rank * 10
        # The script advances one tick for the return marker after the handler starts.
        def tick():
            nonlocal now
            now += 1
            return now
        with patch.object(shadow, "monotonic_ns", side_effect=tick):
            handle(receiver, queued.pop())
    return native, records


def qualify(source, checker):
    cases = {"complete": (("ok", CLOCK_A), ("empty", CLOCK_A)),
             "cross_clock": (("ok", CLOCK_A), ("ok", CLOCK_B)),
             "failed": (("ok", CLOCK_A), ("failed", CLOCK_A)),
             "exception": (("ok", CLOCK_A), ("exception", CLOCK_A)),
             "missing_rank": (("ok", CLOCK_A),),
             "duplicate_submit": (("ok", CLOCK_A), ("ok", CLOCK_A))}
    logs, native_visits = [], {}
    with TemporaryDirectory(prefix="kimi-store-loads-") as temp:
        overlay = Path(temp) / "overlay"
        manifest = stage(source, overlay, store_load_timing=True)
        stock, instrumented = (worker_methods(root / STORE_PATH / "worker.py") for root in (source, overlay))
        for name, workers in cases.items():
            native_visits[name] = []
            for rank, (result, clock) in enumerate(workers):
                verdict, _ = exercise(stock, name, rank, clock, result, False)
                disabled, off = exercise(instrumented, name, rank, clock, result, False)
                enabled, rows = exercise(instrumented, name, rank, clock, result, True)
                if verdict != disabled or verdict != enabled or off or len(rows) != (2 if result in {"ok", "empty"} else 1):
                    raise ValueError(f"store load telemetry changed {name} or misidentified a return")
                native_visits[name].append(verdict)
                logs.extend(rows)
                if name == "duplicate_submit" and rank == 1:
                    logs.append(rows[0])
    frontend, routes, scheduler = {}, [], []
    for offer in cases:
        frontend[offer] = {"request_id": offer, "input_tokens": 32,
                           "worker": {"prefill_worker_id": 1, "prefill_dp_rank": 0}}
        routes.append(ROUTER_MARKER + json.dumps({"schemaVersion": 1, "requestId": offer, "workerId": 1,
            "dpRank": 0, "promptTokens": 32, "evidence": {"stage": "route", "routerSelectedTokens": 0,
                                                        "routerBestTokens": 0}}))
        scheduler.append(shadow.MARKER + json.dumps({"schemaVersion": 1, "scope": SCOPE, "engineDpRank": 0,
            "requestId": offer, "attemptId": f"attempt-{offer}", "promptTokens": 32, "localCachedTokens": 0,
            "externalCachedTokens": 16, "timing": {"schedulerClock": CLOCK_A, "createdNs": 0, "enqueuedNs": 20,
                "consideredNs": 40, "scheduledNs": 350,
                "spans": [{"kind": "remotePending", "startNs": 80, "endNs": 300}]}}))
    registry = worker_registry({"schemaVersion": 1, "kind": "kimi-store-load-topology",
        "groups": [{"scope": SCOPE, "engineDpRank": 0,
                    "workers": [{"ppRank": rank, "pcpRank": 0, "tpRank": 0} for rank in (0, 1)]}]})
    rows, matched = join(frontend, "\n".join(routes).encode(), ["\n".join(scheduler).encode()],
                        {(SCOPE, 0): (1, 0)}, capture_join(registry, ["\n".join(logs).encode()]))
    data = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "requireStageTiming": True, "offers": rows}
    checked = check(checker, data, "accepted", command=LEAN_COMMAND)
    content = checked["details"]["timingByReuse"]["cacheHit"]["storeTransferTiming"]
    expected = {"offers": 6, "completeOffers": 2, "workerLoads": 8, "sameClockDeliveryOffers": 1,
                "workerSubmitToReadStartP90Ns": 101, "workerReadStartToReturnP90Ns": 1,
                "lastRankReturnToSchedulerP90Ns": 88}
    if matched != len(cases) or content != expected:
        raise ValueError(f"Lean credited the wrong contributors or times: {content}")
    invalid = deepcopy(data)
    invalid["offers"][0]["native"]["storeTransfers"]["loads"][0]["returnedNs"] = 301
    rejected = check(checker, invalid, "rejected", command=LEAN_COMMAND)
    return {"schemaVersion": 1, "kind": KIND, "manifest": manifest, "matchedNativeOutcomes": True,
            "scope": "Pinned worker methods with scripted transport, rank registry, scheduler stamps and clocks",
            "nativeWorkerOutcomes": native_visits, "replay": data, "leanVerdict": checked,
            "returnAfterAggregateRejected": rejected["reason"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))


if __name__ == "__main__":
    main()
