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


def worker_methods(path, *, agentx_stock=False):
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
    helpers = []
    if agentx_stock:
        helpers = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.Assign))
                   and (getattr(node, "name", None) in ("_align_up", "_estimate_disk_offload_staging_bytes",
                                                        "_split_disk_offload_load_batches")
                        or isinstance(node, ast.Assign) and any(
                            isinstance(target, ast.Name) and target.id in ("_DIRECT_IO_ALIGNMENT", "_DIRECT_IO_PADDING_BYTES")
                            for target in node.targets))]
    exec(compile(ast.Module(body=future + helpers + list(methods.values()), type_ignores=[]), str(path), "exec"), env)
    return env["start_load_kv"], env["_handle_request"]


def exercise(methods, offer, rank, clock, result, observe, *, agentx_stock=False, tensor_rank=False, scope=SCOPE):
    submit, handle = methods
    native, records, queued = [], [], []
    now = 100 + rank * 10
    get_calls = 0
    split = result in ("split", "split-failed")
    meta = Record(req_id=f"attempt-{offer}", num_prompt_tokens=32, block_hashes=[b"a"],
                  block_ids=([7],), load_spec=Record(can_load=True, kvpool_cached_tokens=16, vllm_cached_tokens=0,
                                                    lookup_num_tokens=32, tail_key_boundaries=()))
    worker = Record(dp_rank=0, pp_rank=0 if tensor_rank else rank, pcp_rank=0,
                    tp_rank=rank if tensor_rank else 0, _capacity_only=False,
                    load_async=True, recv_request_queue=Record(put=queued.append))

    def read(keys, *_):
        nonlocal now, get_calls
        get_calls += 1
        native.append("get")
        if agentx_stock:
            now += 7
        if result == "exception":
            raise OSError("scripted transport failure")
        failed = result == "failed" or (result == "split-failed" and get_calls == 2)
        return [] if result == "malformed" else [-1 if failed else 0] * len(keys)

    shards = ["shard-0", "shard-1"] if split else ["shard-0"]
    layout = Record(block_size=16, local_shard_ids=shards, key_for=lambda shard, _: f"key-{shard}",
                    prepare_values=lambda chunks, *_: ([[8]] * len(chunks), [[16]] * len(chunks), [7] * len(chunks)))
    database = Record(store_layout=layout,
                      process_tokens=lambda *_args, **_kwargs: [] if result == "empty" else [(0, 16, b"a")])

    def load_mask(*_, **_kwargs):
        nonlocal now
        if agentx_stock:
            now += 13
        return [[True]]

    def record_operation(*_, **kwargs):
        nonlocal now
        if agentx_stock:
            now += 113
        native.append(kwargs["status"])

    staging_budget = (handle.__globals__["_estimate_disk_offload_staging_bytes"]([16])
                      if split else None)
    receiver = Record(block_size=16, tp_rank=rank if tensor_rank else 0, group_participates=[True], token_databases=[database],
                      coord=Record(load_mask=load_mask), disk_offload_buffer_budget_bytes=staging_budget,
                      usable_disk_offload_buffer_budget_bytes=staging_budget,
                      store=Record(batch_get_into_multi_buffers=read),
                      _record_operation=record_operation,
                      _report_load_error=lambda *_: native.append("error_report"),
                      set_finished_request=lambda _: native.append("finished"),
                      request_queue=Record(task_done=lambda: native.append("task_done")))
    with (patch.object(shadow, "SCOPE", scope), patch.object(shadow, "CAPTURE_STORE_LOADS", observe),
          patch.object(shadow, "clock_domain", return_value=clock),
          patch.object(shadow, "monotonic_ns", side_effect=lambda: now),
          patch.object(shadow.os, "getpid", return_value=1 + rank),
          patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, body: records.append(marker + body))):
        submit(worker, Record(requests=[meta]))
        now = 200 + rank * 10
        def tick():
            nonlocal now
            if not agentx_stock:
                now += 1
            return now
        with patch.object(shadow, "monotonic_ns", side_effect=tick):
            handle(receiver, queued.pop())
    return native, records


def qualify_agentx(source, checker):
    cases = {
        "all-ranks": ("ok", "empty"),
        "negative-return": ("ok", "failed"),
        "transport-exception": ("ok", "exception"),
        "malformed-response": ("ok", "malformed"),
        "split-batch": ("ok", "split"),
    }
    logs = []
    outcomes = {}
    with TemporaryDirectory(prefix="kimi-agentx-store-") as folder:
        overlay = Path(folder) / "overlay"
        manifest = stage(source, overlay, agentx_stock=True, store_load_timing=True)
        stock, observed = (worker_methods(root / STORE_PATH / "worker.py", agentx_stock=True)
                           for root in (source, overlay))
        for name, results in cases.items():
            outcomes[name] = []
            for rank, result in enumerate(results):
                baseline, _ = exercise(stock, name, rank, CLOCK_A, result, False, agentx_stock=True)
                disabled, off = exercise(observed, name, rank, CLOCK_A, result, False, agentx_stock=True)
                enabled, events = exercise(observed, name, rank, CLOCK_A, result, True, agentx_stock=True)
                returned = result in ("ok", "empty")
                if baseline != enabled or baseline != disabled or off or len(events) != 1 + returned:
                    raise ValueError(f"worker outcomes or accepted reads diverged for {result}")
                if returned:
                    event = json.loads(events[-1].removeprefix(shadow.STORE_LOAD_MARKER))
                    start = 213 + rank * 10
                    if (event["startedNs"], event["returnedNs"], event["keys"]) != (
                            start, start + (7 if result == "ok" else 0), int(result == "ok")):
                        raise ValueError(f"the GET observation included work outside the native RPC for {result}")
                if result == "split" and baseline.count("get") != 2:
                    raise ValueError("the control did not run two native sub-batches")
                logs.extend(events)
                outcomes[name].append(baseline)

    topology = worker_registry({"schemaVersion": 1, "kind": "kimi-store-load-topology", "groups": [{
        "scope": SCOPE, "engineDpRank": 0, "workers": [{"ppRank": rank, "pcpRank": 0, "tpRank": 0} for rank in (0, 1)],
    }]})
    capture = capture_join(topology, ["\n".join(logs).encode()])
    rows = []
    for index, name in enumerate(cases):
        timing = {"schedulerClock": CLOCK_A, "createdNs": 0, "enqueuedNs": 20, "consideredNs": 40,
                  "scheduledNs": 350, "completedNs": 400,
                  "spans": [{"kind": "remotePending", "startNs": 80, "endNs": 300}]}
        transfers = capture({"scope": SCOPE, "engineDpRank": 0, "attemptId": f"attempt-{name}", "timing": timing})
        rows.append({"offerId": name, "promptTokens": 32, "prefillArrivalUs": index * 10_000_000,
                     "native": {"localTokens": 0, "externalTokens": 16, "timing": timing, "storeTransfers": transfers}})
    verdict = check(checker, {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "offers": rows},
                    "accepted", command=LEAN_COMMAND)
    summary = verdict["details"]["timingByReuse"]["cacheHit"]["storeTransferTiming"]
    if (summary["completeOffers"], summary["workerLoads"], summary["workerReadStartToReturnP90Ns"]) != (1, 6, 7):
        raise ValueError(f"unexpected rank coverage or direct GET duration {summary}")
    for window in verdict["details"]["stockPrefillScreen"].values():
        if window["qualifiedReadOffers"] or window["wholePendingInterval"] != window["readService"]:
            raise ValueError("GET timestamps alone narrowed the serving savings bound")
    return {"schemaVersion": 1, "kind": "kimi-agentx-store-get-fixture", "manifest": manifest,
            "scope": "Pinned Mooncake worker methods with scripted GETs and stock prefill endpoints",
            "matchedNativeOutcomes": True, "nativeWorkerOutcomes": outcomes, "leanVerdict": verdict,
            "rpcBoundariesChecked": True, "splitBatchWithheld": True}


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
    parser.add_argument("--agentx-stock", action="store_true")
    args = parser.parse_args()
    run = qualify_agentx if args.agentx_stock else qualify
    args.output.write_bytes(json_bytes(run(args.source, args.lean)))


if __name__ == "__main__":
    main()
