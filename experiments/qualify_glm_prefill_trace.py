"""Exercise the staged pool hooks with deterministic CPU stand-ins for CUDA and NIXL."""

import argparse
import ast
from copy import deepcopy
import importlib.util
from itertools import count
import json
import os
from pathlib import Path
from queue import PriorityQueue
import sys
from threading import Lock
from types import ModuleType, SimpleNamespace as NS

from dynosim.capture import json_bytes, sha256
from .check_glm_prefill_trace import MARKER, ROOT, join, verify
from .stage_glm_prefill_trace import ADAPTER, EXECUTOR, PROBE


def clock():
    ticks = count(1_000_000_000, 1_000_000)
    return NS(monotonic_ns=lambda: next(ticks), monotonic=lambda: next(ticks) / 1e9)


def probe_module(path, name, pid, source_clock, events):
    # The adapter imports NVIDIA's logger in production. Capture exactly its emitted message here.
    logger_module = ModuleType("tensorrt_llm.logger")
    logger_module.logger = NS(info=lambda text: events.append(json.loads(text.removeprefix(MARKER))))
    sys.modules["tensorrt_llm.logger"] = logger_module
    spec = importlib.util.spec_from_file_location(name, path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    probe.os = NS(getpid=lambda: pid, readlink=os.readlink)
    probe.monotonic_ns = source_clock.monotonic_ns
    return probe


def build_adapter(path, probe, source_clock, np):
    parsed = ast.parse(path.read_bytes())
    needed = {"start_load", "_put_load", "_read", "_drain_loads", "load_finished"}
    methods = [node for definition in parsed.body if isinstance(definition, ast.ClassDef)
               for node in definition.body if isinstance(node, ast.FunctionDef) and node.name in needed]
    if len(methods) != len(needed):
        raise ValueError("the staged pool methods changed")
    scope = {"dyno_trace": probe, "time": source_clock, "torch": NS(cuda=NS(set_device=lambda _: None)),
             "logger": NS(warning=lambda _: None), "mpi_rank": lambda: 0, "_LOAD": 0, "_ParkJob": type("Park", (), {}),
             "_LEASE_MARGIN_S": 0, "np": np, "ON_GPU": 1, "ON_HOST": 2, "READ": "read",
             "RuntimeError": RuntimeError}
    exec(compile(ast.Module(body=methods, type_ignores=[]), path, "exec"), scope)
    return type("Pool", (), {name: scope[name] for name in needed})


def drive(pool_class, probe, rpc, source_clock, np, native, client, *, early_schedule=False, failed=False,
          native_move=None):
    pool = pool_class()
    pool._device = 0
    pool._lock = Lock()
    pool._load_q = PriorityQueue()
    pool._load_seq = count()
    pool._loads_waiting = 0
    pool._load_done = {}
    pool._load_pending = set()
    pool._load_announced = set()
    pool._load_failed = set()
    pool._stats = NS(**dict.fromkeys(("loads", "load_failed", "load_bytes", "loaded_for_check",
                                    "from_gpu_bytes", "from_gpu_s", "from_host_bytes", "from_host_s",
                                    "from_self_bytes", "from_self_s", "first_touch", "import_wait_s",
                                    "wait_s", "wait_max", "read_s", "read_max"), 0))
    pool.link = NS(rank=0, read_done=lambda _: None)
    pool.check = False
    pool.gpu = object()
    pool._peer = lambda peer, tier: (peer, tier)
    pool._copier = lambda: NS(copy=lambda *_: 4096)

    def move(_op, _gpu, _dst, location, _slots, *, info):
        if failed:
            raise RuntimeError("fixture transfer failure")
        if native_move is not None:
            return native_move(_op, _gpu, _dst, location, _slots, info=info)
        ticks = {(1, 1): 2, (1, 2): 3, (2, 1): 4}
        for _ in range(ticks[location]):
            source_clock.monotonic_ns()
        return 4096

    pool.mover = NS(move=move)
    rpc.rpc(f"server-{client}", client, {})
    batch = NS(context_requests=[NS(request_id=native, py_client_id=client, is_first_context_chunk=True, is_dummy=False)])
    executor = NS(global_rank=0, iter_counter=native, is_warmup=True)
    locations = ((1, 1),) if early_schedule else ((0, 1), (1, 1), (1, 2), (2, 1))
    peers, tiers = zip(*locations)
    grant = NS(started=False, deadline=1000, lease=1, n=len(locations), src=np.asarray(peers),
               kind=np.asarray(tiers), slot=np.arange(len(locations)))
    pool.start_load(native, grant, np.arange(len(locations)),
                    ready=NS(synchronize=source_clock.monotonic_ns))
    pool._put_load(1, None)
    pool._drain_loads()
    if early_schedule:
        probe.scheduled(executor, batch)
    if pool.load_finished([native]) != [native] or (native in pool._load_failed) != failed:
        raise ValueError("the patched poll changed the native completion or failure state")
    if not early_schedule:
        probe.scheduled(executor, batch)
    with probe.forward(executor, batch):
        source_clock.monotonic_ns()


def workspace_control(path, worker, rpc, events, lean):
    """Run the exact staged workspace boundary and pinned budget helpers."""
    cls = next(node for node in ast.parse(path.read_bytes()).body
               if isinstance(node, ast.ClassDef) and node.name == "PyExecutor")
    names = {"_compute_scheduled_tokens", "_context_attended_kv_len", "_cap_context_by_total_kv_len",
             "_warn_if_ctx_mla_kv_len_cap_degenerate", "_get_ctx_mla_kv_len_cap"}
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = {"logger": NS(debug=lambda _: None, warning=lambda _: None)}
    exec(compile(ast.Module(body=methods, type_ignores=[]), path, "exec"), scope)
    executor_type = type("Executor", (), {name: scope[name] for name in names})

    schedule = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_schedule")
    index = next(i for i, node in enumerate(schedule.body) if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "workspace_candidates")
    boundary = compile(ast.Module(body=schedule.body[index:index + 3], type_ignores=[]), path, "exec")
    contexts = [NS(request_id=i, py_client_id=client, is_dummy=False, is_first_context_chunk=True,
                   context_current_position=cached, estimated_reusable_tokens=cached, orig_prompt_len=cached + chunk,
                   context_remaining_length=chunk, context_chunk_size=chunk)
                for i, client, cached, chunk in ((550, 201, 65536, 3200), (551, 202, 81920, 4350), (552, 203, 16384, 512))]
    attempts = {}
    for req in contexts:
        client_id = req.py_client_id
        trace, span = f"{client_id:032x}", f"{req.request_id:016x}"
        server = f"server-{client_id}"
        rpc.rpc(server, client_id, {"traceparent": f"00-{trace}-{span}-01"})
        attempts[(trace, server)] = {"externalId": f"offer-{client_id}", "host": events[-1]["hostname"], "prefillSpanId": span}
    cases = ((64, None, contexts[:2], 8192, contexts[:2]), (128, 100000, contexts[:2], 8192, contexts[:1]),
             (192, 0, contexts[:2], 8192, contexts[:1]), (256, 100000, contexts, 8192, contexts[:1]),
             (320, 100000, contexts, 3500, contexts[:1]))
    for iteration, cap, candidates, budget, admitted in cases:
        executor = executor_type()
        executor.global_rank, executor.iter_counter, executor.is_warmup = 0, iteration, False
        executor.max_num_tokens, executor.max_seq_len = budget, 1048576
        executor.kv_cache_manager = NS(fp8_ctx_mla_kv_len_cap=cap)
        expected = {"self": executor, "dyno_trace": worker, "scheduled_context_requests": candidates,
                    "scheduler_output": NS(generation_requests=[])}
        exec(boundary, expected)
        if expected["scheduled_context_requests"] != admitted:
            raise ValueError("instrumented schedule changed native guard admission")
        # Keep the zero-cap sample as a valid decision without an observed forward.
        if cap != 0:
            with worker.forward(executor, NS(context_requests=admitted)):
                pass

    rows = []
    _, summary = join(events, attempts=attempts, workspace_rows=rows)
    verdict = verify(lean, rows, kind="prefill-workspace")
    details = verdict["details"]
    if (details["rankSamples"] != 5 or details["samplesWithWorkspaceDeferrals"] != 4
            or details["samplesWithMatchingForward"] != 4 or details["matchedRankForwardsWithOneFittingBackfill"] != 1
            or details["matchedForwardsAtOrAbove90PercentEstimatedComputeBudget"] != 2
            or details["independentlyJoinedCandidateOffers"] != 3 or details["independentlyJoinedOffersFittingBackfill"] != 1):
        raise ValueError("workspace fixture confused forward engagement, compute budget, and workspace deferrals")
    bad = [{**rows[1], "admitted": [550, 551]}]
    rejected = verify(lean, bad, "rejected", kind="prefill-workspace")
    foreign = []
    join(events, {"other-run-offer"}, workspace_rows=foreign)
    if foreign:
        raise ValueError("workspace fixture joined the wrong request population")
    wrong_span = deepcopy(attempts)
    wrong_span[(f"{203:032x}", "server-203")]["prefillSpanId"] = "f" * 16
    foreign = []
    join(events, attempts=wrong_span, workspace_rows=foreign)
    wrong_span_details = verify(lean, foreign, kind="prefill-workspace")["details"]
    if wrong_span_details["independentlyJoinedOffersFittingBackfill"] != 0:
        raise ValueError("workspace fixture credited a candidate from a different engine attempt")
    return {"workspaceCoverage": summary["workspaceCoverage"], "workspaceLeanVerdict": verdict,
            "overCapAdmissionControl": rejected["reason"], "unrelatedLedgerRejected": True,
            "wrongSpanBackfillCreditRejected": True}


def qualify(overlay, lean):
    import numpy as np

    os.environ.update(DYNO_LEAN_GLM_TRACE_SCOPE="glm-prefill-fixture", DYNO_LEAN_GLM_PREFILL_TRACE="1",
                      DYNO_LEAN_GLM_PREFILL_NVTX="0")
    source_clock = clock()
    events = []
    worker = probe_module(overlay / PROBE, "prefill_worker_fixture", 701, source_clock, events)
    rpc = probe_module(overlay / PROBE, "prefill_rpc_fixture", 702, source_clock, events)
    cls = build_adapter(overlay / ADAPTER, worker, source_clock, np)
    sampled = (native for native in count(1) if worker.selected(native))
    drive(cls, worker, rpc, source_clock, np, next(sampled), 100)
    drive(cls, worker, rpc, source_clock, np, next(sampled), 101, early_schedule=True)
    drive(cls, worker, rpc, source_clock, np, next(sampled), 102, failed=True)
    expected = {"server-100", "server-101", "server-102"}
    rows, summary = join(events, expected)
    clocks = {row["pid"]: row["prefillMonotonicClock"] for row in events if "prefillMonotonicClock" in row}
    if (set(clocks) != {701, 702} or len(set(clocks.values())) != 1 or not clocks[701]
            or any(row.get("monotonicClock") != clocks[701] for row in rows)):
        raise ValueError("the staged recorder did not bind worker events to the shared kernel clock")
    verdict = verify(lean, rows)
    if (verdict["details"]["checkedRankLoads"] != 2 or verdict["details"]["scheduledBeforePoll"] != 1
            or summary["rankLoadCoverage"]["failedOrEmptyRead"] != 1):
        raise ValueError("fixture did not distinguish timing orders and failed loads")
    if (verdict["details"]["loadsWithPeerGroups"], verdict["details"]["loadsWithMultipleRemotePeers"],
            verdict["details"]["multiPeerSerialReadTime"]["p90Ns"],
            verdict["details"]["multiPeerIdealOverlapSavings"]["p90Ns"]) != (2, 1, 12_000_000, 5_000_000):
        raise ValueError("fixture did not preserve local-copy or same-peer serialization in the overlap bound")
    damaged = deepcopy(rows[0])
    damaged["peerReads"]["groups"][-1]["startNs"] = damaged["peerReads"]["groups"][0]["startNs"]
    crossed_peers = verify(lean, [damaged], "rejected")

    foreign = deepcopy(events)
    for row in foreign:
        if row["event"] == "rpc":
            row["scope"] = "different-worker"
    wrong_scope, _ = join(foreign, expected)
    no_ledger, _ = join(events, {"unrelated-offer"})
    wrong_rank = deepcopy(events)
    next(row for row in wrong_rank if row["event"] == "forward")["rank"] = 1
    crossed, _ = join(wrong_rank, expected)
    impossible = [{**rows[0], "slotReadyNs": rows[0]["publishedNs"] + 1}]
    if wrong_scope or no_ledger or len(crossed) != 1:
        raise ValueError("fixture accepted a different worker, execution rank or benchmark ledger")
    rejected = verify(lean, impossible, "rejected")
    workspace = workspace_control(overlay / EXECUTOR, worker, rpc, events, lean)
    return {"kind": "glm-prefill-pool-timing-qualification", "schemaVersion": 1,
            "scope": "pinned pool start, drain and poll methods with CPU stand-ins", **summary,
            "leanVerdict": verdict, "unrelatedWorkerRejected": True, "unrelatedLedgerRejected": True,
            "processesWithClockIdentity": len(clocks), "rankLoadsWithClockIdentity": len(rows),
            "wrongForwardRankRejected": True,
            "invertedSlotFenceControl": rejected["reason"],
            "overlappingPeerGroupControl": crossed_peers["reason"],
            "workspace": workspace,
            "overlayManifestSha256": sha256((overlay / "manifest.json").read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.overlay, args.lean)))


if __name__ == "__main__":
    main()
