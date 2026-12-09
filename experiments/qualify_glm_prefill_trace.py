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
from .stage_glm_prefill_trace import ADAPTER, PROBE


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
    probe.os = NS(getpid=lambda: pid)
    probe.monotonic_ns = source_clock.monotonic_ns
    return probe


def build_adapter(path, probe, source_clock):
    parsed = ast.parse(path.read_bytes())
    needed = {"start_load", "_put_load", "_drain_loads", "load_finished"}
    methods = [node for definition in parsed.body if isinstance(definition, ast.ClassDef)
               for node in definition.body if isinstance(node, ast.FunctionDef) and node.name in needed]
    if len(methods) != len(needed):
        raise ValueError("the staged pool methods changed")
    scope = {"dyno_trace": probe, "time": source_clock, "torch": NS(cuda=NS(set_device=lambda _: None)),
             "logger": NS(warning=lambda _: None), "mpi_rank": lambda: 0, "_LOAD": 0, "_ParkJob": type("Park", (), {}),
             "_LEASE_MARGIN_S": 0, "np": NS(asarray=lambda value, _: value, int64=int),
             "RuntimeError": RuntimeError}
    exec(compile(ast.Module(body=methods, type_ignores=[]), path, "exec"), scope)
    return type("Pool", (), {name: scope[name] for name in needed})


def drive(pool_class, probe, rpc, source_clock, native, client, *, early_schedule=False, failed=False):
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
                                    "wait_s", "wait_max", "read_s", "read_max"), 0))
    pool.link = NS(read_done=lambda _: None)
    pool.check = False

    def read(*_):
        source_clock.monotonic_ns()
        if failed:
            raise RuntimeError("fixture transfer failure")
        return 4096

    pool._read = read
    rpc.rpc(f"server-{client}", client, {})
    batch = NS(context_requests=[NS(request_id=native, py_client_id=client, is_first_context_chunk=True, is_dummy=False)])
    executor = NS(global_rank=0, iter_counter=native)
    pool.start_load(native, NS(started=False, deadline=1000, lease=1, n=1), [0],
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


def qualify(overlay, lean):
    os.environ.update(DYNO_LEAN_GLM_TRACE_SCOPE="glm-prefill-fixture", DYNO_LEAN_GLM_PREFILL_TRACE="1",
                      DYNO_LEAN_GLM_PREFILL_NVTX="0")
    source_clock = clock()
    events = []
    worker = probe_module(overlay / PROBE, "prefill_worker_fixture", 701, source_clock, events)
    rpc = probe_module(overlay / PROBE, "prefill_rpc_fixture", 702, source_clock, events)
    cls = build_adapter(overlay / ADAPTER, worker, source_clock)
    sampled = (native for native in count(1) if worker.selected(native))
    drive(cls, worker, rpc, source_clock, next(sampled), 100)
    drive(cls, worker, rpc, source_clock, next(sampled), 101, early_schedule=True)
    drive(cls, worker, rpc, source_clock, next(sampled), 102, failed=True)
    expected = {"server-100", "server-101", "server-102"}
    rows, summary = join(events, expected)
    verdict = verify(lean, rows)
    if (verdict["details"]["checkedRankLoads"] != 2 or verdict["details"]["scheduledBeforePoll"] != 1
            or summary["rankLoadCoverage"]["failedOrEmptyRead"] != 1):
        raise ValueError("fixture did not distinguish timing orders and failed loads")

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
    return {"kind": "glm-prefill-pool-timing-qualification", "schemaVersion": 1,
            "scope": "pinned pool start, drain and poll methods with CPU stand-ins", **summary,
            "leanVerdict": verdict, "unrelatedWorkerRejected": True, "unrelatedLedgerRejected": True,
            "wrongForwardRankRejected": True,
            "invertedSlotFenceControl": rejected["reason"],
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
