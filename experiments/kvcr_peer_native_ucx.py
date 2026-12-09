"""Measure real KVCR deliver completion over loopback NIXL/UCX with source lookup A/B."""

from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import json
import math
import os
import platform
import statistics
import struct
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser()
parser.add_argument("--stock", type=Path, required=True)
parser.add_argument("--candidate", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--cpus", type=int, nargs=3, default=[21, 22, 23])
parser.add_argument("--pairs", type=int, default=10)
parser.add_argument("--calls-per-trial", type=int, default=24)
parser.add_argument(
    "--case",
    choices=("64-piece-one-label", "3-piece-full-request"),
    help="Run one workload only",
)
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
if len(set(args.cpus)) != 3 or not set(args.cpus) <= os.sched_getaffinity(0):
    parser.error("Select three distinct allowed CPUs")
if args.pairs < 2 or args.calls_per_trial < 1:
    parser.error("Use at least two pairs and one call per trial")

stock_root = args.stock.resolve()
stock_revision = subprocess.check_output(
    ["git", "-C", stock_root, "rev-parse", "HEAD"], text=True
).strip()
if stock_revision != "4efd043359cfa6971125f105cb4a8604c7a28479":
    raise ValueError(f"Unexpected stock KVCR revision {stock_revision}")
subprocess.run(
    ["git", "-C", stock_root, "diff", "--quiet", "HEAD", "--", "src", "tests/unit"],
    check=True,
)

sys.path[:0] = [str(stock_root / "src"), str(stock_root / "tests/unit")]
from _kvcr_test_utils import _recovered_record, _router_hint, free_port
from kvcr import KVCR, KVCRBindings
from kvcr.backends import local_dram_pools as pools
from kvcr.config import (
    KVCRBackendConfigs,
    KVCRConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
)
from kvcr.runtime.control_channels import ZmqPeerControlChannel
from kvcr.service.recovery_journal import install_recovery_records
from kvcr.types import BlockKey, MemoryRef, RegionDescriptor

candidate_path = args.candidate.resolve() / "src/kvcr/backends/local_dram_pools.py"
stock_path = stock_root / "src/kvcr/backends/local_dram_pools.py"
assert Path(pools.__file__).resolve() == stock_path
assert (
    Path(sys.modules[_router_hint.__module__].__file__).resolve()
    == stock_root / "tests/unit/_kvcr_test_utils.py"
)
stock_hash = hashlib.sha256(stock_path.read_bytes()).hexdigest()
candidate_hash = hashlib.sha256(candidate_path.read_bytes()).hexdigest()


def compile_candidate(path):
    tree = ast.parse(path.read_bytes())
    (owner,) = (
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_LocalDramPools"
    )
    (method,) = (
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name == "acquire_readers"
    )
    (layout_indices,) = (
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_layout_indices"
    )
    scope = dict(vars(pools))
    exec(
        compile(
            ast.Module(body=[layout_indices, method], type_ignores=[]),
            str(path),
            "exec",
        ),
        scope,
    )
    return scope["acquire_readers"]


stock_method = pools._LocalDramPools.acquire_readers
candidate_method = compile_candidate(candidate_path)
PAGE = os.sysconf("SC_PAGE_SIZE")
KEY_ADAPTER = SimpleNamespace(encode_to_router=lambda key: key[-1])
CPU_MAIN, CPU_SOURCE, CPU_TARGET = args.cpus


def cfg(name, control, *, local_dram=None, framework_regions=None):
    return KVCR(
        KVCRConfig(
            nixl_agent_name=name,
            pool_layouts=[("", PAGE)],
            nixl_listen_port=0,
            operation_timeout_ms=15000,
            abandon_timeout_ms=30000,
        ),
        KVCRBindings(key_adapter=KEY_ADAPTER, framework_control=control),
        KVCRBackendConfigs(
            framework_regions=framework_regions or [],
            local_dram=local_dram,
            remote_fw_dram=RemoteFWDramOptions(eager_ctrl_connect=False),
        ),
    )


def pin_thread(kvcr, cpu):
    os.sched_setaffinity(kvcr._core._progress._thread.native_id, {cpu})


def make_fixture(source_labels, requested_labels, pages):
    source_labels = tuple(source_labels)
    requested_labels = tuple(requested_labels)
    source_mem = ctypes.create_string_buffer(pages * len(source_labels) * PAGE)
    dest_mem = ctypes.create_string_buffer(
        bytes([0xA5]) * pages * len(requested_labels) * PAGE
    )
    source_port = free_port()
    target_port = free_port()
    source_control = ZmqPeerControlChannel("127.0.0.1", source_port, "127.0.0.1")
    source = cfg(
        "native-peer-source",
        source_control,
        local_dram=LocalDramOptions(
            [("", ctypes.addressof(source_mem), len(source_mem))], "UCX"
        ),
    )
    pin_thread(source, CPU_SOURCE)
    keys = tuple(BlockKey(i.to_bytes(7, "big") + bytes([i])) for i in range(pages))
    records = {}
    expected = {}
    for i, key in enumerate(keys):
        slots = []
        for j, label in enumerate(source_labels):
            slot = i * len(source_labels) + j
            slots.append((label, slot))
            data = struct.pack("<II", i + 1, j + 1) * (PAGE // 8)
            ctypes.memmove(ctypes.addressof(source_mem) + slot * PAGE, data, PAGE)
            expected[(i, label)] = data
        records[key] = _recovered_record(g2=slots)
    install_recovery_records(source._core, records)
    target_regions = [
        RegionDescriptor(
            addr=ctypes.addressof(dest_mem),
            size=PAGE,
            count=pages * len(requested_labels),
            label=":*",
        )
    ]
    target_control = ZmqPeerControlChannel("127.0.0.1", target_port, "127.0.0.1")
    target = cfg("native-peer-target", target_control, framework_regions=target_regions)
    pin_thread(target, CPU_TARGET)
    endpoint = source_control.endpoint
    return source, target, source_mem, dest_mem, keys, expected, endpoint


def deliver_once(
    target,
    dest_mem,
    keys,
    expected,
    source_endpoint,
    requested_labels,
    request_id,
    counters=None,
):
    # Poison every destination before each operation, outside the timed interval.
    # A stale successful completion can no longer pass by leaving prior bytes intact.
    ctypes.memset(ctypes.addressof(dest_mem), 0xA5, len(dest_mem))
    target.submit_hint(
        _router_hint(source_endpoint, tuple(key[-1] for key in keys)), request_id
    )
    refs = {}
    for i, key in enumerate(keys):
        refs[key] = [
            MemoryRef(
                end_point_name="native-peer-target",
                label=label,
                element_index=i * len(requested_labels) + j,
            )
            for j, label in enumerate(requested_labels)
        ]
    start = time.perf_counter_ns()
    handle = target.deliver(refs, request_id=request_id)
    deadline = time.monotonic() + 20
    completed = None
    while time.monotonic() < deadline:
        for op_handle, result in target.poll_completed():
            if op_handle == handle:
                completed = result
                break
        if completed is not None:
            break
    if completed is None:
        raise TimeoutError("real KVCR deliver did not become visible within 20s")
    elapsed = time.perf_counter_ns() - start
    if set(completed) != set(keys) or not all(completed[key].success for key in keys):
        raise RuntimeError(f"peer completion failure: {completed!r}")
    for i, key in enumerate(keys):
        for j, label in enumerate(requested_labels):
            idx = i * len(requested_labels) + j
            actual = ctypes.string_at(ctypes.addressof(dest_mem) + idx * PAGE, PAGE)
            if actual != expected[(i, label)]:
                raise RuntimeError(f"payload mismatch at page={i} label={label}")
    if counters is not None:
        counters["verifiedCalls"] += 1
        counters["verifiedBlocks"] += len(keys)
        counters["verifiedPayloadBytes"] += len(keys) * len(requested_labels) * PAGE
    return elapsed


def summarize(values):
    ordered = sorted(values)
    return {
        "p50Ns": statistics.median(ordered),
        "p95Ns": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "p95Definition": "nearest-rank (ceil(0.95*n))",
        "minNs": ordered[0],
        "maxNs": ordered[-1],
    }


def run_case(name, source_labels, requested_labels, pages):
    source, target, src_mem, dst_mem, keys, expected, endpoint = make_fixture(
        source_labels, requested_labels, pages
    )
    request_id = f"native-peer-{name}"
    counters = {"verifiedCalls": 0, "verifiedBlocks": 0, "verifiedPayloadBytes": 0}
    try:
        # Warm UCX route, peer metadata, page registrations, allocator, and both methods.
        for method in (stock_method, candidate_method):
            pools._LocalDramPools.acquire_readers = method
            for _ in range(3):
                deliver_once(
                    target,
                    dst_mem,
                    keys,
                    expected,
                    endpoint,
                    requested_labels,
                    request_id,
                    counters,
                )
        pools._LocalDramPools.acquire_readers = stock_method
        if args.smoke:
            starts = [
                deliver_once(
                    target,
                    dst_mem,
                    keys,
                    expected,
                    endpoint,
                    requested_labels,
                    request_id,
                    counters,
                )
                for _ in range(5)
            ]
            return {
                "pages": pages,
                "sourcePieces": len(source_labels),
                "requestedPieces": len(requested_labels),
                "smokeNs": starts,
                "smokeSummary": summarize(starts),
                "correct": True,
                **counters,
            }
        results = {}
        for mode, arms in (
            ("A_A", (stock_method, stock_method)),
            ("A_B", (stock_method, candidate_method)),
        ):
            pairs = []
            for pair in range(args.pairs):
                order = (0, 1) if pair % 2 == 0 else (1, 0)
                samples = {}
                for arm_index in order:
                    method = arms[arm_index]
                    pools._LocalDramPools.acquire_readers = method
                    latencies = [
                        deliver_once(
                            target,
                            dst_mem,
                            keys,
                            expected,
                            endpoint,
                            requested_labels,
                            request_id,
                            counters,
                        )
                        for _ in range(args.calls_per_trial)
                    ]
                    samples[arm_index] = {
                        "latenciesNs": latencies,
                        **summarize(latencies),
                    }
                pairs.append(
                    {"order": list(order), "stock": samples[0], "other": samples[1]}
                )
            deltas = [
                100 * (pair["other"]["p95Ns"] / pair["stock"]["p95Ns"] - 1)
                for pair in pairs
            ]
            results[mode] = {
                "pairs": pairs,
                "summary": {
                    "stockP50Ns": statistics.median(p["stock"]["p50Ns"] for p in pairs),
                    "otherP50Ns": statistics.median(p["other"]["p50Ns"] for p in pairs),
                    "stockP95Ns": statistics.median(p["stock"]["p95Ns"] for p in pairs),
                    "otherP95Ns": statistics.median(p["other"]["p95Ns"] for p in pairs),
                    "pairedMedianP95Pct": statistics.median(deltas),
                    "pairedRangeP95Pct": [min(deltas), max(deltas)],
                },
            }
        return {
            "pages": pages,
            "sourcePieces": len(source_labels),
            "requestedPieces": len(requested_labels),
            "requestedLabels": list(requested_labels),
            "correct": True,
            **counters,
            **results,
        }
    finally:
        pools._LocalDramPools.acquire_readers = stock_method
        target.close()
        source.close()


os.sched_setaffinity(0, {CPU_MAIN})
receipt = {
    "schemaVersion": 1,
    "kind": "kvcr-native-peer-deliver-ucx-loopback",
    "correctnessBoundary": "destination is reset to 0xA5 before every call outside timing; require target completion success and exact expected bytes for every requested page before recording latency",
    "timedBoundary": "target KVCR.deliver call through target.poll_completed visibility; real source claim, real NIXL/UCX write, ZMQ peer control",
    "architecture": platform.machine(),
    "pythonVersion": platform.python_version(),
    "nixlVersion": version("nixl"),
    "ucxTls": os.environ.get("UCX_TLS"),
    "cpus": args.cpus,
    "stockRevision": stock_revision,
    "stockSourceSha256": stock_hash,
    "candidateSourceSha256": candidate_hash,
    "pages": 31,
    "pageBytes": PAGE,
    "pairs": args.pairs,
    "callsPerTrial": args.calls_per_trial,
    "cases": {},
}
cases = [
    ("64-piece-one-label", tuple(f":layer{i}" for i in range(64)), (":layer35",), 31),
    ("3-piece-full-request", (":A", ":B", ":C"), (":A", ":B", ":C"), 31),
]
for name, source_labels, requested_labels, pages in cases:
    if args.case and name != args.case:
        continue
    print(f"running {name}", flush=True)
    receipt["cases"][name] = run_case(name, source_labels, requested_labels, pages)
with args.out.open("x") as stream:
    json.dump(receipt, stream, indent=2, allow_nan=False)
    stream.write("\n")
print(
    json.dumps(
        {
            name: {mode: row[mode]["summary"] for mode in ("A_A", "A_B") if mode in row}
            if "A_A" in row
            else row["smokeSummary"]
            for name, row in receipt["cases"].items()
        },
        indent=2,
    ),
    flush=True,
)
print(f"receipt={args.out}", flush=True)
