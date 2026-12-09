"""Exercise the pinned vLLM store methods against native KVCR at two occupancies."""

from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import json
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic, monotonic_ns, sleep, thread_time_ns
from types import MethodType, SimpleNamespace

from .kvcr_g2_single_slot import CHECKER, PREFIX, ROOT, SOURCE, STOCK_REVISION, identity

VLLM_SOURCE = "https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/v1/kv_offload/tiering/kvcr/manager.py"
VLLM_SHA256 = "25e83867c46121b09d0aef7ad90a05c14b741ebd0eaa89a6cfa159ca169915bb"
BATCH = 16
WARMUP = 2
BATCHES = 10
BLOCK_BYTES = 65536
CAPACITY = {"headroom": BATCH * (WARMUP + BATCHES), "steadyEviction": BATCH * WARMUP}
STORE_METHODS = ("submit_store", "_make_descriptor", "get_finished_jobs", "_poll_finished_jobs", "_align_sequence")
CORE = Path("src/kvcr/runtime/core.py")


def core_identity(checkout):
    return {**identity(checkout), "coreSha256": hashlib.sha256((checkout / CORE).read_bytes()).hexdigest()}


def attach_store_methods(adapter_source, tier):
    from kvcr.types import BlockKey, MemoryRef

    raw = adapter_source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != VLLM_SHA256:
        raise ValueError("vLLM adapter differs from the pinned v0.35.0 source")
    tree = ast.parse(raw)
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    methods = [node for node in classes["KVCRSecondaryTierManager"].body
               if isinstance(node, ast.FunctionDef) and node.name in STORE_METHODS]
    [decode] = [node for node in classes["_VllmKeyAdapter"].body
                if isinstance(node, ast.FunctionDef) and node.name == "decode_from_framework"]
    if {method.name for method in methods} != set(STORE_METHODS):
        raise ValueError("Could not find the pinned vLLM store boundary")
    for method in methods:
        method.decorator_list = []
    annotations = ast.parse("from __future__ import annotations").body
    ns = {"BlockKey": BlockKey, "MemoryRef": MemoryRef, "JobResult": SimpleNamespace, "OffloadKey": bytes,
          "order_request_keys": lambda groups, context: sorted(groups[0], key=context._offload_key_positions.__getitem__)}
    module = ast.Module(body=[*annotations, *methods, decode], type_ignores=[])
    # The complete public adapter is digest-checked before compiling its selected methods.
    exec(compile(ast.fix_missing_locations(module), "pinned-vllm-kvcr-manager.py", "exec"), ns)  # noqa: S102
    for name in STORE_METHODS:
        setattr(tier, name, MethodType(ns[name], tier))
    tier._key_adapter.decode_from_framework = MethodType(ns[decode.name], tier._key_adapter)


def run_profile(adapter_source, capacity, cpus, *, capture=False, on_drained_batch=None):
    import numpy as np
    from kvcr import KVCR, KVCRBindings
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions
    from kvcr.policy import FIFOPolicy
    from kvcr.types import CacheTier, QueryStatus, RegionDescriptor

    src = ctypes.create_string_buffer(BATCH * BLOCK_BYTES)
    dst = ctypes.create_string_buffer(capacity * BLOCK_BYTES)
    addr = ctypes.addressof(dst)
    agent = "kvcr-vllm-pressure"
    key_adapter = SimpleNamespace(encode_to_router=lambda key: int.from_bytes(key, "big"))
    os.sched_setaffinity(0, {cpus[1]})
    runner = KVCR(KVCRConfig(pool_layouts=[("", BLOCK_BYTES)], nixl_agent_name=agent, nixl_listen_port=0),
                  KVCRBindings(key_adapter=key_adapter, policy=FIFOPolicy()),
                  KVCRBackendConfigs(
                      framework_regions=[RegionDescriptor(addr=ctypes.addressof(src), size=BLOCK_BYTES, count=BATCH)],
                      local_dram=LocalDramOptions([("", addr, ctypes.sizeof(dst))], backend="UCX")))
    os.sched_setaffinity(0, {cpus[0]})
    with closing(runner):
        pools = runner._core._local_dram._pools
        allocations = []
        if capture:
            allocate = pools._allocate_slots

            def observe(layout, protected, deadline):
                free = len(pools._free_slots[""])
                locations, evicted, waiting = allocate(layout, protected, deadline)
                allocations.append({"freeBefore": free,
                                    "locations": [{"label": label, "slot": slot} for label, slot in locations],
                                    "evictions": [int.from_bytes(key, "big") for key in evicted], "waiting": waiting})
                return locations, evicted, waiting

            pools._allocate_slots = observe
        tier = SimpleNamespace(_kvcr=runner, _key_adapter=key_adapter, _nixl_agent_name=agent,
                               _jobs_by_op={}, _finished_jobs=[],
                               _framework_pin_adapter=SimpleNamespace(take_pin_job_results=list))
        attach_store_methods(adapter_source, tier)
        timings = []
        chunk_ids = np.arange(BATCH, dtype=np.int64)
        for batch in range(WARMUP + BATCHES):
            first = batch * BATCH
            keys = [(index + 1).to_bytes(8, "big") for index in range(first, first + BATCH)]
            payloads = [key * (BLOCK_BYTES // len(key)) for key in keys]
            ctypes.memmove(src, b"".join(payloads), ctypes.sizeof(src))
            job = SimpleNamespace(keys=keys, chunk_ids=chunk_ids, job_id=batch,
                                  req_context=SimpleNamespace(_offload_key_positions=dict(zip(keys, range(BATCH), strict=True))))
            start = monotonic_ns()
            caller = thread_time_ns()
            tier.submit_store(job)
            caller = thread_time_ns() - caller
            deadline = monotonic() + 10
            while not (completed := tier.get_finished_jobs()):
                if monotonic() >= deadline:
                    raise TimeoutError("Native vLLM adapter did not complete its KVCR store")
                sleep(.00002)
            wall = monotonic_ns() - start
            if len(completed) != 1 or completed[0].job_id != batch or not completed[0].success or tier._jobs_by_op:
                raise ValueError("vLLM store completion failed or reported the wrong job")
            for index, payload in enumerate(payloads, start=first):
                if ctypes.string_at(addr + (index % capacity) * BLOCK_BYTES, BLOCK_BYTES) != payload:
                    raise ValueError("KVCR registered slot contents differ from the submitted key bytes")
            if runner.query(keys) != [(QueryStatus.HIT, CacheTier.LOCAL_G2)] * len(keys):
                raise ValueError("A completed store is not the current resident")
            if first >= capacity:
                evicted = [(i + 1).to_bytes(8, "big") for i in range(first - capacity, first - capacity + BATCH)]
                if runner.query(evicted) != [(QueryStatus.MISS, None)] * len(evicted):
                    raise ValueError("FIFO did not evict the expected keys")
            if batch >= WARMUP:
                timings.append({"submitCallerCpuNs": caller, "completionWallNs": wall})
            if on_drained_batch is not None:
                on_drained_batch(batch + 1, runner)
        return allocations if capture else timings


def worker(checkout, adapter, cpus, witness):
    sys.path.insert(0, str(checkout / "src"))
    from kvcr.backends import local_dram_pools
    if Path(local_dram_pools.__file__).resolve() != checkout / SOURCE:
        raise ValueError("Loaded KVCR from a different checkout")
    os.sched_setaffinity(0, {cpus[0]})
    result = {profile: run_profile(adapter, slots, cpus, capture=witness) for profile, slots in CAPACITY.items()}
    print(PREFIX + json.dumps(result))


def compare(stock, candidate, adapter, cpus, count, baseline_revision=STOCK_REVISION):
    sources = {"stock": core_identity(stock), "candidate": core_identity(candidate)}
    if sources["stock"]["revision"] != baseline_revision:
        raise ValueError("Expected the pinned KVCR baseline source")

    def sample(checkout, witness=False):
        command = [sys.executable, "-B", "-m", "experiments.kvcr_vllm_deposit_pressure", str(checkout),
                   "--adapter", str(adapter), "--cpus", *map(str, cpus), "--worker"]
        if witness:
            command.append("--witness")
        result = subprocess.run(command, cwd=ROOT, timeout=45, text=True, capture_output=True, check=False,
                                env=dict(os.environ, UCX_TLS="self,tcp", UCX_NET_DEVICES="lo", PYTHONHASHSEED="0"))
        if result.returncode:
            raise RuntimeError(result.stdout[-1500:] + result.stderr[-3500:])
        [line] = [line for line in result.stdout.splitlines() if line.startswith(PREFIX)]
        return json.loads(line.removeprefix(PREFIX))

    witnesses = {}
    with TemporaryDirectory(prefix="dyno-lean-kvcr-vllm-") as directory:
        capture = Path(directory) / "capture.json"
        for name, checkout in (("stock", stock), ("candidate", candidate)):
            observations = sample(checkout, witness=True)
            capture.write_text(json.dumps(observations))
            verdict = json.loads(subprocess.check_output([CHECKER, "check-kvcr-vllm-pressure", capture], timeout=10))
            if verdict["status"] != "accepted":
                raise ValueError("Lean did not accept a pressure witness")
            witnesses[name] = {"observations": observations, "leanVerdict": verdict}

    runs = {"comparison": [], "stockControl": []}
    for index in range(count):
        order = ("candidate", "stock") if index % 2 else ("stock", "candidate")
        for name, ordered in (("comparison", order), ("stockControl", tuple(reversed(order)))):
            observations = {arm: sample(candidate if name == "comparison" and arm == "candidate" else stock)
                            for arm in ordered}
            runs[name].append({"order": ordered, **observations})
    if sources != {"stock": core_identity(stock), "candidate": core_identity(candidate)}:
        raise ValueError("KVCR source changed during the comparison")
    return {"schemaVersion": 1, "kind": "kvcr-vllm-deposit-pressure", "sources": sources, "cpus": cpus,
            "adapter": {"source": VLLM_SOURCE, "sha256": VLLM_SHA256, "methods": STORE_METHODS},
            "keysPerBatch": BATCH, "warmupBatches": WARMUP, "timedBatches": BATCHES, "slotBytes": BLOCK_BYTES,
            "capacity": CAPACITY, "witnesses": witnesses, "runs": runs,
            "summary": {name: summarize(trials, BATCH) for name, trials in runs.items()}}


def summarize(trials, keys_per_batch):
    report = {}
    for profile in CAPACITY:
        metrics = {}
        for metric in ("submitCallerCpuNs", "completionWallNs"):
            measured = [tuple(median(row[metric] for row in pair[arm][profile]) / keys_per_batch
                              for arm in ("stock", "candidate")) for pair in trials]
            changes = [100 * (candidate / stock - 1) for stock, candidate in measured]
            metrics[metric] = {"stock": median(row[0] for row in measured), "candidate": median(row[1] for row in measured),
                               "pairedPercent": median(changes), "fasterPairs": sum(change < 0 for change in changes)}
        report[profile] = metrics
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpus", type=int, nargs=2, required=True)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--baseline-revision", default=STOCK_REVISION,
                        help="full commit of the comparison baseline, defaulting to pinned upstream KVCR")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--witness", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if len(set(args.cpus)) != 2 or not set(args.cpus) <= os.sched_getaffinity(0) or not 1 <= args.pairs <= 40:
        parser.error("Pass two available CPUs and 1–40 pairs")
    if args.worker:
        worker(args.stock.resolve(), args.adapter, args.cpus, args.witness)
    else:
        if args.candidate is None or args.output is None:
            parser.error("Pass a candidate checkout and output path")
        result = compare(args.stock.resolve(), args.candidate.resolve(), args.adapter, args.cpus, args.pairs,
                         args.baseline_revision)
        with args.output.open("x") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
