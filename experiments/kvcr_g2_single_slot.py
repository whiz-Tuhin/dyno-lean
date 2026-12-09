"""Compare KVCR G2 allocation and native deposit with the one-slot fast path."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
from collections import deque
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic, monotonic_ns, sleep, thread_time_ns
from types import SimpleNamespace

from experiments.kvcr_journal_bench import STOCK_REVISION

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("src/kvcr/backends/local_dram_pools.py")
CHECKER = ROOT / ".lake/build/bin/dyno-lean"
PROFILES = {"bare": ("full",), "named": ("swa:l1",), "mixed": ("swa:l1", "full")}
POOLS = ("full", "swa")
ALLOCATIONS = 32768
BLOCK_BYTES = 4096
BATCH = 128
WARMUP = 2
BATCHES = 6
PREFIX = "DYNO_KVCR_RESULT="


def git(checkout, *args):
    return subprocess.check_output(["git", "-C", str(checkout), *args], text=True, timeout=10).strip()


def identity(checkout):
    if git(checkout, "status", "--porcelain", "--", "src"):
        raise ValueError(f"KVCR source is dirty: {checkout}")
    return {"revision": git(checkout, "rev-parse", "HEAD"),
            "allocatorSha256": hashlib.sha256((checkout / SOURCE).read_bytes()).hexdigest()}


def probe_cases(pools, cases):
    observations = []
    for case in cases:
        pools._free_slots = {name: deque(slots) for name, slots in case["before"].items()}
        pools._capacity_eviction_key = b"pending-spill" if case["capacityPending"] else None
        locations, evicted, waiting = pools._allocate_slots(case["layout"], frozenset(), 0)
        observations.append({
            "locations": None if locations is None else [{"label": label, "slot": slot} for label, slot in locations],
            "after": {name: list(slots) for name, slots in pools._free_slots.items()},
            "evictions": len(evicted), "waiting": waiting,
        })
    pools._capacity_eviction_key = None
    return observations


def allocation_sample(pools, layout):
    pools._free_slots = {name: deque(range(ALLOCATIONS)) for name in POOLS}
    use_pools = {label.partition(":")[0] for label in layout}
    samples = [None] * ALLOCATIONS
    allocate = pools._allocate_slots
    excluded = frozenset()
    start = thread_time_ns()
    for index in range(ALLOCATIONS):
        samples[index] = allocate(layout, excluded, 0)
    elapsed = thread_time_ns() - start
    for index, (locations, evicted, waiting) in enumerate(samples):
        if locations != [(label, index) for label in layout] or evicted or waiting:
            raise ValueError(f"Incorrect FIFO allocation at index {index}")
    if any(len(pools._free_slots[name]) != (0 if name in use_pools else ALLOCATIONS) for name in POOLS):
        raise ValueError("Allocation consumed slots from the wrong pool")
    return elapsed


def deposit_sample(layout, cpus, *, steady_eviction=False, capture=False):
    from kvcr import KVCR, KVCRBindings
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions
    from kvcr.policy import FIFOPolicy
    from kvcr.types import BlockKey, CacheTier, MemoryRef, QueryStatus, RegionDescriptor

    keys = BATCH * (WARMUP + BATCHES)
    slots = BATCH * WARMUP if steady_eviction else keys
    memory = {name: ctypes.create_string_buffer(BLOCK_BYTES * slots) for name in POOLS}
    host = {name: ctypes.create_string_buffer(BLOCK_BYTES * keys) for name in POOLS}
    pool_layout = [(name, BLOCK_BYTES) for name in POOLS]
    label_by_pool = {label.partition(":")[0]: label for label in layout}
    payloads = {
        name: b"".join((1 + index * len(POOLS) + number).to_bytes(8, "little") * (BLOCK_BYTES // 8)
                       for index in range(keys))
        for number, name in enumerate(POOLS) if name in label_by_pool
    }
    for name, payload in payloads.items():
        ctypes.memmove(host[name], payload, len(payload))
    agent = "kvcr-g2-native"
    regions = [RegionDescriptor(addr=ctypes.addressof(host[name]), size=BLOCK_BYTES, count=keys, label=label)
               for name, label in label_by_pool.items()]
    bindings = KVCRBindings(key_adapter=SimpleNamespace(encode_to_router=lambda key: int.from_bytes(key, "big")),
                            policy=FIFOPolicy() if steady_eviction else None)
    backends = KVCRBackendConfigs(framework_regions=regions, local_dram=LocalDramOptions(
        [(name, ctypes.addressof(memory[name]), BLOCK_BYTES * slots) for name in POOLS], backend="UCX"))
    # Let the new progress thread inherit its own core, then pin the API caller.
    os.sched_setaffinity(0, {cpus[1]})
    runner = KVCR(KVCRConfig(nixl_agent_name=agent, pool_layouts=pool_layout, nixl_listen_port=0),
                  bindings, backends)
    os.sched_setaffinity(0, {cpus[0]})
    timings = []
    all_keys = []
    observations = []
    with closing(runner):
        if capture:
            pools = runner._core._local_dram._pools
            allocate = pools._allocate_slots

            def observe(requested, protected, deadline):
                full, swa = (len(pools._free_slots[name]) for name in POOLS)
                locations, evicted, waiting = allocate(requested, protected, deadline)
                observations.append({"freeFull": full, "freeSwa": swa,
                                     "locations": [{"label": label, "slot": slot} for label, slot in locations],
                                     "evictions": [int.from_bytes(key, "big") for key in evicted], "waiting": waiting})
                return locations, evicted, waiting

            pools._allocate_slots = observe
        for batch in range(WARMUP + BATCHES):
            deposits = {
                BlockKey((index + 1).to_bytes(8, "big")): [
                    MemoryRef(end_point_name=agent, element_index=index, label=label) for label in layout
                ]
                for index in range(batch * BATCH, (batch + 1) * BATCH)
            }
            wall = monotonic_ns()
            caller = thread_time_ns()
            op = runner.deposit(deposits)
            caller_ns = thread_time_ns() - caller
            deadline = monotonic() + 10
            while True:
                completed = dict(runner.poll_completed())
                if op in completed:
                    break
                if monotonic() >= deadline:
                    raise TimeoutError("Native G2 deposit did not complete")
                sleep(.00002)
            wall_ns = monotonic_ns() - wall
            if completed[op].keys() != deposits.keys() or not all(result.success for result in completed[op].values()):
                raise ValueError("Native G2 deposit membership or status changed")
            if batch >= WARMUP:
                timings.append({"callerCpuNs": caller_ns, "completionWallNs": wall_ns})
            if steady_eviction:
                start = batch * BATCH
                length = BATCH * BLOCK_BYTES
                for pool in label_by_pool:
                    original = start * BLOCK_BYTES
                    destination = (start % slots) * BLOCK_BYTES
                    actual = ctypes.string_at(ctypes.addressof(memory[pool]) + destination, length)
                    if actual != payloads[pool][original:original + length]:
                        raise ValueError("NIXL deposit reused a slot out of FIFO order or copied the wrong bytes")
                if runner.query(list(deposits)) != [(QueryStatus.HIT, CacheTier.LOCAL_G2)] * BATCH:
                    raise ValueError("The new G2 deposit is not resident")
                if start >= slots and runner.query(all_keys[start - slots:start - slots + BATCH]) != [
                    (QueryStatus.MISS, None)
                ] * BATCH:
                    raise ValueError("The oldest G2 blocks did not leave all pools")
            all_keys.extend(deposits)
        resident = all_keys[-slots:]
        if runner.query(resident) != [(QueryStatus.HIT, CacheTier.LOCAL_G2)] * len(resident):
            raise ValueError("KVCR lost a committed deposit")
        if not steady_eviction and any(memory[name].raw != payload for name, payload in payloads.items()):
            raise ValueError("NIXL deposit copied the wrong bytes or slot order")
        if any(memory[name].raw != bytes(BLOCK_BYTES * slots) for name in POOLS if name not in payloads):
            raise ValueError("NIXL deposit touched unrelated memory")
    if capture:
        return observations
    return {"batches": timings, "verifiedKeys": len(all_keys),
            "verifiedBytes": sum(map(len, payloads.values()))}


def worker(checkout, cases_path, cpus, replay_only, steady_eviction=False):
    sys.path.insert(0, str(checkout / "src"))
    from kvcr.backends import local_dram_pools
    from kvcr.config import LocalDramOptions

    if Path(local_dram_pools.__file__).resolve() != checkout / SOURCE:
        raise ValueError("Loaded KVCR from a different checkout")
    os.sched_setaffinity(0, {cpus[0]})
    data = identity(checkout)
    core = SimpleNamespace(pool_layouts=[("full", 8), ("swa", 8)])
    pools = local_dram_pools._LocalDramPools(
        core, LocalDramOptions([("full", 1024, 8 * ALLOCATIONS), ("swa", 1048576, 8 * ALLOCATIONS)]),
        resume_capacity_waiters=lambda: None,
    )
    if cases_path:
        data["cases"] = probe_cases(pools, json.loads(cases_path.read_bytes()))
    if not replay_only:
        data["nixlVersion"] = version("nixl")
        for name, layout in PROFILES.items():
            if steady_eviction:
                data[name] = {"native": deposit_sample(layout, cpus, steady_eviction=True)}
                continue
            # Warm the Python branch before opening the timed allocation window.
            allocation_sample(pools, list(layout))
            data[name] = {"allocationCpuNs": allocation_sample(pools, list(layout)),
                          "native": deposit_sample(layout, cpus)}
        if steady_eviction and cases_path:
            data["pressureWitness"] = {name: deposit_sample(layout, cpus, steady_eviction=True, capture=True)
                                       for name, layout in PROFILES.items()}
    print(PREFIX + json.dumps(data))


def crossover(stock, candidate, cpus, pairs, replay_only, baseline_revision=STOCK_REVISION, *, steady_eviction=False):
    sources = {"stock": identity(stock), "candidate": identity(candidate)}
    if sources["stock"]["revision"] != baseline_revision or git(candidate, "diff", "--name-only", baseline_revision) != str(SOURCE):
        raise ValueError("Expected the pinned KVCR baseline and a candidate changing only the pool allocator file")

    def run(checkout, cases_path=None):
        command = [sys.executable, "-B", "-m", "experiments.kvcr_g2_single_slot", str(checkout),
                   "--cpus", *map(str, cpus), "--worker"]
        if cases_path:
            command += ["--cases", str(cases_path)]
        if replay_only:
            command += ["--replay-only"]
        if steady_eviction:
            command += ["--steady-eviction"]
        env = dict(os.environ, UCX_TLS="self,tcp", UCX_NET_DEVICES="lo", PYTHONHASHSEED="0")
        trial = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=45, check=False)
        if trial.returncode:
            raise RuntimeError(trial.stdout[-2000:] + trial.stderr[-4000:])
        [line] = [line for line in trial.stdout.splitlines() if line.startswith(PREFIX)]
        return json.loads(line.removeprefix(PREFIX))

    cases = json.loads(subprocess.check_output([CHECKER, "generate-kvcr-g2-allocation-tests"], timeout=10))
    with TemporaryDirectory(prefix="kvcr-g2-allocation-") as directory:
        case_path = Path(directory) / "cases.json"
        replay_path = Path(directory) / "replay.json"
        case_path.write_text(json.dumps(cases))
        first = {"stock": run(stock, case_path), "candidate": run(candidate, case_path)}
        replay = {"cases": cases, **{arm: row.pop("cases") for arm, row in first.items()}}
        replay_path.write_text(json.dumps(replay))
        verdict = json.loads(subprocess.check_output([CHECKER, "check-kvcr-g2-allocation", replay_path], timeout=10))
        if steady_eviction:
            pressure_witnesses = {}
            for arm, sample in first.items():
                observations = sample.pop("pressureWitness")
                replay_path.write_text(json.dumps(observations))
                checked = subprocess.check_output([CHECKER, "check-kvcr-g2-group-pressure", replay_path], timeout=10)
                pressure_witnesses[arm] = {"observations": observations, "leanVerdict": json.loads(checked)}
    receipt = {"schemaVersion": 1, "kind": "kvcr-g2-single-slot", "sources": sources,
               "architecture": platform.machine(), "cpus": cpus, "leanVerdict": verdict, "replay": replay}
    if steady_eviction:
        receipt.update(occupancy="steady-fifo-eviction", slotsPerPool=BATCH * WARMUP, pressureWitnesses=pressure_witnesses)
    if replay_only:
        return receipt
    runs = {"comparison": [], "stockControl": []}
    for index in range(pairs):
        order = ("stock", "candidate") if index % 2 == 0 else ("candidate", "stock")
        comparison = first if index == 0 else {name: run(stock if name == "stock" else candidate) for name in order}
        control = {name: run(stock) for name in reversed(order)}
        runs["comparison"].append({"order": order, **comparison})
        runs["stockControl"].append({"order": list(reversed(order)), **control})
    for name, comparisons in runs.items():
        for pair in comparisons:
            expected = sources["candidate"] if name == "comparison" else sources["stock"]
            for arm, source in (("stock", sources["stock"]), ("candidate", expected)):
                if any(pair[arm][key] != value for key, value in source.items()):
                    raise ValueError("KVCR source changed during crossover")
            if pair["stock"]["nixlVersion"] != pair["candidate"]["nixlVersion"]:
                raise ValueError("NIXL version changed during crossover")
    if not steady_eviction:
        receipt["allocationCallsPerSample"] = ALLOCATIONS
    return {**receipt, "blockBytes": BLOCK_BYTES,
            "keysPerBatch": BATCH, "warmupBatches": WARMUP, "timedBatches": BATCHES, "runs": runs,
            "summary": {name: summarize(comparisons, steady_eviction=steady_eviction)
                        for name, comparisons in runs.items()}}


def summarize(comparisons, allocation_count=ALLOCATIONS, keys_per_batch=BATCH, *, steady_eviction=False):
    summary = {}
    for name in PROFILES:
        samples = {
            "allocatorCpuNsPerKey": lambda row: row["allocationCpuNs"] / allocation_count,
            "depositCallerCpuNsPerKey": lambda row: median(x["callerCpuNs"] for x in row["native"]["batches"]) / keys_per_batch,
            "depositCompletionWallNsPerKey": lambda row: median(x["completionWallNs"] for x in row["native"]["batches"]) / keys_per_batch,
        }
        if steady_eviction:
            del samples["allocatorCpuNsPerKey"]
        summary[name] = {}
        for metric, sample in samples.items():
            values = [(sample(pair["stock"][name]), sample(pair["candidate"][name])) for pair in comparisons]
            changes = [100 * (new / old - 1) for old, new in values]
            summary[name][metric] = {"stock": median(old for old, _ in values), "candidate": median(new for _, new in values),
                                     "pairedPercent": median(changes), "fasterPairs": sum(change < 0 for change in changes)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpus", type=int, nargs=2, required=True)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--baseline-revision", default=STOCK_REVISION,
                        help="full commit of the comparison baseline, defaulting to pinned upstream KVCR")
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--steady-eviction", action="store_true", help="fill each pool during warmup, then time FIFO eviction")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cases", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if len(set(args.cpus)) != 2 or not set(args.cpus) <= os.sched_getaffinity(0) or not 1 <= args.pairs <= 40:
        parser.error("Pass two available CPUs and 1–40 pairs")
    if args.replay_only and args.steady_eviction:
        parser.error("Use steady eviction for a timed run with native pressure witnesses")
    logging.basicConfig(level=logging.ERROR)
    if args.worker:
        worker(args.stock.resolve(), args.cases, args.cpus, args.replay_only, args.steady_eviction)
    else:
        if args.candidate is None or args.output is None:
            parser.error("Candidate and output are required")
        result = crossover(args.stock.resolve(), args.candidate.resolve(), args.cpus, args.pairs,
                           args.replay_only, args.baseline_revision, steady_eviction=args.steady_eviction)
        with args.output.open("x") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
