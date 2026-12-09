"""Measure public G3 sparse delivery using matched O_DIRECT reads on one NVMe SSD."""

import argparse
import ast
import ctypes
import fcntl
import hashlib
import importlib.metadata
import json
import math
import mmap
import os
import platform
import random
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stock", type=Path)
parser.add_argument("candidate", type=Path)
parser.add_argument("--storage-root", type=Path, required=True)
parser.add_argument(
    "--cpus", type=int, required=True, nargs=3, metavar=("CALLER", "WORKER1", "WORKER2")
)
parser.add_argument("--pairs", type=int, default=10)
parser.add_argument("--keys", type=int, default=31, help="Number of recovered keys read in each delivery")
parser.add_argument("--pieces-per-delivery", type=int, default=1, choices=range(1, 65), metavar="1..64")
parser.add_argument("--baseline-revision", default="4efd043359cfa6971125f105cb4a8604c7a28479")
parser.add_argument("--queue-depth", type=int, default=1, help="Maximum simultaneous public deliveries")
parser.add_argument("--slot-order", choices=("linear", "permuted"), default="linear")
parser.add_argument("--slot-seed", type=int, default=0)
parser.add_argument(
    "--rounds",
    type=int,
    default=2,
    help="Complete passes over 64 distinct layers per trial",
)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.rounds < 1 or args.pairs < 2 or args.keys < 1 or not 1 <= args.queue_depth <= 64 * args.rounds:
    parser.error("Require positive keys and rounds, at least two pairs, and a depth within the trial length")
if len(set(args.cpus)) != 3 or not set(args.cpus) <= os.sched_getaffinity(0):
    parser.error("Select three distinct allowed CPUs")
stock, candidate = args.stock.resolve(), args.candidate.resolve()
file = Path("src/kvcr/backends/local_disk.py")
base = args.baseline_revision
if (
    subprocess.check_output(
        ["git", "-C", stock, "rev-parse", "HEAD"], text=True
    ).strip()
    != base
):
    raise ValueError("Unexpected KVCR baseline")
subprocess.run(
    [
        "git",
        "-C",
        stock,
        "diff",
        "--quiet",
        base,
        "--",
        "src",
        "tests/unit",
        "uv.lock",
        "pyproject.toml",
    ],
    check=True,
)
os.sched_setaffinity(0, set(args.cpus[1:]))
sys.path[:0] = [str(stock / "src")]
from kvcr import KVCR, KVCRBindings
from kvcr.config import G3Options, KVCRConfig, KVCRBackendConfigs, LocalDramOptions
from kvcr.runtime.core import _BlockRecord
from kvcr.service.recovery_journal import install_recovery_records
from kvcr.types import BlockKey, CacheTier, MemoryRef, QueryStatus, RegionDescriptor
from kvcr.backends import local_disk

assert Path(local_disk.__file__).resolve() == stock / file


def extract_read(path):
    tree = ast.parse(path.read_text())
    g3 = next(
        item
        for item in tree.body
        if isinstance(item, ast.ClassDef) and item.name == "_G3"
    )
    read = next(
        item for item in g3.body if getattr(item, "name", None) == "_start_read"
    )
    g3.body.remove(read)
    return ast.dump(tree), read


stock_tree, _ = extract_read(stock / file)
candidate_tree, candidate_read = extract_read(candidate / file)
if stock_tree != candidate_tree:
    raise ValueError("Only _start_read may differ between arms")
namespace = dict(vars(local_disk))
exec(
    compile(
        ast.Module([candidate_read], type_ignores=[]), str(candidate / file), "exec"
    ),
    namespace,
)
stock_read = local_disk._G3._start_read
candidate_read = namespace["_start_read"]
assert Path(stock_read.__code__.co_filename).resolve() == stock / file
assert Path(candidate_read.__code__.co_filename).resolve() == candidate / file


def verify_backing(root):
    mount = json.loads(
        subprocess.check_output(
            ["findmnt", "-J", "-T", root, "-o", "SOURCE,TARGET,FSTYPE,MAJ:MIN"],
            text=True,
        )
    )["filesystems"][0]
    rootdev = os.stat(root).st_dev
    devno = f"{os.major(rootdev)}:{os.minor(rootdev)}"
    if mount["fstype"] != "ext4" or devno != mount["maj:min"]:
        raise ValueError(f"Expected device-backed ext4, got {mount}")
    node = Path("/sys/dev/block", devno).resolve(strict=True)
    chain = []
    while True:
        chain.append(node.name)
        slaves = list((node / "slaves").iterdir()) if (node / "slaves").is_dir() else []
        if len(slaves) > 1:
            raise ValueError("Benchmark expects a single backing device")
        if slaves:
            node = slaves[0].resolve(strict=True)
        elif (node / "partition").exists():
            node = node.parent
        else:
            break
    drives = json.loads(
        subprocess.check_output(
            ["lsblk", "-J", "-d", "-e", "7", "-o", "NAME,ROTA,MODEL,TRAN"], text=True
        )
    )["blockdevices"]
    drive = next(d for d in drives if d["name"] == node.name)
    if drive["rota"] or drive["tran"] != "nvme":
        raise ValueError(f"Expected nonrotating NVMe backing, got {drive}")
    return {
        "ext4Device": devno,
        "mountSource": mount["source"],
        "deviceChain": chain,
        "drive": drive,
    }, node / "stat"


def read_bytes():
    lines = Path("/proc/self/io").read_text().splitlines()
    return int(
        next(line.split()[1] for line in lines if line.startswith("read_bytes:"))
    )


def nearest95(times):
    return sorted(times)[math.ceil(0.95 * len(times)) - 1]


page = os.sysconf("SC_PAGE_SIZE")
pages, layers, stripes = args.keys, 64, 3
name = "g3-nvme-bench"
num_slots = pages * layers
layout = tuple(f"p:l{i}" for i in range(layers))
keys = tuple(BlockKey(struct.pack(">I", i + 1)) for i in range(pages))
expected = {
    j: b"".join(
        struct.pack("<Q", 1 + i * layers + j) * (page // 8) for i in range(pages)
    )
    for j in range(layers)
}
groups = [tuple((layer + offset) % layers for offset in range(args.pieces_per_delivery)) for layer in range(layers)]
expected_groups = [b"".join(expected[layer] for layer in group) for group in groups]
slot_bytes = pages * page * args.pieces_per_delivery
sentinel = b"\xff" * slot_bytes
requests = [
    [
        {key: [MemoryRef(end_point_name=name, label=layout[layer],
                         element_index=(slot * args.pieces_per_delivery + offset) * pages + index)
               for offset, layer in enumerate(group)] for index, key in enumerate(keys)}
        for group in groups
    ]
    for slot in range(args.queue_depth)
]
root = args.storage_root.resolve(strict=True)
storage, drive_stat = verify_backing(root)
all_start = time.time_ns()
rows = []
with (
    tempfile.TemporaryDirectory(dir=root, prefix="g3-nvme-disposable-") as directory,
    mmap.mmap(-1, slot_bytes * args.queue_depth) as host,
    mmap.mmap(-1, page) as local,
):
    paths = tuple(Path(directory) / f"stripe-{i}.data" for i in range(stripes))
    runner = KVCR(
        KVCRConfig(
            nixl_agent_name=name, pool_layouts=[("p", page)], nixl_listen_port=0
        ),
        KVCRBindings(
            key_adapter=SimpleNamespace(
                encode_to_router=lambda key: int.from_bytes(key, "big")
            )
        ),
        KVCRBackendConfigs(
            framework_regions=[
                RegionDescriptor(
                    addr=ctypes.addressof(ctypes.c_char.from_buffer(host)),
                    size=page,
                    label="p:*",
                    count=pages * args.queue_depth * args.pieces_per_delivery,
                )
            ],
            local_dram=LocalDramOptions(
                [("p", ctypes.addressof(ctypes.c_char.from_buffer(local)), page)]
            ),
            g3=G3Options(
                paths=paths,
                capacity_bytes_per_file=math.ceil(num_slots / stripes) * page,
                backend="POSIX",
            ),
        ),
    )
    try:
        os.sched_setaffinity(0, {args.cpus[0]})
        core = runner._core
        g3 = core._g3
        assert all(
            fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT for fd in g3._direct_fds
        )
        records = {}
        multiplier = 53 if math.gcd(53, num_slots) == 1 else num_slots - 1
        for i, key in enumerate(keys):
            # Coprime multiplier permutes all slots, including offsets across stripes.
            slots = list(((i * layers + j) * multiplier) % num_slots for j in range(layers))
            if args.slot_order == "permuted":
                random.Random(args.slot_seed + i).shuffle(slots)
            slots = tuple(slots)
            records[key] = _BlockRecord(g3=local_disk._G3Residency(layout, slots))
            for j, slot in enumerate(slots):
                payload = expected[j][i * page : (i + 1) * page]
                assert (
                    os.pwrite(
                        g3._owner_fds[slot % stripes], payload, (slot // stripes) * page
                    )
                    == page
                )
        for fd in g3._owner_fds:
            os.fsync(fd)
        install_recovery_records(core, records)
        assert runner.query(keys) == [(QueryStatus.FETCHABLE, CacheTier.G3)] * pages

        def run_calls(sequence):
            origin = time.monotonic_ns()
            in_flight = {}
            available = list(reversed(range(args.queue_depth)))
            samples = [None] * len(sequence)
            next_offer = 0
            outstanding_peak = 0
            while next_offer < len(sequence) or in_flight:
                while available and next_offer < len(sequence):
                    slot = available.pop()
                    layer = sequence[next_offer]
                    offset = slot * slot_bytes
                    host[offset : offset + slot_bytes] = sentinel
                    started = time.monotonic_ns() - origin
                    handle = runner.deliver(requests[slot][layer])
                    returned = time.monotonic_ns() - origin
                    if handle in in_flight:
                        raise RuntimeError(f"Reused pending delivery handle {handle}")
                    in_flight[handle] = (next_offer, slot, started, returned)
                    next_offer += 1
                    outstanding_peak = max(outstanding_peak, len(in_flight))

                finished = tuple(runner.poll_completed())
                observed = time.monotonic_ns() - origin
                for handle, results in finished:
                    offer, slot, started, returned = in_flight.pop(handle)
                    layer = sequence[offer]
                    offset = slot * slot_bytes
                    assert set(results) == set(keys) and all(result.success for result in results.values())
                    assert host[offset : offset + slot_bytes] == expected_groups[layer]
                    verified = time.monotonic_ns() - origin
                    samples[offer] = [layer, returned - started, observed - started, slot, started, verified]
                    available.append(slot)
                if not finished:
                    if observed - min(entry[2] for entry in in_flight.values()) > 5_000_000_000:
                        raise TimeoutError("public deliver timed out")
                    time.sleep(0.00005)

            assert all(sample is not None for sample in samples)
            assert all(record.g3.claim_count == 0 for record in records.values())
            return samples, outstanding_peak, time.monotonic_ns() - origin

        run_calls(list(range(layers)))
        for pair in range(args.pairs):
            order = ["stock", "other"] if pair % 2 == 0 else ["other", "stock"]
            comparisons = ["AA", "AB"] if pair % 4 in (0, 3) else ["AB", "AA"]
            sequence = [
                (pair * 7 + i * 17) % layers for i in range(layers)
            ] * args.rounds
            for comp in comparisons:
                row = {"pair": pair, "comparison": comp, "order": order, "arms": {}}
                for arm in order:
                    impl = (
                        candidate_read
                        if comp == "AB" and arm == "other"
                        else stock_read
                    )
                    with patch.object(local_disk._G3, "_start_read", impl):
                        proc_before = read_bytes()
                        sectors_before = int(drive_stat.read_text().split()[2])
                        begin = time.time_ns()
                        samples, peak, elapsed = run_calls(sequence)
                        end = time.time_ns()
                        sectors = (
                            int(drive_stat.read_text().split()[2]) - sectors_before
                        )
                        proc_bytes = read_bytes() - proc_before
                    row["arms"][arm] = {
                        "samples": samples,
                        "peakOutstanding": peak,
                        "verifiedElapsedNs": elapsed,
                        "wallStartNs": begin,
                        "wallEndNs": end,
                        "processReadBytes": proc_bytes,
                        "nvmeSectorsRead": sectors,
                    }
                rows.append(row)
        actual_options = dict(g3._nixl_agent.get_backend_params("POSIX"))
    finally:
        runner.close()
summary = {}
for comparison in ("AA", "AB"):
    summary[comparison] = {}
    trials = [row for row in rows if row["comparison"] == comparison]
    for metric, index in [("deliverToSubmit", 1), ("deliverToCompletion", 2)]:
        for quantile, aggregate in [("p50", statistics.median), ("p95", nearest95)]:
            matched = [
                tuple(
                    aggregate([sample[index] for sample in row["arms"][arm]["samples"]])
                    for arm in ("stock", "other")
                )
                for row in trials
            ]
            changes = sorted(100 * (other / stock - 1) for stock, other in matched)
            summary[comparison][metric + "_" + quantile] = {
                "stockMedianNs": statistics.median(s for s, o in matched),
                "otherMedianNs": statistics.median(o for s, o in matched),
                "medianPairedPct": statistics.median(changes),
                "pairedRangePct": [changes[0], changes[-1]],
                "pairsFaster": sum(p < 0 for p in changes),
                "pairedPercentSorted": changes,
            }
    throughputs = [
        tuple(len(row["arms"][arm]["samples"]) * slot_bytes * 1e9 / row["arms"][arm]["verifiedElapsedNs"]
              for arm in ("stock", "other"))
        for row in trials
    ]
    summary[comparison]["verifiedBytesPerSecond"] = {
        "stockMedian": statistics.median(stock_bps for stock_bps, _ in throughputs),
        "otherMedian": statistics.median(other_bps for _, other_bps in throughputs),
        "medianPairedPct": statistics.median(100 * (other_bps / stock_bps - 1)
                                             for stock_bps, other_bps in throughputs),
    }
receipt = {
    "schemaVersion": 1,
    "kind": "kvcr-nvme-queue-depth",
    "stockRevision": base,
    "sourceSha256": {
        label: hashlib.sha256((path / file).read_bytes()).hexdigest()
        for label, path in [("stock", stock), ("candidate", candidate)]
    },
    "nixlVersion": importlib.metadata.version("nixl"),
    "python": platform.python_version(),
    "kernel": platform.release(),
    "storage": storage,
    "publicAPI": "KVCR.deliver to matching poll_completed return; exact bytes verified immediately outside timer",
    "backend": "POSIX",
    "backendOptions": actual_options,
    "oDirectConfirmed": True,
    "pollSleepSeconds": 0.00005,
    "probe": f"{pages} recovered keys; {args.pieces_per_delivery} distinct {page}-byte layers per delivery, 64 layers per key, three stripes",
    "slotOrder": args.slot_order,
    "slotSeed": args.slot_seed,
    "runnerSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "keys": pages,
    "layers": layers,
    "pageBytes": page,
    "stripes": stripes,
    "distinctFixtureBytes": num_slots * page,
    "bytesPerDelivery": slot_bytes,
    "piecesPerDelivery": args.pieces_per_delivery,
    "pairCount": args.pairs,
    "callsPerArm": layers * args.rounds,
    "queueDepth": args.queue_depth,
    "callerCpu": args.cpus[0],
    "workerCpuMask": args.cpus[1:],
    "wallStartNs": all_start,
    "wallEndNs": time.time_ns(),
    "sampleColumns": ["layer", "publicDeliverReturnNs", "publicCompletionNs", "slot", "issuedNs", "verifiedNs"],
    "summary": summary,
    "pairs": rows,
}
args.output.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(summary, indent=2))
