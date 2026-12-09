"""Compare KVCR POSIX reads on dense, striped, and one-slot disk layouts."""
import argparse
import ctypes
import fcntl
import hashlib
import importlib.metadata
import json
import mmap
import os
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("storage", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--case", choices=("dense", "striped", "fragmented", "single"), required=True)
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--trials", type=int, default=32)
parser.add_argument("--mixed", action="store_true")
parser.add_argument("--cpus", type=int, nargs=3)
args = parser.parse_args()
if args.cpus:
    os.sched_setaffinity(0, set(args.cpus[1:]))
source = args.source.resolve()
sys.path.insert(0, str(source / "src"))

from kvcr import KVCR, KVCRBindings
from kvcr.backends import local_disk
from kvcr.backends.local_disk import _G3Residency
from kvcr.config import G3Options, KVCRBackendConfigs, KVCRConfig, LocalDramOptions
from kvcr.runtime import progress
from kvcr.runtime.core import _BlockRecord
from kvcr.service.recovery_journal import install_recovery_records
from kvcr.types import BlockKey, CacheTier, MemoryRef, QueryStatus, RegionDescriptor

SOURCE_FILE = Path(local_disk.__file__).resolve()
assert SOURCE_FILE == source / "src/kvcr/backends/local_disk.py"
PAGE = mmap.PAGESIZE
KEYS = 4
PIECE_SLOTS = 1 if args.case == "single" else 64
PIECE_BYTES = PIECE_SLOTS * PAGE
STRIPES = 3 if args.case == "striped" else 1
SLOT_GAP = 2 if args.case == "fragmented" else 1
NAME = "g3-coalesce"
LAYOUT = ("large", "small")
KEY = tuple(BlockKey(bytes([index + 1])) for index in range(KEYS))
LOCAL_KEY = BlockKey(bytes([128]))

def address(area):
    return ctypes.addressof(ctypes.c_char.from_buffer(area))

def traffic():
    with open("/proc/self/io") as stream:
        return {key: int(value) for key, value in (line.split(":") for line in stream)}

def page_pattern(key, position):
    return struct.pack("<Q", 1 + (key << 20) + position) * (PAGE // 8)

def checked_wait(kvcr, handle):
    deadline = time.monotonic() + 10
    while (now := time.monotonic()) < deadline:
        results = dict(kvcr.poll_completed())
        if results:
            assert set(results) == {handle}, results
            assert all(entry.success for entry in results[handle].values()), results
            return results[handle]
        time.sleep(0.00002)
    raise RuntimeError(f"Handle {handle} did not complete before deadline {deadline}, now {now}")

def ranked_p95(samples):
    return sorted(samples)[(len(samples) * 95 + 99) // 100 - 1]

def slots_for_key(index):
    start = index * (PIECE_SLOTS + 1) * SLOT_GAP
    return tuple(start + position * SLOT_GAP for position in range(PIECE_SLOTS + 1))

with (
    tempfile.TemporaryDirectory(dir=args.storage) as storage,
    mmap.mmap(-1, (KEYS + 2) * PIECE_BYTES) as dst_large,
    mmap.mmap(-1, (KEYS + 2) * PAGE) as dst_small,
    mmap.mmap(-1, 2 * PIECE_BYTES) as g2_large,
    mmap.mmap(-1, 2 * PAGE) as g2_small,
):
    paths = tuple(Path(storage) / f"stripe-{stripe}" for stripe in range(STRIPES))
    create_agent = progress.nixl_agent

    def local_agent(name, config):
        config.enable_listen = False
        if not args.mixed:
            config.backends = []
        agent = create_agent(name, config)
        if not args.mixed:
            agent.get_agent_metadata = lambda: None
            agent.get_new_notifs = lambda: {}
        return agent

    with patch.object(progress, "nixl_agent", local_agent):
        runner = KVCR(
            KVCRConfig(
                nixl_agent_name=NAME,
                pool_layouts=[("large", PIECE_BYTES), ("small", PAGE)],
                nixl_listen_port=0,
            ),
            KVCRBindings(key_adapter=SimpleNamespace(encode_to_router=lambda key: int.from_bytes(key, "big"))),
            KVCRBackendConfigs(
                framework_regions=[
                    RegionDescriptor(addr=address(dst_large), size=PIECE_BYTES, label="large", count=KEYS + 2),
                    RegionDescriptor(addr=address(dst_small), size=PAGE, label="small", count=KEYS + 2),
                ],
                local_dram=LocalDramOptions([
                    ("large", address(g2_large), len(g2_large)),
                    ("small", address(g2_small), len(g2_small)),
                ], backend="UCX" if args.mixed else "POSIX"),
                g3=G3Options(
                    paths=paths,
                    capacity_bytes_per_file=((KEYS * (PIECE_SLOTS + 1) * SLOT_GAP + STRIPES - 1) // STRIPES) * PAGE,
                    backend="POSIX",
                ),
            ),
        )
    try:
        core = runner._core
        g3 = core._g3
        assert all(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT for fd in g3._direct_fds)
        if args.cpus:
            os.sched_setaffinity(0, {args.cpus[0]})
        records = {}
        for index, key in enumerate(KEY):
            slots = slots_for_key(index)
            records[key] = _BlockRecord(g3=_G3Residency(LAYOUT, slots))
            for position, slot in enumerate(slots):
                stripe = slot % STRIPES
                offset = slot // STRIPES * PAGE
                assert os.pwrite(g3._owner_fds[stripe], page_pattern(index, position), offset) == PAGE
        for owner in g3._owner_fds:
            os.fsync(owner)
        install_recovery_records(core, records)
        assert runner.query(KEY) == [(QueryStatus.FETCHABLE, CacheTier.G3)] * KEYS

        def mem(label, index):
            return MemoryRef(end_point_name=NAME, label=label, element_index=index)

        if args.mixed:
            dst_large[KEYS * PIECE_BYTES : (KEYS + 1) * PIECE_BYTES] = page_pattern(KEYS, 0) * PIECE_SLOTS
            dst_small[KEYS * PAGE : (KEYS + 1) * PAGE] = page_pattern(KEYS, 1)
            handle = runner.deposit({LOCAL_KEY: [mem("large", KEYS), mem("small", KEYS)]})
            assert set(checked_wait(runner, handle)) == {LOCAL_KEY}
            assert runner.query((LOCAL_KEY,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]

        # Reverse the desired piece order. Include a local key in the public join.
        requests = {key: [mem("small", index), mem("large", index)] for index, key in enumerate(KEY)}
        if args.mixed:
            requests[LOCAL_KEY] = [mem("small", KEYS), mem("large", KEYS)]
        expected_large = (
            b"".join(page_pattern(index, position) for index in range(KEYS) for position in range(PIECE_SLOTS))
            + (page_pattern(KEYS, 0) * PIECE_SLOTS if args.mixed else b"\xff" * PIECE_BYTES)
            + b"\xff" * PIECE_BYTES
        )
        expected_small = (
            b"".join(page_pattern(index, PIECE_SLOTS) for index in range(KEYS))
            + (page_pattern(KEYS, 1) if args.mixed else b"\xff" * PAGE)
            + b"\xff" * PAGE
        )

        def deliver():
            dst_large[:] = b"\xff" * len(dst_large)
            dst_small[:] = b"\xff" * len(dst_small)
            start = time.perf_counter_ns()
            handle = runner.deliver(requests)
            assert set(checked_wait(runner, handle)) == requests.keys()
            elapsed = time.perf_counter_ns() - start
            assert dst_large[:] == expected_large
            assert dst_small[:] == expected_small
            assert all(records[key].g3.claim_count == 0 for key in KEY)
            if args.mixed:
                assert core._block_record_map[LOCAL_KEY].local_dram.claim_count == 0
            return elapsed

        deliver()
        rounds = []
        physical_read_bytes = KEYS * (PIECE_SLOTS + 1) * PAGE
        for _ in range(args.rounds):
            before = traffic()
            times = [deliver() for _ in range(args.trials)]
            after = traffic()
            assert after["read_bytes"] - before["read_bytes"] == physical_read_bytes * len(times), (before, after, physical_read_bytes * len(times))
            rounds.append(
                {
                    "timesNs": times,
                    "p50Ns": statistics.median(times),
                    "p95Ns": ranked_p95(times),
                    "physicalReadBytes": after["read_bytes"] - before["read_bytes"],
                }
            )

        captured = []
        agent = core._progress.nixl_agent
        original = agent.initialize_xfer
        destinations = {
            "large": (address(dst_large), len(dst_large)),
            "small": (address(dst_small), len(dst_small)),
            "large_g2": (address(g2_large), len(g2_large)),
            "small_g2": (address(g2_small), len(g2_small)),
        }
        def initialize(operation, local, remote, remote_agent, *more, **options):
            if operation == "READ":
                memory_segments = [local[index] for index in range(local.descCount())]
                file_segments = [remote[index] for index in range(remote.descCount())]
                row = []
                for (addr, span, _), (file_offset, file_span, fd) in zip(memory_segments, file_segments, strict=True):
                    assert span == file_span
                    region, base = next(
                        (label, base) for label, (base, size) in destinations.items()
                        if base <= addr and addr + span <= base + size
                    )
                    row.append([g3._direct_fds.index(fd), file_offset, region, addr - base, span])
                captured.append(row)
            return original(operation, local, remote, remote_agent, *more, **options)

        with patch.object(agent, "initialize_xfer", side_effect=initialize):
            deliver()
        assert len(captured) == 1, captured
        native_pairs = captured.pop()
        with patch.object(agent, "initialize_xfer", side_effect=initialize):
            handle = runner.fetch(KEY[:1], expected_layout=list(LAYOUT))
            fetched = checked_wait(runner, handle)
        assert len(captured) == 1, captured
        native_fill_pairs = captured.pop()
        assert fetched[KEY[0]].release_handle is not None
        fill_index = int(args.mixed)
        assert g2_large[fill_index * PIECE_BYTES : (fill_index + 1) * PIECE_BYTES] == expected_large[:PIECE_BYTES]
        assert g2_small[fill_index * PAGE : (fill_index + 1) * PAGE] == expected_small[:PAGE]
        assert runner.release((fetched[KEY[0]].release_handle,)) == [(fetched[KEY[0]].release_handle, True)]
        assert all(records[key].g3.claim_count == 0 for key in KEY)
        assert runner.query(KEY[:1]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]

        args.output.write_text(json.dumps({
            "sourceSha256": hashlib.sha256(SOURCE_FILE.read_bytes()).hexdigest(),
            "nixlVersion": importlib.metadata.version("nixl"),
            "backend": g3._config.backend,
            "case": args.case,
            "physicalReadBytesPerTrial": physical_read_bytes,
            "slotBytes": PAGE,
            "slotsPerLargePiece": PIECE_SLOTS,
            "localKeys": int(args.mixed),
            "nixlMetadataListener": False,
            "localCopyBackend": "UCX" if args.mixed else None,
            "diskKeys": KEYS,
            "fileCount": STRIPES,
            "allocationStrideSlots": SLOT_GAP,
            "expectedLargeSha256": hashlib.sha256(expected_large).hexdigest(),
            "expectedSmallSha256": hashlib.sha256(expected_small).hexdigest(),
            "nativePairs": native_pairs,
            "nativeFillPairs": native_fill_pairs,
            "rounds": rounds,
        }, indent=2) + "\n")
    finally:
        runner.close()
