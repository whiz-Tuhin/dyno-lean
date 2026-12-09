"""Replay a real NIXL Linux AIO short read through KVCR deliver or fetch."""

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import mmap
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkout", type=Path)
parser.add_argument("storage", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--expect", required=True, choices=("stock", "candidate"))
parser.add_argument("--operation", required=True, choices=("deliver", "fetch"))
parser.add_argument("--mixed", action="store_true", help="Include native UCX local G2 delivery")
parser.add_argument("--hold-release", action="store_true", help="Inject retry of a native release")
args = parser.parse_args()
if args.hold_release and (args.mixed or args.expect != "candidate" or args.operation != "deliver"):
    parser.error("hold-release requires the candidate disk-only delivery")
if args.mixed and args.operation != "deliver":
    parser.error("mixed fixture needs a public joined deliver")
checkout = args.checkout.resolve()
sys.path.insert(0, str(checkout / "src"))

from kvcr import KVCR, KVCRBindings
from kvcr.backends import local_disk
from kvcr.backends.local_disk import _G3Residency
from kvcr.config import G3Options, KVCRBackendConfigs, KVCRConfig, LocalDramOptions
from kvcr.runtime import progress
from kvcr.runtime.core import _BlockRecord
from kvcr.service.recovery_journal import install_recovery_records
from kvcr.types import BlockKey, CacheTier, MemoryRef, QueryStatus, RegionDescriptor

PAGE = mmap.PAGESIZE
BLOCK_PAGES = 64
SHORT_PAGES = 12
WIDTH = BLOCK_PAGES * PAGE
NAME = "kvcr-posix-short-read"
DAMAGED = BlockKey(b"\x01")
LOCAL = BlockKey(b"\x02")
SOURCE_FILE = Path(local_disk.__file__).resolve()
assert SOURCE_FILE == checkout / "src/kvcr/backends/local_disk.py"
if args.mixed and (os.environ.get("UCX_TLS"), os.environ.get("UCX_NET_DEVICES")) != ("self,tcp", "lo"):
    raise ValueError("mixed fixture requires loopback-only UCX")

def mapping(length):
    # Stock's close refuses to deregister after the fault. Keep the mapped
    # buffers live to process exit in that arm.
    return mmap.mmap(-1, length)

def address(area):
    return ctypes.addressof(ctypes.c_char.from_buffer(area))

def pattern(page):
    return struct.pack("<Q", 1 + page) * (PAGE // 8)

def successful(runner, handle):
    until = time.monotonic() + 4
    while time.monotonic() < until:
        done = dict(runner.poll_completed())
        if done:
            assert set(done) == {handle}, done
            assert all(entry.success for entry in done[handle].values()), done
            return done[handle]
        time.sleep(.0001)
    raise RuntimeError("healthy request did not finish")

def mem(index):
    return MemoryRef(end_point_name=NAME, label="large", element_index=index)

def digest(contents):
    return hashlib.sha256(contents).hexdigest()

large = mapping(WIDTH * 3)
small = mapping(PAGE)
local_large = mapping(WIDTH * (2 if args.mixed else 1))
local_small = mapping(PAGE)
full_bytes = b"".join(pattern(slot) for slot in range(BLOCK_PAGES))
short_bytes = full_bytes[:SHORT_PAGES * PAGE] + b"?" * ((BLOCK_PAGES - SHORT_PAGES) * PAGE)
warm_bytes = b"L" * WIDTH
large[:] = b"?" * len(large)
local_large[:] = b"?" * len(local_large)
resilience = []
file_events = []
first_failed_completion_ns = None
result = {
    "variant": args.expect,
    "operation": args.operation,
    "mixed": args.mixed,
    "kvcrRevision": subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip(),
    "nixlVersion": importlib.metadata.version("nixl"),
    "nixlCu13Version": importlib.metadata.version("nixl-cu13"),
    "diskSourceSha256": digest(SOURCE_FILE.read_bytes()),
    "progressSourceSha256": digest(Path(progress.__file__).read_bytes()),
    "pageBytes": PAGE,
    "requestedPages": BLOCK_PAGES,
    "filePagesAfterTruncate": SHORT_PAGES,
    "operationTimeoutMs": 100,
    "abandonTimeoutMs": 300,
    "closeCleanupTimeoutMs": 400,
}
original_agent = progress.nixl_agent

def configure_local_agent(name, config):
    config.enable_listen = False
    if not args.mixed:
        config.backends = []
    agent = original_agent(name, config)
    if not args.mixed:
        agent.get_agent_metadata = lambda: None
        agent.get_new_notifs = lambda: {}
    return agent

with tempfile.TemporaryDirectory(dir=args.storage) as scratch:
    path = Path(scratch) / "g3.data"
    with patch.object(progress, "nixl_agent", configure_local_agent):
        runner = KVCR(
            KVCRConfig(
                nixl_agent_name=NAME,
                pool_layouts=[("large", WIDTH), ("small", PAGE)],
                nixl_listen_port=0,
                operation_timeout_ms=100,
                abandon_timeout_ms=300,
            ),
            KVCRBindings(
                key_adapter=SimpleNamespace(encode_to_router=lambda key: int.from_bytes(key, "big")),
                on_resilience_event=lambda error: resilience.append(error.state),
            ),
            KVCRBackendConfigs(
                framework_regions=[RegionDescriptor(addr=address(large), size=WIDTH, label="large", count=3)],
                local_dram=LocalDramOptions(
                    [("large", address(local_large), len(local_large)),
                     ("small", address(local_small), len(local_small))],
                    backend="UCX" if args.mixed else "POSIX",
                ),
                g3=G3Options(paths=(path,), capacity_bytes_per_file=WIDTH * 2, backend="POSIX"),
            ),
        )

    try:
        core = runner._core
        g3 = core._g3
        agent = core._progress.nixl_agent
        plugin = set()
        with open("/proc/self/maps") as mappings:
            for line in mappings:
                if "libplugin_POSIX" in line:
                    plugin.add(Path(line.split()[-1]))
        assert len(plugin) == 1, plugin
        result["posixPluginSha256"] = digest(plugin.pop().read_bytes())
        result["posixOptions"] = agent.get_backend_params("POSIX")
        assert result["posixOptions"]["use_aio"] == "true"
        fd = g3._owner_fds[0]
        assert os.pwrite(fd, full_bytes, 0) == len(full_bytes)
        os.fsync(fd)
        disk = _G3Residency(("large",), tuple(range(BLOCK_PAGES)))
        install_recovery_records(core, {DAMAGED: _BlockRecord(g3=disk)})
        assert runner.query((DAMAGED,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
        assert DAMAGED in successful(runner, runner.deliver({DAMAGED: [mem(0)]}))
        assert large[:WIDTH] == full_bytes

        if args.mixed:
            large[WIDTH : 2 * WIDTH] = warm_bytes
            assert LOCAL in successful(runner, runner.deposit({LOCAL: [mem(1)]}))
            assert runner.query((LOCAL,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]

        original_initialize = agent.initialize_xfer
        original_transfer = agent.transfer
        original_check = agent.check_xfer_state
        original_release = agent.release_xfer_handle
        read_handles = {}
        check_errors = set()
        allow_release = threading.Event()
        held_release = threading.Event()
        if not args.hold_release:
            allow_release.set()

        def initialize(operation, local, remote, remote_agent, *more, **options):
            result = original_initialize(operation, local, remote, remote_agent, *more, **options)
            if operation == "READ":
                read_handles[id(result)] = len(read_handles) + 1
                file_events.append(["initialized", read_handles[id(result)], remote.descCount()])
            return result

        def transfer(handle, *more, **options):
            result = original_transfer(handle, *more, **options)
            if id(handle) in read_handles:
                file_events.append(["posted", read_handles[id(handle)], result])
            return result

        def check(handle):
            try:
                return original_check(handle)
            except Exception as error:
                label = (id(handle), type(error).__name__)
                if id(handle) in read_handles and label not in check_errors:
                    check_errors.add(label)
                    file_events.append(["native-error", read_handles[id(handle)], label[1]])
                raise

        def release(handle):
            if not allow_release.is_set() and id(handle) in read_handles:
                if not held_release.is_set():
                    file_events.append(["release-returned-false", read_handles[id(handle)]])
                    held_release.set()
                return False
            result = original_release(handle)
            if id(handle) in read_handles:
                file_events.append(["released", read_handles[id(handle)], result is not False])
            return result

        os.ftruncate(fd, SHORT_PAGES * PAGE)
        large[:WIDTH] = b"?" * WIDTH
        large[2 * WIDTH :] = b"?" * WIDTH
        observed = []
        with (
            patch.object(agent, "initialize_xfer", side_effect=initialize),
            patch.object(agent, "transfer", side_effect=transfer),
            patch.object(agent, "check_xfer_state", side_effect=check),
            patch.object(agent, "release_xfer_handle", side_effect=release),
        ):
            start_ns = time.monotonic_ns()
            if args.operation == "deliver":
                request = {DAMAGED: [mem(0)]}
                if args.mixed:
                    request[LOCAL] = [mem(2)]
                handle = runner.deliver(request)
                inspect_destination = lambda: large[:WIDTH]
            else:
                handle = runner.fetch((DAMAGED,), expected_layout=["large"])
                inspect_destination = lambda: local_large[:WIDTH]

            # Wait up to the abandonment deadline. A successful release and
            # public failure together make the destination eligible for reuse.
            deadline = time.monotonic() + .65
            while time.monotonic() < deadline:
                batch = dict(runner.poll_completed())
                if held_release.is_set() and not allow_release.is_set():
                    assert not batch and not resilience
                    assert disk.claim_count == len(g3._active) == len(core._progress._active_transfers) == 1
                    result["beforeSuccessfulRelease"] = {
                        "diskClaims": disk.claim_count,
                        "diskOperations": len(g3._active),
                        "nativeHandles": len(core._progress._active_transfers),
                        "publicCompletions": len(batch),
                    }
                    allow_release.set()
                if batch:
                    assert set(batch) == {handle}, batch
                    first_failed_completion_ns = time.monotonic_ns() - start_ns
                    observed.append(batch[handle])
                    if not g3._active:
                        break
                time.sleep(.0001)

            assert len(observed) == 1, observed
            observed = observed[0]
            expected_keys = {DAMAGED, LOCAL} if args.mixed else {DAMAGED}
            assert set(observed) == expected_keys
            assert not observed[DAMAGED].success
            if args.mixed:
                assert observed[LOCAL].success
                assert large[2 * WIDTH :] == warm_bytes
            assert isinstance(first_failed_completion_ns, int)
            assert ["initialized", 1, BLOCK_PAGES] in file_events
            assert ["posted", 1, "PROC"] in file_events
            assert ["native-error", 1, "nixlBackendError"] in file_events
            result.update(
                failedCompletions=1,
                failureLatencyNs=first_failed_completion_ns,
                claimsAfterFailure=disk.claim_count,
                diskOpsAfterFailure=len(g3._active),
                liveNativeHandlesAfterFailure=len(core._progress._active_transfers),
                resilienceEvents=list(resilience),
                mixedLocalBytesVerified=args.mixed,
                failedPublicEntry=observed[DAMAGED].status.name,
                expectedShortDigest=digest(short_bytes),
                exactShortBytes=(inspect_destination() == short_bytes),
                untouchedShortTail=(inspect_destination()[SHORT_PAGES * PAGE :] == short_bytes[SHORT_PAGES * PAGE :]),
                originalSuccessDigest=digest(full_bytes),
                nativeFileEvents=list(file_events),
                destinationReused=False,
            )
            assert result["untouchedShortTail"]
            assert runner.query((DAMAGED,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]

        if args.expect == "candidate":
            if args.hold_release:
                assert result["beforeSuccessfulRelease"]["nativeHandles"] == 1
            assert ["released", 1, True] in file_events
            assert disk.claim_count == len(g3._active) == len(core._progress._active_transfers) == 0
            assert resilience == [], resilience
            assert not any(runner.poll_completed()), "unexpected repeated completion"
            assert first_failed_completion_ns < 100_000_000
            # The old native operation may never write this location again,
            # even after another successful transfer progresses the backend.
            os.ftruncate(fd, WIDTH * 2)
            restored_bytes = b"".join(pattern(slot + BLOCK_PAGES) for slot in range(BLOCK_PAGES))
            assert os.pwrite(fd, restored_bytes, 0) == len(restored_bytes)
            os.fsync(fd)
            if args.operation == "deliver":
                large[:WIDTH] = b"R" * WIDTH
                assert DAMAGED in successful(runner, runner.deliver({DAMAGED: [mem(0)]}))
                assert large[:WIDTH] == restored_bytes
            else:
                local_large[:WIDTH] = b"R" * WIDTH
                entry = successful(runner, runner.fetch((DAMAGED,), expected_layout=["large"]))[DAMAGED]
                assert entry.release_handle is not None
                assert entry.descriptors[0].element_index == 0
                assert local_large[:WIDTH] == restored_bytes
                assert runner.release((entry.release_handle,)) == [(entry.release_handle, True)]
            time.sleep(.05)
            assert inspect_destination() == restored_bytes
            assert runner.poll_completed() == []
            result.update(destinationReused=True, restoredDigest=digest(restored_bytes))
        else:
            assert ["released", 1, True] not in file_events
            assert disk.claim_count == len(g3._active) == len(core._progress._active_transfers) == 1
            assert resilience == (["uncertain"] if args.operation == "deliver" else [])
    finally:
        with patch.object(progress, "_OP_CLEANUP_TIMEOUT_SECONDS", .4):
            try:
                runner.close()
            except RuntimeError as error:
                result["closeOutcome"] = str(error)
            else:
                result["closeOutcome"] = "clean"
                result["handleCountAfterClose"] = len(core._progress._active_transfers)
                assert core.is_quiescent()
    if args.expect == "candidate":
        assert result["closeOutcome"] == "clean"
        assert result["handleCountAfterClose"] == 0
        for area in (large, small, local_large, local_small):
            area.close()
    else:
        assert "cannot close NIXL with active transfers" in result["closeOutcome"]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
