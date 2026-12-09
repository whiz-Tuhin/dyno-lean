"""Replay HiCache's native source decisions with a real KVCR POSIX spill."""

import argparse
import ast
from contextlib import closing, contextmanager
import ctypes
from enum import StrEnum
import json
import mmap
import os
from pathlib import Path
import sys
import tempfile
from threading import RLock
import time
from types import SimpleNamespace
import uuid
from unittest.mock import patch

from .generated_kvcr_journal import sha256, write_json
from .kvcr_sglang_g3_reachability import process_read_bytes

STORE = Path("python/sglang/srt/mem_cache/storage/kvcr/kvcr_store.py")


class PoolName(StrEnum):
    KV = "kv"
    SWA = "swa"


class PoolHitPolicy(StrEnum):
    ALL_PAGES = "all_pages"
    TRAILING_PAGES = "trailing_pages"


def transfer(name, trailing=0):
    return SimpleNamespace(name=name, keys=tuple(range(trailing)),
                           hit_policy=PoolHitPolicy.TRAILING_PAGES if trailing else PoolHitPolicy.ALL_PAGES)


def store(checkout):
    store_path = checkout / STORE
    layout_path = store_path.with_name("host_layout.py")
    store_class = next(n for n in ast.parse(store_path.read_bytes()).body
                       if isinstance(n, ast.ClassDef) and n.name == "KVCRStore")
    names = {"batch_exists_v2", "_hint", "_deliver"}
    store_class.body = [n for n in store_class.body if getattr(n, "name", None) in names]
    store_class.bases = []
    if {method.name for method in store_class.body} != names:
        raise ValueError("Pinned HiCache adapter methods are unavailable")
    boundaries = next(n for n in ast.parse(layout_path.read_bytes()).body
                      if getattr(n, "name", None) == "resume_boundaries")
    scope = {"contextmanager": contextmanager, "uuid": uuid, "PoolName": PoolName,
             "PoolHitPolicy": PoolHitPolicy, "PoolTransfer": transfer,
             "PoolTransferResult": lambda max_pages, pools, valid: valid}
    exec(compile(ast.Module([boundaries, store_class], type_ignores=[]), str(store_path), "exec"), scope)
    return scope["KVCRStore"]()


def run(stock, candidate, scratch):
    from _kvcr_test_utils import _router_hint
    from kvcr import KVCR, KVCRBindings
    from kvcr.config import G3Options, KVCRBackendConfigs, KVCRConfig, LocalDramOptions, RemoteFWDramOptions
    from kvcr.policy import G3FIFOPolicy
    from kvcr.types import BlockKey, MemoryRef, RegionDescriptor

    page = os.sysconf("SC_PAGE_SIZE")
    wide = 4 * page
    name = "dyno-lean-hicache"

    def key(index, pool):
        return BlockKey(bytes([index]) + pool.encode())

    def ref(pool, index):
        return MemoryRef(end_point_name=name, label=pool, element_index=index)

    def address(area):
        return ctypes.addressof(ctypes.c_char.from_buffer(area))

    with (tempfile.TemporaryDirectory(dir=scratch) as directory,
          mmap.mmap(-1, 6 * wide) as full, mmap.mmap(-1, 6 * page) as state,
          mmap.mmap(-1, 3 * wide) as full_g2, mmap.mmap(-1, page) as state_g2):
        full[:] = b"".join(bytes([i]) * wide for i in range(11, 17))
        state[:] = b"".join(bytes([i]) * page for i in range(21, 27))
        with closing(KVCR(
            KVCRConfig(nixl_agent_name=name, pool_layouts=[("kv", wide), ("swa", page)], nixl_listen_port=0),
            KVCRBindings(policy=G3FIFOPolicy(), key_adapter=SimpleNamespace(encode_to_router=lambda k: k[0])),
            KVCRBackendConfigs(
                framework_regions=[RegionDescriptor(addr=address(full), size=wide, count=6, label="kv"),
                                   RegionDescriptor(addr=address(state), size=page, count=6, label="swa")],
                local_dram=LocalDramOptions([("kv", address(full_g2), 3 * wide), ("swa", address(state_g2), page)]),
                g3=G3Options(paths=(Path(directory) / "disk",), capacity_bytes_per_file=64 * page, backend="POSIX"),
                remote_fw_dram=RemoteFWDramOptions(eager_ctrl_connect=False, opportunistic_query=False),
            ),
        )) as client:
            def wait(handle):
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    records = dict(client.poll_completed())
                    if handle in records:
                        result = records[handle]
                        if not all(item.success for item in result.values()):
                            raise ValueError("A native transfer failed")
                        return result
                    time.sleep(.0001)
                raise TimeoutError("Native KVCR operation failed to complete")

            def deposit(pool, count):
                for index in range(1, count + 1):
                    wait(client.deposit({key(index, pool): [ref(pool, index - 1)]}))

            deposit("kv", 3)
            deposit("swa", 2)
            adapters = {arm: store(path) for arm, path in (("stock", stock), ("candidate", candidate))}
            for adapter in adapters.values():
                adapter._layouts, adapter._lock = {"kv": None, "swa": None}, RLock()
                adapter._runner, adapter._start, adapter._key = client, lambda: None, key
                adapter._shared, adapter._writer_endpoint, adapter._wait = False, None, wait
                adapter._router_hint = lambda hint, pages, offset=None: hint

            observations = {}
            for label, ordered, window, remote in (
                ("diskThenDram", [1, 2], 2, None),
                ("missingCheckpoint", [1, 3, 2], 1, None),
                ("peerHintOnly", [1, 3, 2], 1, _router_hint("tcp://127.0.0.1:1", (3,))),
            ):
                storage_keys = [key(i, "swa") for i in ordered]
                with adapters["candidate"]._hint(remote) as request_id:
                    locations = [[status.name, tier.name if tier else None]
                                 for status, tier in client.query(storage_keys, request_id=request_id)]
                observations[label] = {"tiers": locations, **{
                    arm: adapter.batch_exists_v2(ordered, [transfer("swa", window)], extra_info=remote)
                    for arm, adapter in adapters.items()}}

            wait(client.deposit({key(4, "kv"): [ref("kv", 3)]}))
            keys = [key(1, "kv"), key(1, "swa")]
            if any(tier.name != "G3" for _, tier in client.query(keys)):
                raise ValueError("Did not exercise disk for both unequal host pools")
            agent = client._core._progress.nixl_agent
            initialize = agent.initialize_xfer
            submissions = []

            def capture(operation, src, dst, *more, **options):
                if operation == "READ":
                    submissions.append({"memoryPieces": src.descCount(), "filePieces": dst.descCount()})
                return initialize(operation, src, dst, *more, **options)

            start = process_read_bytes()
            with patch.object(agent, "initialize_xfer", side_effect=capture):
                result = adapters["candidate"]._deliver(
                    {keys[0]: [ref("kv", 5)], keys[1]: [ref("swa", 5)]}, dict.fromkeys(keys, 1), set(), None)
            read_bytes = process_read_bytes() - start
            exact = (set(result) == set(keys) and full[5 * wide:] == bytes([11]) * wide
                     and state[5 * page:] == bytes([21]) * page)
            drained = all(client._core._block_record_map[k].g3.claim_count == 0 for k in keys)
    return {"kind": "kvcr-hicache-g3-checkpoints", "schemaVersion": 1, "cases": observations,
            "readBytes": read_bytes, "pageBytes": page, "exactDestination": exact, "claimsDrained": drained,
            "nativeSubmissions": submissions,
            "sources": {"stock": sha256(stock / STORE), "candidate": sha256(candidate / STORE)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("kvcr", "stock", "candidate", "scratch", "output"):
        parser.add_argument(option, type=Path)
    args = parser.parse_args()
    checkout = args.kvcr.resolve(strict=True)
    sys.path[:0] = [str(checkout / "src"), str(checkout / "tests/unit")]
    receipt = run(args.stock, args.candidate, args.scratch)
    write_json(args.output, {**receipt, "kvcrDiskSource": sha256(checkout / "src/kvcr/backends/local_disk.py")})
