"""Exercise SGLang's pinned lookup and confirmation against a real KVCR SSD spill."""

from __future__ import annotations

import argparse
import ast
from collections import deque
from contextlib import closing
import ctypes
from dataclasses import dataclass
from enum import Enum
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

from .kvcr_g2_single_slot import git
from .kvcr_journal_bench import STOCK_REVISION

PINS = (
    ("b671a0a1e306e9da44313dccf36a458ccd304ded", "kvcr_direct_linker.py",
     "e81dd58e1c3b8fd7657dab55ee5aa2a9fdc6979de35278e1e3f4562de974c17b"),
    ("36161d7ed684de5fbbb534db4797cbe4701e24c8", "pr-head-36161d7.py",
     "0bedc55ad0a4878b33b0a4a6496a6bb7ee596b662a3367b8bb46352198db7b5d"),
)
RUNTIME_SHA = "d1905f9ae7706bdbdd552de8acbc0d0bfecec5764cb830b06f3bede027dd5c45"
LABELS = ("p:l0", "p:l1")


class PoolHitPolicy(Enum):
    ALL_PAGES = "all_pages"


def checked_ast(path, expected):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError(f"Unexpected source digest for {path.name}")
    return ast.parse(source, filename=str(path))


def source_methods(path, digest):
    tree = checked_ast(path, digest)
    linker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "KVCRDirectLinker")
    methods = {"_lookup", "_confirm_lookup", "_confirm_remote", "_discard_lookup", "_release_claims", "_progress"}
    linker.body = [node for node in linker.body if getattr(node, "name", None) in methods]
    linker.bases = []
    if {method.name for method in linker.body} != methods:
        raise ValueError("A required production adapter method is missing")
    code = [node for node in tree.body if getattr(node, "module", None) == "__future__"
            or getattr(node, "name", None) in {"_Confirm", "_Operation"}]
    window = next((ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "_DELIVERY_WINDOW" for target in node.targets)), None)
    if window is None:
        progress = next(node for node in linker.body if node.name == "_progress")
        [window] = [ast.literal_eval(node.comparators[0]) for node in ast.walk(progress)
                    if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "deliveries"]
    module = ModuleType(f"sglang_g3_fixture_{window}")
    sys.modules[module.__name__] = module
    module.__dict__.update(dataclass=dataclass, PoolHitPolicy=PoolHitPolicy, time=time, _REMOTE=object(),
                           _Batch=type("Batch", (), {}), _Offload=type("Offload", (), {}), _DELIVERY_WINDOW=window)
    exec(compile(ast.Module([*code, linker], type_ignores=[]), str(path), "exec"), module.__dict__)
    return module.KVCRDirectLinker, window


def rejects_g3_runtime_option(path):
    tree = checked_ast(path, RUNTIME_SHA)
    runtime = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "KVCRRuntime")
    scope = {}
    exec(compile(ast.Module([runtime], type_ignores=[]), str(path), "exec"), scope)
    try:
        scope["KVCRRuntime"](SimpleNamespace(namespace="dynolean-g3"), {"g3": {}}, rank=0)
    except ValueError as error:
        if str(error) == "Unknown KVCR options: ['g3']":
            return True
        raise
    return False


def process_read_bytes():
    return next(int(line.split()[1]) for line in Path("/proc/self/io").read_text().splitlines()
                if line.startswith("read_bytes:"))


def probe(linker_path, runtime_path, revision, digest, root):
    from kvcr import KVCR, KVCRBindings
    from kvcr.config import G3Options, KVCRBackendConfigs, KVCRConfig, LocalDramOptions
    from kvcr.policy import G3FIFOPolicy
    from kvcr.types import BlockKey, MemoryRef, RegionDescriptor

    linker, window = source_methods(linker_path, digest)
    unsupported = rejects_g3_runtime_option(runtime_path)
    page = os.sysconf("SC_PAGE_SIZE")
    owner = "dynolean-sglang-g3"
    payloads = [bytes([value]) * page for value in (19, 61, 83, 97)]
    keys = tuple(BlockKey(bytes([i])) for i in (1, 2, 3))
    spilled, hot, missing = keys

    def ref(label, index):
        return MemoryRef(end_point_name=owner, label=label, element_index=index)

    with (TemporaryDirectory(dir=root, prefix="sglang-g3-") as directory,
          mmap.mmap(-1, 2 * page) as local, mmap.mmap(-1, 5 * page) as host):
        host[:] = b"".join(payloads) + b"\xff" * page
        host_address = ctypes.addressof(ctypes.c_char.from_buffer(host))
        local_address = ctypes.addressof(ctypes.c_char.from_buffer(local))
        with closing(KVCR(
            KVCRConfig(nixl_agent_name=owner, pool_layouts=[("p", page)], nixl_listen_port=0),
            KVCRBindings(policy=G3FIFOPolicy(), key_adapter=SimpleNamespace(encode_to_router=lambda key: key[0])),
            KVCRBackendConfigs(framework_regions=[RegionDescriptor(addr=host_address, size=page, count=5, label="p:*")],
                               local_dram=LocalDramOptions([("p", local_address, 2 * page)]),
                               g3=G3Options(paths=(Path(directory) / "cache.data",), capacity_bytes_per_file=8 * page,
                                            backend="POSIX")),
        )) as api:
            g3 = api._core._g3
            direct = all(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT for fd in g3._direct_fds)

            def complete(handle, key):
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    for observed, result in api.poll_completed():
                        if observed != handle or set(result) != {key} or not result[key].success:
                            raise ValueError("Unexpected native KVCR operation result")
                        return
                    time.sleep(.00005)
                raise TimeoutError("Native KVCR operation did not complete")

            for start, key in ((0, spilled), (2, hot)):
                complete(api.deposit({key: [ref(label, start + i) for i, label in enumerate(LABELS)]}), key)

            def statuses(items):
                return [[status.value, tier.value if tier else None] for status, tier in api.query(items)]

            before = statuses(keys)
            fetches = []

            def fetch(items, *, request_id, expected_layout):
                fetches.append({"count": len(items), "labels": expected_layout})
                return api.fetch(items, request_id=request_id, expected_layout=expected_layout)

            adapter = linker()
            client = SimpleNamespace(query=api.query, fetch=fetch, release=api.release, poll_completed=api.poll_completed)
            adapter._runtime = SimpleNamespace(client=client, events=deque())
            adapter.layout = SimpleNamespace(encode_key=lambda key, _: key, _labels={"kv": [LABELS]})
            adapter._lookup_claims, adapter._request_scopes = {}, {"req": "fixture-scope"}
            adapter._operations, adapter._hazards = {}, set()
            adapter._batches, adapter._offloads = deque(), deque()
            adapter._shard = False
            prepared = (SimpleNamespace(name="kv", keys=(), hit_policy=PoolHitPolicy.ALL_PAGES),)
            hits = {name: adapter._lookup("req", (key,), prepared)
                    for name, key in zip(("spilled", "hot", "missing"), keys, strict=True)}

            start = process_read_bytes()
            complete(api.deliver({spilled: [ref(LABELS[1], 4)]}), spilled)
            delivery_bytes = process_read_bytes() - start
            exact = host[4 * page:] == payloads[1]
            after_sparse = statuses((spilled,))[0]
            # Bypass the observed lookup miss to isolate what stock confirmation would do.
            start = process_read_bytes()
            confirmed = adapter._confirm_lookup("req", (spilled,), prepared, 1)
            confirm_bytes = process_read_bytes() - start
            after_confirm = statuses((spilled,))[0]
            full_layout_exact = local[:] == b"".join(payloads[:2])
            adapter._discard_lookup("fixture-scope")
            record = api._core._block_record_map[spilled]
            drained = not (record.local_dram.claim_count or record.g3.claim_count or adapter._operations)
    return {"revision": revision, "linkerSha256": digest, "runtimeSha256": RUNTIME_SHA, "deliveryWindow": window,
            "rejectsG3Option": unsupported, "queryBefore": before, "lookup": hits, "readAfterSpill": after_sparse,
            "sparseReadBytes": delivery_bytes, "sparseBytesExact": exact, "forcedConfirm": confirmed,
            "confirmReadBytes": confirm_bytes, "confirmFetches": fetches, "confirmBytesExact": full_layout_exact,
            "queryAfterConfirm": after_confirm, "directIo": direct, "claimsDrained": drained, "pageBytes": page}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kvcr", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stock = args.kvcr.resolve(strict=True)
    if git(stock, "rev-parse", "HEAD") != STOCK_REVISION or git(stock, "status", "--porcelain", "--", "src"):
        raise ValueError("Expected the clean pinned KVCR source")
    sys.path.insert(0, str(stock / "src"))
    rows = [probe(args.sources / name, args.sources / f"runtime-{rev[:7]}.py", rev, digest, args.scratch)
            for rev, name, digest in PINS]
    args.output.write_text(json.dumps({"schemaVersion": 1, "kind": "kvcr-sglang-g3-reachability",
                                      "kvcrRevision": STOCK_REVISION, "backend": "POSIX", "destination": "DRAM",
                                      "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
