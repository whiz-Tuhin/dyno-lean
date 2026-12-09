"""Drive pinned vLLM lookup and load methods through real KVCR POSIX and UCX."""

import argparse
import ast
from contextlib import ExitStack, closing
import ctypes
from enum import Enum
from inspect import signature
import mmap
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

from .generated_kvcr_journal import sha256, write_json
from .kvcr_sglang_g3_reachability import process_read_bytes

MANAGER = "vllm/v1/kv_offload/tiering/kvcr/manager.py"


class LookupResult(Enum):
    HIT = "hit"
    MISS = "miss"
    RETRY = "retry"


def manager(path, kvcr_api, query_status):
    owner = next(node for node in ast.parse(path.read_bytes()).body
                 if isinstance(node, ast.ClassDef) and node.name == "KVCRSecondaryTierManager")
    owner.bases = []
    owner.body = [node for node in owner.body if getattr(node, "name", None) in {"__init__", "lookup", "submit_load"}]
    for node in owner.body:
        node.decorator_list = []
    init = next(node for node in owner.body if node.name == "__init__")
    # The switch is validated before creating controls or registering memory.
    end = next(index for index, stmt in enumerate(init.body)
               if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
               and getattr(stmt.value.func, "attr", "") == "__init__")
    init.body = init.body[:end]
    scope = {"signature": signature, "KVCR": kvcr_api, "QueryStatus": query_status, "LookupResult": LookupResult,
             "OffloadAccessMode": SimpleNamespace(READWRITE="readwrite")}
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module([future, owner], type_ignores=[])),
                 str(path), "exec"), scope)
    return scope["KVCRSecondaryTierManager"]


def run(vllm, kvcr, scratch, *, unadvertised_spill=False):
    from _kvcr_test_utils import _router_hint, free_port
    from kvcr import KVCR, KVCRBindings, ZmqPeerControlChannel
    from kvcr.config import G3Options, KVCRBackendConfigs, KVCRConfig, LocalDramOptions, RemoteFWDramOptions
    from kvcr.policy import G3FIFOPolicy
    from kvcr.types import BlockKey, CacheTier, MemoryRef, QueryStatus, RegionDescriptor

    manager_type = manager(vllm / MANAGER, KVCR, QueryStatus)
    constructor_checks = []
    for flag in ("false", 0):
        try:
            manager_type(None, None, "", allow_g3_reads=flag)
        except ValueError as error:
            constructor_checks.append(str(error))
    unsupported = manager(vllm / MANAGER, SimpleNamespace(query=lambda: None, deliver=lambda: None), QueryStatus)
    try:
        unsupported(None, None, "", allow_g3_reads=False)
    except ValueError as error:
        constructor_checks.append(str(error))

    page = os.sysconf("SC_PAGE_SIZE")
    first, second = BlockKey(b"\x01"), BlockKey(b"\x02")
    read_slot = 2
    adapter = SimpleNamespace(encode_to_router=lambda key: key[0], decode_from_framework=lambda key: key)

    def address(area):
        return ctypes.addressof(ctypes.c_char.from_buffer(area))

    with (tempfile.TemporaryDirectory(dir=scratch) as directory,
          mmap.mmap(-1, 3 * page) as target_host, mmap.mmap(-1, page) as source_host,
          mmap.mmap(-1, page) as target_local, mmap.mmap(-1, page) as source_local,
          ExitStack() as stack):
        source_host[:] = b"p" * page
        sentinel = b"?" * page
        target_host[:] = b"d" * page + b"s" * page + sentinel

        def create(name, framework, local, disk=None):
            channel = ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1")
            config = KVCRConfig(nixl_agent_name=name, pool_layouts=[("", page)], nixl_listen_port=0)
            bindings = KVCRBindings(key_adapter=adapter, framework_control=channel,
                                    policy=G3FIFOPolicy() if disk else None)
            backends = KVCRBackendConfigs(
                framework_regions=[RegionDescriptor(addr=address(framework), size=page, count=len(framework)//page)],
                local_dram=LocalDramOptions([("", address(local), page)]), g3=disk,
                remote_fw_dram=RemoteFWDramOptions(eager_ctrl_connect=False, opportunistic_query=False),
            )
            return stack.enter_context(closing(KVCR(config, bindings, backends))), channel.endpoint

        source, endpoint = create("kvcr-policy-peer", source_host, source_local)
        target, _ = create("kvcr-policy-target", target_host, target_local,
                           G3Options(paths=(Path(directory)/"disk",), capacity_bytes_per_file=8*page, backend="POSIX"))

        def ref(owner, slot):
            return MemoryRef(end_point_name=owner.config.nixl_agent_name, label="", element_index=slot)

        def wait(owner, handle):
            deadline = time.monotonic() + 8
            other = source if owner is target else target
            while time.monotonic() < deadline:
                results = dict(owner.poll_completed())
                list(other.poll_completed())
                if handle in results:
                    return results[handle]
                time.sleep(.0001)
            raise TimeoutError("Native transfer did not complete")

        def deposit(owner, key, slot):
            result = wait(owner, owner.deposit({key: [ref(owner, slot)]}))
            if not result[key].success:
                raise ValueError("Native fixture deposit failed")

        def adapter_from(allow_g3):
            item = manager_type(None, None, "", allow_g3_reads=allow_g3)
            item._key_adapter, item._kvcr, item._jobs_by_op = adapter, target, {}
            item._make_descriptor = lambda slot: ref(target, slot)
            return item

        default, veto = adapter_from(True), adapter_from(False)
        deposit(source, first, 0)
        deposit(target, first, 0)
        observed = []

        def load(label, worker, req_id, lookup):
            target_host[read_slot*page:] = sentinel
            job = SimpleNamespace(keys=[first], chunk_ids=SimpleNamespace(tolist=lambda: [read_slot]),
                                  req_context=SimpleNamespace(req_id=req_id))
            before = process_read_bytes()
            agent = target._core._progress.nixl_agent
            remote = target._core._remote_fw_dram
            with (patch.object(agent, "initialize_xfer", wraps=agent.initialize_xfer) as native,
                  patch.object(remote, "deliver", wraps=remote.deliver) as peers):
                worker.submit_load(job)
                [handle] = worker._jobs_by_op
                result = wait(target, handle)[first]
            worker._jobs_by_op.pop(handle)
            written = target_host[read_slot*page:]
            observed.append({"case": label, "lookup": lookup.value,
                             "success": result.success, "diskBytes": process_read_bytes() - before,
                             "posixReadDescriptors": sum(call.args[2].descCount() for call in native.call_args_list
                                                         if call.args[0] == "READ"),
                             "peerDeliveryCalls": peers.call_count,
                             "destination": {"d": "disk", "p": "peer", "?": "sentinel"}.get(chr(written[0])),
                             "uniformDestination": len(written) == page and written == written[:1]*page})

        if unadvertised_spill:
            target.submit_hint(_router_hint(endpoint, (second[0],)), "eviction-race")
            if target._core._remote_fw_dram.query(first, "eviction-race"):
                raise ValueError("The other key's hint made this key eligible before the race")
        before_spill = veto.lookup(first, SimpleNamespace(req_id="eviction-race"))
        deposit(target, second, 1)
        if target.query((first,))[0][1] is not CacheTier.G3:
            raise ValueError("Expected the admitted key to spill before delivery")
        load("g2HitThenSpill", veto, "eviction-race", before_spill)
        load("defaultDisk", default, "disk", default.lookup(first, SimpleNamespace(req_id="disk")))
        disk_only = veto.lookup(first, SimpleNamespace(req_id="disk-only"))

        for case in ("eligiblePeer", "expiredPeer"):
            target.submit_hint(_router_hint(endpoint, (first[0],)), case)
            decision = veto.lookup(first, SimpleNamespace(req_id=case))
            if case == "expiredPeer":
                target._core._remote_fw_dram._fail_request_hint(case)
            load(case, veto, case, decision)
            target.discard_hint(case)
        claims_drained = target._core._block_record_map[first].g3.claim_count == 0

    return {"kind": "kvcr-vllm-g3-read-policy", "schemaVersion": 1, "pageBytes": page,
            "unadvertisedSpill": unadvertised_spill,
            "constructorChecks": constructor_checks, "diskOnlyLookup": disk_only.value,
            "claimsDrained": claims_drained, "scenarios": observed,
            "sources": {"vllmAdapter": sha256(vllm / MANAGER), "kvcrApi": sha256(kvcr / "src/kvcr/api.py"),
                        "kvcrCore": sha256(kvcr / "src/kvcr/runtime/core.py")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vllm", "kvcr", "scratch", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--unadvertised-spill", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [str(args.kvcr.resolve() / "src"), str(args.kvcr.resolve() / "tests/unit")]
    write_json(args.output, run(args.vllm, args.kvcr, args.scratch, unadvertised_spill=args.unadvertised_spill))
