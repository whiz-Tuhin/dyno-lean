"""Run the staged GLM pool and mover with byte-addressed CPU transport stand-ins."""

import argparse
from contextlib import contextmanager
from itertools import count
import json
import os
from pathlib import Path
import sys
from threading import Lock
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

from dynosim.capture import json_bytes, sha256
from .check_glm_pair_witness import check_witness
from .check_glm_prefill_trace import ROOT, verify
from .qualify_glm_nixl_descriptor_drain import native_method
from .stage_glm_peer_overlap import ADAPTER, ENABLE, MOVER, WITNESS_EVERY, WITNESS_MARKER


@contextmanager
def mover_module(path, source=None):
    key = "dyno_glm_peer_overlap_fixture"
    module = ModuleType(key)
    sys.modules[key] = module
    try:
        exec(compile(path.read_bytes() if source is None else source, path, "exec"), module.__dict__)
        yield module
    finally:
        sys.modules.pop(key)


def one_read(module, adapter, np, case, enabled, *, witnesses=None):
    events, clock, constructions = [], count(1), count(1)
    data = bytearray(512)
    for rank in (1, 2, 3):
        data[128 * rank:128 * rank + 16] = bytes([rank * 31]) * 16
    time = NS(monotonic=lambda: next(clock) / 1000, perf_counter=lambda: next(clock) / 1000,
              monotonic_ns=lambda: next(clock) * 1_000_000, time_ns=lambda: next(clock) * 1_000_000,
              sleep=lambda _: None)
    identifiers = count(1)

    def desc(_kind, ranges):
        if next(constructions) == 3 and case == "descriptor-fault":
            events.append({"event": "submissionFailed"})
            raise ValueError("second descriptor batch")
        return ranges

    def submit(request):
        transfer = next(identifiers)
        events.append({"event": "submitted", "transfer": transfer})
        _, local, remote, _, _ = request
        polls = count()

        def wait(_timeout):
            if not next(polls) and case != "early-terminal":
                if case == "poll-fault" and transfer == 1:
                    raise RuntimeError("completion observation interrupted")
                return "pending"
            for (target, size, _), (source, source_size, _) in zip(local, remote, strict=True):
                assert size == source_size
                data[target:target + size] = data[source:source + size]
            events.append({"event": "terminal", "transfer": transfer, "failed": False})
            return "success"

        return NS(wait=wait)

    mover = module.NixlMover.__new__(module.NixlMover)
    mover._b = NS(MemoryType=NS(VRAM="gpu", DRAM="host"), TransferOp=NS(READ="read"),
                  TransferState=NS(IN_PROGRESS="pending", SUCCESS="success"),
                  MemoryDescs=desc, TransferRequest=lambda *args: args)
    mover.agent = NS(submit_transfer_requests=submit)
    mover._import_delay = None
    mover._first_touch = lambda *_: 0
    mover.name, mover.peers, mover.poll_s = "local", {"peer-1", "peer-2", "peer-3"}, 0
    mover.max_ranges, mover.max_range = (1, 2) if case == "multi-descriptor" else (8, 0)
    mover.stats = dict.fromkeys(("first_touch", "import_wait_s", "requests", "ranges", "reads", "bytes_read", "read_s"), 0)

    class Publication(dict):
        def __setitem__(self, request, failed):
            events.append({"event": "published", "failed": failed})
            super().__setitem__(request, failed)

    ranks = {"same-peer-tiers": [1, 1], "three-peers": [1, 2, 3]}.get(case, [1, 2])
    tiers = [1, 2] if case == "same-peer-tiers" else [1] * len(ranks)
    local_slots = np.asarray([0, 0] if case == "alias" else list(range(len(ranks))))
    grant = NS(deadline=1, lease=1, n=len(ranks), src=np.asarray(ranks), kind=np.asarray(tiers),
               slot=np.zeros(len(ranks), dtype=int))
    queue = iter(((0, 0, (1, grant, local_slots, NS(synchronize=lambda: None), 0)), (0, 0, None)))
    stats = NS(**dict.fromkeys(("loads", "load_failed", "load_bytes", "wait_s", "wait_max", "read_s", "read_max",
                               "from_gpu_bytes", "from_host_bytes", "from_self_bytes", "from_gpu_s", "from_host_s",
                               "from_self_s", "first_touch", "import_wait_s", "overlapped_peer_pairs"), 0))
    pool = NS(link=NS(rank=0, read_done=lambda _lease: events.append({"event": "leaseReleased"})),
              _lock=Lock(), _device=0, _loads_waiting=1, _load_q=NS(get=lambda: next(queue)),
              _load_pending={1}, _load_done=Publication(), _stats=stats, check=False, _views=None, mover=mover,
              gpu=module.Layout(module.VRAM, 0, [(0, 4, 4)], 4),
              _peer=lambda rank, tier: module.Layout(module.VRAM if tier == 1 else module.DRAM, rank,
                                                    [(128 * rank, 4, 4)], 4, f"peer-{rank}"))
    # Model the exact pool methods and transfer-range construction while replacing only the binding.
    def info(line):
        if witnesses is not None and line.startswith(WITNESS_MARKER):
            witnesses.append(json.loads(line.removeprefix(WITNESS_MARKER)))

    scope = {"os": os, "np": np, "time": time, "torch": NS(cuda=NS(set_device=lambda _: None)), "READ": module.READ,
             "ON_GPU": 1, "ON_HOST": 2, "_ParkJob": type("Park", (), {}), "_LEASE_MARGIN_S": 0,
             "logger": NS(warning=lambda _: None, info=info), "_dyno_pair_json": json, "mpi_rank": lambda: 0}
    for name in ("_read", "_read_with_peer_overlap"):
        method = native_method(adapter, "KvPoolAdapter", name, scope)
        setattr(pool, name, method.__get__(pool))
    with (patch.dict(os.environ, {ENABLE: "1" if enabled else "0", WITNESS_EVERY: "1" if witnesses is not None else "0"}),
          patch.object(module, "time", time)):
        native_method(adapter, "KvPoolAdapter", "_drain_loads", scope)(pool)
    if pool._load_pending or pool._load_done != {1: case in {"descriptor-fault", "poll-fault"}}:
        raise ValueError("native fixture did not reach the intended terminal state")
    return {"events": events, "pairCount": stats.overlapped_peer_pairs, "publishedBytes": stats.load_bytes,
            "destinationHex": bytes(data[:16]).hex()}


def qualify(overlay, lean):
    import numpy as np

    manifest = json.loads((overlay / "manifest.json").read_bytes())
    for name in (ADAPTER, MOVER):
        if sha256((overlay / name).read_bytes()) != manifest["overlaySha256"][name]:
            raise ValueError("candidate overlay bytes differ from the manifest")
    adapter = (overlay / ADAPTER).read_bytes()
    cases = {}
    readback = {}
    with mover_module(overlay / MOVER) as mover:
        for case in ("two-peers", "three-peers", "alias", "same-peer-tiers", "multi-descriptor"):
            serial = one_read(mover, adapter, np, case, False)
            candidate = one_read(mover, adapter, np, case, True)
            pairs = int(case in ("two-peers", "three-peers"))
            if (serial["destinationHex"], serial["publishedBytes"], serial["pairCount"]) != (
                    candidate["destinationHex"], candidate["publishedBytes"], 0) or candidate["pairCount"] != pairs:
                raise ValueError(f"peer planning changed bytes or overlapped an unqualified group in {case}")
            if pairs and [e["event"] for e in candidate["events"][:2]] != ["submitted", "submitted"]:
                raise ValueError("candidate never actually overlapped the pair")
            candidate["leanVerdict"] = verify(lean, candidate["events"], kind="kv-read-drain")
            cases[case] = {"serial": serial, "candidate": candidate}
        for case in ("descriptor-fault", "poll-fault"):
            candidate = one_read(mover, adapter, np, case, True)
            candidate["leanVerdict"] = verify(lean, candidate["events"], kind="kv-read-drain")
            cases[case] = {"candidate": candidate}
        if WITNESS_MARKER.encode() in adapter:
            for label, case, mode, expected in (("serial", "two-peers", 0, 0), ("pending", "two-peers", 1, 1),
                                                ("alreadyTerminal", "early-terminal", 1, 0)):
                rows = []
                one_read(mover, adapter, np, case, bool(mode), witnesses=rows)
                checked = check_witness(rows, mode, lean)
                if checked["observedPendingPairs"] != expected or checked["pairedSubmissions"] != mode:
                    raise ValueError(f"the staged producer misclassified {label}")
                readback[label] = checked
    return {"schemaVersion": 1, "kind": "glm-peer-overlap-candidate-qualification",
            "measurementScope": "pinned Python adapter and mover with CPU transfer-handle and byte-array stand-ins",
            "overlayManifestSha256": sha256((overlay / "manifest.json").read_bytes()), "cases": cases,
            **({"stagedReadback": readback} if readback else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.overlay, args.lean)))


if __name__ == "__main__":
    main()
