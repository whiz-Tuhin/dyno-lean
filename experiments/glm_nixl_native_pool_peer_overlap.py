"""Time the opt-in GLM pool adapter against its serial control on native NIXL."""

import ast
import json
import os
from pathlib import Path
from threading import Lock
import time
from types import SimpleNamespace as NS

import numpy as np

from dynosim.capture import sha256
from .qualify_glm_nixl_descriptor_drain import native_method
from .stage_glm_peer_overlap import ADAPTER, ENABLE, MOVER


def read_overlay(path, *, expected_sources=None):
    raw = (path / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if expected_sources is not None and manifest["sourceSha256"] != expected_sources:
        raise ValueError("the overlay source digests differ from the selected engine pin")
    files = {name: (path / name).read_bytes() for name in (MOVER, ADAPTER)}
    if {name: sha256(data) for name, data in files.items()} != manifest["overlaySha256"]:
        raise ValueError("the candidate sources differ from the manifest")
    return files, sha256(raw)


def pool_reader(adapter, mover, layouts, agent, regions=1, *, witnesses=None):
    scope = {"np": np, "time": time, "os": os, "ON_GPU": 1, "ON_HOST": 2, "READ": mover.READ}
    stats, = [node for node in ast.parse(adapter).body if isinstance(node, ast.ClassDef) and node.name == "_Stats"]
    exec(compile(ast.Module(body=[stats], type_ignores=[]), "kv_pool_adapter._Stats", "exec"), scope)
    read = native_method(adapter, "KvPoolAdapter", "_read", scope)
    paired = native_method(adapter, "KvPoolAdapter", "_read_with_peer_overlap", scope)

    def run(mode, sources, size, poll_us, after_pair_submission=None):
        if size % regions:
            raise ValueError("the payload must divide into equal descriptor regions")
        chunk = size // regions

        def slots(layout, count):
            base = layout.regions[0][0]
            ranges = [(base + index * chunk, size, chunk) for index in range(regions)]
            return mover.Layout(mover.VRAM, layout.device, ranges, count, layout.owner)

        slot_layout = slots(layouts[0], 2)
        peer_layouts = {rank: slots(source, 1) for rank, source in enumerate(sources, 1)}
        grant = NS(n=2, src=np.asarray([1, 2]),
                   kind=np.asarray([1, 1]), slot=np.asarray([0, 0]))
        pool = NS(link=NS(rank=0), gpu=slot_layout, mover=agent, _lock=Lock(),
                  _stats=scope["_Stats"](), _peer=lambda rank, _tier: peer_layouts[rank])
        pool._read_with_peer_overlap = paired.__get__(pool)
        pairs = [] if witnesses is not None else None
        events, handles = [], []
        underlying = agent.agent
        binding = agent._b

        def submit(request):
            handle = underlying.submit_transfer_requests(request)
            handles.append(handle)
            ident = len(handles)
            events.append({"event": "submitted", "transfer": ident})
            if ident == 2 and after_pair_submission is not None:
                after_pair_submission()

            def wait(timeout):
                state = handle.wait(timeout)
                if state != binding.TransferState.IN_PROGRESS:
                    events.append({"event": "terminal", "transfer": ident, "failed": state != binding.TransferState.SUCCESS})
                return state

            return NS(wait=wait)

        agent.agent = NS(submit_transfer_requests=submit)
        agent.poll_s = poll_us / 1_000_000
        os.environ[ENABLE] = "1" if mode == "overlap" else "0"
        previous_ranges = agent.stats["ranges"]
        try:
            cpu_start = time.process_time_ns()
            start = time.perf_counter_ns()
            if pairs is None:
                received = read(pool, grant, np.arange(2))
            else:
                received = read(pool, grant, np.arange(2), pairs)
                returned_ns = time.monotonic_ns()
            elapsed = time.perf_counter_ns() - start
            cpu = time.process_time_ns() - cpu_start
        finally:
            agent.agent = underlying
        if (received != 2 * size or pool._stats.overlapped_peer_pairs != int(mode == "overlap")
                or agent.stats["ranges"] - previous_ranges != 2 * regions):
            raise ValueError("native pool did not exercise the intended read order or account for its bytes")
        events.extend(({"event": "leaseReleased"}, {"event": "published", "failed": False}))
        if witnesses is not None:
            witnesses.setdefault(mode, []).append({"hostname": os.uname().nodename, "pid": os.getpid(), "rank": 0,
                                                   "nativeId": sum(map(len, witnesses.values())), "bytes": received,
                                                   "readReturnedNs": returned_ns, "publishedNs": time.monotonic_ns(),
                                                   "pairs": pairs})
        return elapsed, cpu, events

    return run
