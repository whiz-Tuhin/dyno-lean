"""Compare native NIXL submission order for two peers on one Rubin tray."""

import argparse
from contextlib import ExitStack
from hashlib import file_digest, sha256
import importlib.metadata
import inspect
from pathlib import Path
import time
from uuid import uuid4

import torch

from dynosim.capture import json_bytes
from .glm_nixl_native_drain import close_agent, source_module
from .qualify_glm_nixl_descriptor_drain import MOVER_SHA256


SIZES = (1 << 20, 4 << 20, 16 << 20)
WIDE_POOL_SIZES = (64 << 20, 256 << 20, 1 << 30)
WIDE_POOL_REGIONS = 64
POLL_US = (0, 200)
TRIALS = 7
SERIAL = "serial"
OVERLAP = "overlap"


def transfer(agent, layout, source, target_offset, size):
    binding = agent._b
    target = binding.MemoryDescs(binding.MemoryType.VRAM, [(layout.regions[0][0] + target_offset, size, layout.device)])
    origin = binding.MemoryDescs(binding.MemoryType.VRAM, [(source.regions[0][0], size, source.device)])
    return binding.TransferRequest(binding.TransferOp.READ, target, origin, source.owner, None)


def drain(pending, binding, poll_ns, events):
    failed = False
    for identifier, handle in pending:
        state = handle.wait(0)
        while state == binding.TransferState.IN_PROGRESS:
            # Match the stock mover's polling, including its yield when the delay is zero.
            time.sleep(poll_ns / 1_000_000_000)
            state = handle.wait(0)
        failed |= state != binding.TransferState.SUCCESS
        events.append({"event": "terminal", "transfer": identifier, "failed": state != binding.TransferState.SUCCESS})
    pending.clear()
    return failed


def read_two(agent, requests, mode, poll_ns):
    if len(requests) != 2 or mode not in {SERIAL, OVERLAP}:
        raise ValueError("expected an ordered pair of reads")
    events, pending = [], []
    binding = agent._b
    failed = False
    cpu_start = time.process_time_ns()
    start = time.perf_counter_ns()
    try:
        for identifier, request in enumerate(requests, 1):
            handle = agent.agent.submit_transfer_requests(request)
            pending.append((identifier, handle))
            events.append({"event": "submitted", "transfer": identifier})
            if mode == SERIAL and drain(pending, binding, poll_ns, events):
                failed = True
                break
    finally:
        failed |= drain(pending, binding, poll_ns, events)
    elapsed = time.perf_counter_ns() - start
    cpu_elapsed = time.process_time_ns() - cpu_start
    events.extend(({"event": "leaseReleased"}, {"event": "published", "failed": failed}))
    if failed:
        raise ValueError("native transfer failed")
    return elapsed, cpu_elapsed, events


def make_trial(agent, local, layouts, peer_values, size, read_pool):
    def trial(mode, sources, poll_us):
        local[:2 * size].zero_()
        torch.cuda.synchronize(0)
        if read_pool is None:
            requests = [transfer(agent, layouts[0], source, index * size, size)
                        for index, source in enumerate(sources)]
            elapsed, cpu_elapsed, events = read_two(agent, requests, mode, poll_us * 1000)
        else:
            elapsed, cpu_elapsed, events = read_pool(mode, sources, size, poll_us)
        torch.cuda.synchronize(0)
        correct = all(bool(torch.all(local[index * size:(index + 1) * size] == peer_values[source.owner]).item())
                      for index, source in enumerate(sources))
        if not correct:
            raise ValueError("one of the two native reads left an incorrect destination byte")
        return {"mode": mode, "elapsedNs": elapsed, "cpuNs": cpu_elapsed, "exactBytes": correct, "events": events}

    return trial


def cell(agent, local, layouts, peer_values, size, poll_us, read_pool=None):
    trial = make_trial(agent, local, layouts, peer_values, size, read_pool)
    peers = layouts[1:]
    for mode in (SERIAL, OVERLAP):
        trial(mode, peers, poll_us)
    controls, contrasts = [], []
    for order, sources in (((SERIAL, OVERLAP), peers), ((OVERLAP, SERIAL), peers[::-1])):
        controls.append([trial(SERIAL, sources, poll_us) for _ in range(2 * TRIALS)])
        for pair in (order, order[::-1]):
            contrasts.append([trial(mode, sources, poll_us) for mode in pair for _ in range(TRIALS)])
    return {"bytesPerPeer": size, "pollUs": poll_us, "serialControl": controls, "contrasts": contrasts}


def poll_cell(agent, local, layouts, peer_values, size, read_pool):
    trial = make_trial(agent, local, layouts, peer_values, size, read_pool)
    peers = layouts[1:]
    controls, contrasts = [], []
    ranks = {layout.owner: index for index, layout in enumerate(peers, 1)}
    for sources, initial in ((peers, (200, 0)), (peers[::-1], (0, 200))):
        rank_order = [ranks[source.owner] for source in sources]
        for poll_us in initial:
            trial(OVERLAP, sources, poll_us)

        def run_pair(order):
            return [{"pollUs": poll_us, "peerOrder": rank_order, "trial": trial(OVERLAP, sources, poll_us)}
                    for poll_us in order for _ in range(TRIALS)]

        controls.append(run_pair((200, 200)))
        contrasts.extend((run_pair(initial), run_pair(initial[::-1])))
    return {"bytesPerPeer": size, "stockControl": controls, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mover", type=Path, required=True)
    parser.add_argument("--pool-overlay", type=Path)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--wide-pool", action="store_true", help="time 64-region, 64 MiB to 1 GiB pool reads")
    profile.add_argument("--poll-pair", action="store_true", help="compare the polling delay with overlap held on")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.wide_pool or args.poll_pair) and not args.pool_overlay:
        parser.error("the selected profile requires --pool-overlay")
    mover_source = args.mover.read_bytes()
    if sha256(mover_source).hexdigest() != MOVER_SHA256 or torch.cuda.device_count() < 3:
        raise ValueError("expected the pinned GLM NIXL mover and three distinct visible GPUs")
    from tensorrt_llm import tensorrt_llm_transfer_agent_binding as binding

    benchmark = "glm-nixl-native-peer-overlap"
    scope = "three GPUs on one host using a pinned NIXL binding and fixture lease"
    sizes = WIDE_POOL_SIZES if args.wide_pool else SIZES
    regions = WIDE_POOL_REGIONS if args.wide_pool else 1
    manifest_digest = None
    if args.pool_overlay:
        from .glm_nixl_native_pool_peer_overlap import read_overlay, pool_reader
        from .stage_glm_peer_overlap import ADAPTER, MOVER

        files, manifest_digest = read_overlay(args.pool_overlay)
        mover_source, adapter_source = files[MOVER], files[ADAPTER]
        benchmark = "glm-nixl-wide-pool-overlap" if args.wide_pool else "glm-nixl-native-pool-overlap"
        scope = "pinned pool adapter and NIXL on three GPUs on one host"
        if args.poll_pair:
            benchmark = "glm-nixl-pool-poll"
    mover = source_module(mover_source, "dyno_nixl_peer_overlap")
    tag = uuid4().hex
    tensors = [torch.full((sizes[-1] * (2 if device == 0 else 1),), value, dtype=torch.uint8, device=f"cuda:{device}")
               for device, value in enumerate((0, 41, 73))]
    with ExitStack() as stack:
        agents, layouts, descriptions = [], [], []
        for device, tensor in enumerate(tensors):
            torch.cuda.synchronize(device)
            with torch.cuda.device(device):
                agent = mover.NixlMover(f"dyno-overlap-{tag}-{device}", rank=device, world=3,
                                         max_ranges=4096 if args.wide_pool else 1)
                stack.callback(close_agent, agent, device)
                size = tensor.numel()
                layout = mover.Layout(mover.VRAM, device, [(tensor.data_ptr(), size, size)], 1, agent.name)
                agent.register(layout)
                agents.append(agent)
                layouts.append(layout)
                descriptions.append(agent.desc())
        for index, agent in enumerate(agents[1:], 1):
            with torch.cuda.device(index):
                agent.add_peer(agents[0].name, descriptions[0])
        with torch.cuda.device(0):
            for peer, desc in zip(agents[1:], descriptions[1:], strict=True):
                agents[0].add_peer(peer.name, desc)
            values = {layouts[1].owner: 41, layouts[2].owner: 73}
            read_pool = pool_reader(adapter_source, mover, layouts, agents[0], regions) if args.pool_overlay else None
            cells = []
            for size in sizes:
                if args.poll_pair:
                    cells.append(poll_cell(agents[0], tensors[0], layouts, values, size, read_pool))
                    print(f"Checked matched polling and native bytes for {size} bytes per peer", flush=True)
                else:
                    for poll_us in POLL_US:
                        cells.append(cell(agents[0], tensors[0], layouts, values, size, poll_us, read_pool))
                        print(f"Checked native bytes for {size} bytes per peer at {poll_us} us polling", flush=True)
    executable = Path(inspect.getfile(binding))
    with executable.open("rb") as stream:
        binding_sha = file_digest(stream, "sha256").hexdigest()
    args.output.write_bytes(json_bytes({
        "kind": benchmark, "schemaVersion": 1,
        "tensorrtLlmVersion": importlib.metadata.version("tensorrt-llm"), "bindingSha256": binding_sha,
        "moverSha256": MOVER_SHA256, "devices": [torch.cuda.get_device_name(i) for i in range(3)],
        "scope": scope, "overlayManifestSha256": manifest_digest, "regionsPerPeer": regions,
        "cells": cells,
    }))


if __name__ == "__main__":
    main()
