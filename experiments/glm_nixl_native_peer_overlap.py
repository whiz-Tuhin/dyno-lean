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
from .qualify_glm_nixl_descriptor_drain import MOVER_SHA256, RUBIN_ADAPTER_SHA256, RUBIN_MOVER_SHA256, RUBIN_SOURCE_REVISION


SIZES = (1 << 20, 4 << 20, 16 << 20)
WIDE_POOL_SIZES = (64 << 20, 256 << 20, 1 << 30)
WIDE_POOL_REGIONS = 64
CONTENTION_FOREGROUND = 16 << 20
CONTENTION_BACKGROUND = 64 << 20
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


def exact_peer_bytes(local, sources, peer_values, size):
    return all(bool(torch.all(local[index * size:(index + 1) * size] == peer_values[source.owner]).item())
               for index, source in enumerate(sources))


def read_background(agent, local, layout, sources, peer_values, foreground):
    size = CONTENTION_BACKGROUND
    pending, events, observed = [], [], []
    binding = agent._b
    with torch.cuda.device(layout.device):
        local.zero_()
        torch.cuda.synchronize(layout.device)
        requests = [transfer(agent, layout, source, index * size, size) for index, source in enumerate(sources)]

    def observe_outstanding():
        for identifier, handle in pending:
            try:
                state = handle.wait(0)
                if state == binding.TransferState.IN_PROGRESS:
                    observed.append(identifier)
            except Exception:
                # Record the missing observation without interrupting the foreground handle drain.
                observed.append(0)

    try:
        with torch.cuda.device(layout.device):
            for identifier, request in enumerate(requests, 1):
                pending.append((identifier, agent.agent.submit_transfer_requests(request)))
                events.append({"event": "submitted", "transfer": identifier})
        result = foreground(observe_outstanding)
    finally:
        with torch.cuda.device(layout.device):
            failed = drain(pending, binding, 200_000, events)
            torch.cuda.synchronize(layout.device)
    exact_bytes = exact_peer_bytes(local, sources, peer_values, size)
    if failed or not exact_bytes:
        raise ValueError("native background read failed its transfer or destination byte check")
    return result, {"bytesPerPeer": size, "pendingAfterForegroundSubmissions": observed,
                    "exactBytes": exact_bytes, "events": events}


def make_trial(agent, local, layouts, peer_values, size, read_pool, background=None):
    def trial(mode, sources, poll_us):
        local[:2 * size].zero_()
        torch.cuda.synchronize(0)
        background_receipt = {}
        if background is not None:
            (elapsed, cpu_elapsed, events), contention = read_background(
                *background, sources, peer_values, lambda observe: read_pool(mode, sources, size, poll_us, observe))
            background_receipt["background"] = contention
        elif read_pool is None:
            requests = [transfer(agent, layouts[0], source, index * size, size)
                        for index, source in enumerate(sources)]
            elapsed, cpu_elapsed, events = read_two(agent, requests, mode, poll_us * 1000)
        else:
            elapsed, cpu_elapsed, events = read_pool(mode, sources, size, poll_us)
        torch.cuda.synchronize(0)
        correct = exact_peer_bytes(local, sources, peer_values, size)
        if not correct:
            raise ValueError("one of the two native reads left an incorrect destination byte")
        return {"mode": mode, "elapsedNs": elapsed, "cpuNs": cpu_elapsed, "exactBytes": correct, "events": events,
                **background_receipt}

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


def poll_cell(agent, local, layouts, peer_values, size, read_pool, background=None):
    trial = make_trial(agent, local, layouts, peer_values, size, read_pool, background)
    peers = layouts[1:]
    controls, contrasts = [], []
    ranks = {layout.owner: index for index, layout in enumerate(peers, 1)}
    for sources, initial in ((peers, (200, 0)), (peers[::-1], (0, 200))):
        rank_order = [ranks[source.owner] for source in sources]
        for poll_us in initial:
            trial(OVERLAP, sources, poll_us)

        def run_pair(order):
            samples = []
            for poll_us in order:
                for _ in range(TRIALS):
                    sample = trial(OVERLAP, sources, poll_us)
                    contention = sample.pop("background", None)
                    row = {"pollUs": poll_us, "peerOrder": rank_order, "trial": sample}
                    if contention is not None:
                        row["background"] = contention
                    samples.append(row)
            return samples

        controls.append(run_pair((200, 200)))
        contrasts.extend((run_pair(initial), run_pair(initial[::-1])))
    result = {"bytesPerPeer": size, "stockControl": controls, "contrasts": contrasts}
    if background is not None:
        result["backgroundBytesPerPeer"] = CONTENTION_BACKGROUND
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mover", type=Path, required=True)
    parser.add_argument("--pool-overlay", type=Path)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--wide-pool", action="store_true", help="time 64-region, 64 MiB to 1 GiB pool reads")
    profile.add_argument("--poll-pair", action="store_true", help="compare the polling delay with overlap held on")
    profile.add_argument("--poll-contention", action="store_true", help="repeat 16 MiB reads with and without shared peers")
    profile.add_argument("--rubin-port", action="store_true", help="qualify the Rubin engine-source port at stock polling")
    profile.add_argument("--pair-witness", action="store_true", help="check native in-progress witnesses at 256 MiB and 1 GiB")
    profile.add_argument("--consumer", action="store_true", help="time the GPU consumer after a verified native pair")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.wide_pool or args.poll_pair or args.poll_contention or args.rubin_port or args.pair_witness
            or args.consumer) and not args.pool_overlay:
        parser.error("the selected profile requires --pool-overlay")
    if args.consumer:
        from .glm_nixl_consumer import PREDECESSOR_CYCLES, consumer_cell
    mover_source = args.mover.read_bytes()
    devices = 4 if args.poll_contention else 3
    mover_digest = RUBIN_MOVER_SHA256 if args.rubin_port else MOVER_SHA256
    if sha256(mover_source).hexdigest() != mover_digest or torch.cuda.device_count() < devices:
        raise ValueError(f"expected the pinned GLM NIXL mover and {devices} distinct visible GPUs")
    from tensorrt_llm import tensorrt_llm_transfer_agent_binding as binding

    benchmark = "glm-nixl-native-peer-overlap"
    scope = "three GPUs on one host using a pinned NIXL binding and fixture lease"
    wide = args.wide_pool or args.rubin_port or args.pair_witness or args.consumer
    sizes = WIDE_POOL_SIZES if wide else SIZES
    if args.pair_witness or args.consumer:
        sizes = WIDE_POOL_SIZES[1:]
    if args.poll_contention:
        sizes = (CONTENTION_FOREGROUND,)
    regions = WIDE_POOL_REGIONS if wide else 1
    delays = (200,) if args.rubin_port or args.pair_witness else POLL_US
    witnesses = {} if args.pair_witness else None
    manifest_digest = None
    if args.pool_overlay:
        from .glm_nixl_native_pool_peer_overlap import read_overlay, pool_reader
        from .stage_glm_peer_overlap import ADAPTER, MOVER

        expected_sources = {MOVER: RUBIN_MOVER_SHA256, ADAPTER: RUBIN_ADAPTER_SHA256} if args.rubin_port else None
        files, manifest_digest = read_overlay(args.pool_overlay, expected_sources=expected_sources)
        mover_source, adapter_source = files[MOVER], files[ADAPTER]
        benchmark = "glm-nixl-wide-pool-overlap" if args.wide_pool else "glm-nixl-native-pool-overlap"
        scope = "pinned pool adapter and NIXL on three GPUs on one host"
        if args.poll_pair:
            benchmark = "glm-nixl-pool-poll"
        if args.poll_contention:
            benchmark = "glm-nixl-pool-poll-contention"
            scope = "pinned pool adapter on one Rubin host with two readers sharing two NIXL source GPUs"
        if args.rubin_port:
            benchmark = "glm-nixl-rubin-source-overlap"
            scope = "Rubin AgentX engine Python source on native Rubin GPUs with the GB300 reference image NIXL binding"
        if args.pair_witness:
            benchmark = "glm-nixl-native-pair-witness"
            scope = "Pinned GLM c640 Python pool path on one Rubin host with native NIXL and a fixture lease"
        if args.consumer:
            benchmark = "glm-nixl-native-consumer"
            scope = "Pinned GLM c640 pool reads and a CUDA consumer on one Rubin host"
    mover = source_module(mover_source, "dyno_nixl_peer_overlap")
    tag = uuid4().hex
    values = (0, 41, 73, 0) if args.poll_contention else (0, 41, 73)
    lengths = (2 * sizes[-1], sizes[-1], sizes[-1])
    if args.poll_contention:
        lengths = (2 * sizes[-1], CONTENTION_BACKGROUND, CONTENTION_BACKGROUND, 2 * CONTENTION_BACKGROUND)
    tensors = [torch.full((length,), value, dtype=torch.uint8, device=f"cuda:{device}")
               for device, (length, value) in enumerate(zip(lengths, values, strict=True))]
    with ExitStack() as stack:
        agents, layouts, descriptions = [], [], []
        for device, tensor in enumerate(tensors):
            torch.cuda.synchronize(device)
            with torch.cuda.device(device):
                agent = mover.NixlMover(f"dyno-overlap-{tag}-{device}", rank=device, world=devices,
                                         max_ranges=4096 if wide else 1)
                stack.callback(close_agent, agent, device)
                size = tensor.numel()
                layout = mover.Layout(mover.VRAM, device, [(tensor.data_ptr(), size, size)], 1, agent.name)
                agent.register(layout)
                agents.append(agent)
                layouts.append(layout)
                descriptions.append(agent.desc())
        readers = (0, 3) if args.poll_contention else (0,)
        for producer in (1, 2):
            with torch.cuda.device(producer):
                for reader in readers:
                    agents[producer].add_peer(agents[reader].name, descriptions[reader])
        for reader in readers:
            with torch.cuda.device(reader):
                for producer in (1, 2):
                    agents[reader].add_peer(agents[producer].name, descriptions[producer])
        with torch.cuda.device(0):
            values = {layouts[1].owner: 41, layouts[2].owner: 73}
            read_pool = pool_reader(adapter_source, mover, layouts, agents[0], regions,
                                    witnesses=witnesses) if args.pool_overlay else None
            cells = []
            for index, size in enumerate(sizes):
                if args.consumer:
                    for gated in (bool(index), not bool(index)):
                        cells.append(consumer_cell(tensors[0], layouts[1:], values, size, regions, read_pool,
                                                   gated, exact_peer_bytes))
                        print(f"Checked CUDA consumer for {size} bytes per peer with predecessor={gated}", flush=True)
                elif args.poll_pair or args.poll_contention:
                    inputs = (agents[0], tensors[0], layouts[:3], values, size, read_pool)
                    cells.append(poll_cell(*inputs))
                    print(f"Checked matched polling and native bytes for {size} bytes per peer", flush=True)
                    if args.poll_contention:
                        cells.append(poll_cell(*inputs, background=(agents[3], tensors[3], layouts[3])))
                        print(f"Checked matched polling and native bytes with {CONTENTION_BACKGROUND} background bytes per peer",
                              flush=True)
                else:
                    for poll_us in delays:
                        cells.append(cell(agents[0], tensors[0], layouts, values, size, poll_us, read_pool))
                        print(f"Checked native bytes for {size} bytes per peer at {poll_us} us polling", flush=True)
    executable = Path(inspect.getfile(binding))
    with executable.open("rb") as stream:
        binding_sha = file_digest(stream, "sha256").hexdigest()
    record = {
        "kind": benchmark, "schemaVersion": 1,
        "tensorrtLlmVersion": importlib.metadata.version("tensorrt-llm"), "bindingSha256": binding_sha,
        "moverSha256": mover_digest, "devices": [torch.cuda.get_device_name(i) for i in range(devices)],
        "scope": scope, "overlayManifestSha256": manifest_digest, "regionsPerPeer": regions,
        "cells": cells,
    }
    if args.rubin_port:
        record["engineSourceRevision"] = RUBIN_SOURCE_REVISION
    if witnesses is not None:
        record["pairWitnesses"] = witnesses
    if args.consumer:
        record.update(pollUs=200, predecessorCycles=PREDECESSOR_CYCLES)
    args.output.write_bytes(json_bytes(record))


if __name__ == "__main__":
    main()
