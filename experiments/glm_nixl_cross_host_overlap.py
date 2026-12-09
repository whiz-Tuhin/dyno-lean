"""Replay the isolated NIXL peer-overlap comparison across three Rubin hosts."""

import argparse
from base64 import b64decode, b64encode
from hashlib import file_digest, sha256
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import socket
import time

import torch

from dynosim.capture import json_bytes
from .glm_nixl_native_drain import source_module
from .glm_nixl_native_peer_overlap import POLL_US, SIZES, cell
from .qualify_glm_nixl_descriptor_drain import MOVER_SHA256


TRANSPORTS = {"rdma": "rc,cuda_copy,cuda_ipc,self,sm", "tcp": "tcp,cuda_copy,cuda_ipc,self,sm"}
PATTERNS = (0, 41, 73)


def store(path, record):
    partial = path.with_suffix(".part")
    partial.write_bytes(json_bytes(record))
    partial.replace(path)


def wait_for(path, directory, deadline):
    while not path.is_file():
        if any(directory.glob("rank-*.failed.json")):
            raise RuntimeError("another rank failed during cross-host exchange or transfer")
        if time.monotonic() > deadline:
            raise TimeoutError(f"timed out waiting for {path.name}")
        time.sleep(0.1)
    return json.loads(path.read_bytes())


def run_rank(args, rank):
    if not 0 <= rank < 3 or os.environ["SLURM_NTASKS"] != "3" or os.environ["SLURM_LOCALID"] != "0":
        raise ValueError("expected one process on each of three Slurm nodes")
    ucx_tls = TRANSPORTS[args.transport]
    if os.environ.get("UCX_TLS") != ucx_tls:
        raise ValueError("expected the sealed UCX transport selection")
    pinned = args.mover.read_bytes()
    if sha256(pinned).hexdigest() != MOVER_SHA256:
        raise ValueError("expected the pinned GLM NIXL mover")
    from tensorrt_llm import tensorrt_llm_transfer_agent_binding as binding

    with Path(inspect.getfile(binding)).open("rb") as stream:
        binding_sha = file_digest(stream, "sha256").hexdigest()
    version = importlib.metadata.version("tensorrt-llm")
    torch.cuda.set_device(0)
    mover = source_module(pinned, "dyno_nixl_cross_host")
    size = SIZES[-1] * (2 if rank == 0 else 1)
    memory = torch.full((size,), PATTERNS[rank], dtype=torch.uint8, device="cuda:0")
    torch.cuda.synchronize(0)
    owner = f"dyno-cross-host-{os.environ['SLURM_JOB_ID']}-{rank}"
    agent = mover.NixlMover(owner, rank=rank, world=3, max_ranges=1)
    done = args.directory / "reader-complete.json"
    try:
        layout = mover.Layout(mover.VRAM, 0, [(memory.data_ptr(), size, size)], 1, owner)
        agent.register(layout)
        store(args.directory / f"rank-{rank}.json", {
            "rank": rank, "host": socket.gethostname(), "device": torch.cuda.get_device_name(0),
            "computeCapability": list(torch.cuda.get_device_capability(0)),
            "owner": owner, "base": layout.regions[0][0], "size": size,
            "description": b64encode(agent.desc()).decode("ascii"), "bindingSha256": binding_sha,
            "tensorrtLlmVersion": version,
        })
        deadline = time.monotonic() + 240
        records = [wait_for(args.directory / f"rank-{i}.json", args.directory, deadline) for i in range(3)]
        if ([row["rank"] for row in records] != list(range(3)) or len({row["host"] for row in records}) != 3
                or len({row["owner"] for row in records}) != 3
                or any(row["bindingSha256"] != binding_sha or row["tensorrtLlmVersion"] != version for row in records)):
            raise ValueError("the three physical hosts or native runtime identities do not match")

        for peer in (records[1:] if rank == 0 else records[:1]):
            agent.add_peer(peer["owner"], b64decode(peer["description"], validate=True))
        store(args.directory / f"rank-{rank}.ready.json", {"rank": rank})
        if rank != 0:
            wait_for(done, args.directory, time.monotonic() + 360)
            return
        for peer in (1, 2):
            wait_for(args.directory / f"rank-{peer}.ready.json", args.directory, deadline)
        layouts = [layout] + [
            mover.Layout(mover.VRAM, 0, [(row["base"], row["size"], row["size"])], 1, row["owner"])
            for row in records[1:]
        ]
        values = {row["owner"]: PATTERNS[row["rank"]] for row in records[1:]}
        cells = []
        for size in SIZES:
            for poll_us in POLL_US:
                cells.append(cell(agent, memory, layouts, values, size, poll_us))
                print(f"Checked cross-host bytes for {size} bytes per peer at {poll_us} us polling", flush=True)
        store(args.directory / "native-cross-host-overlap.json", {
            "kind": "glm-nixl-cross-host-overlap", "schemaVersion": 1, "moverSha256": MOVER_SHA256,
            "batchJobId": os.environ["SLURM_JOB_ID"], "bindingSha256": binding_sha, "tensorrtLlmVersion": version,
            "hostCount": len({row["host"] for row in records}), "devices": [row["device"] for row in records],
            "computeCapabilities": [row["computeCapability"] for row in records],
            "ucxTls": ucx_tls, "transport": args.transport,
            "scope": "three Rubin hosts with two remote producers and one NIXL reader",
            "cells": cells,
        })
        store(done, {"status": "copied-and-checked"})
    finally:
        agent.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mover", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--transport", choices=TRANSPORTS, default="rdma")
    args = parser.parse_args()
    rank = int(os.environ["SLURM_PROCID"])
    try:
        run_rank(args, rank)
    except Exception:
        store(args.directory / f"rank-{rank}.failed.json", {"rank": rank})
        raise


if __name__ == "__main__":
    main()
