"""Run the pinned vLLM event publisher against a native Dynamo relay on CPU."""

import argparse
import ast
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
from random import sample
import socket
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from kv_wire import EventTap
from wire_attribution import HANDSHAKE_SUCCEEDED, relay_counters


PUBLISHER_SHA256 = "53f7eaa2363672623d56e862ea663248f22246b785d4db0ec8e4b3bf5fa8069f"


def publisher_module(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != PUBLISHER_SHA256:
        raise ValueError("expected the publisher source extracted from the pinned GB300 image")
    tree = ast.parse(source)
    # Preserve the actual constructor, socket setup and publish loop. Only
    # replace vLLM's surrounding config types so this runs without GPUs.
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("vllm."))]
    scope = {"__name__": "pinned_kv_events", "KVEventsConfig": SimpleNamespace,
             "init_logger": logging.getLogger, "ExternalBlockHash": int}
    exec(compile(tree, str(path), "exec"), scope)
    return SimpleNamespace(**scope)


def loopback_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def system_port():
    # The pinned Dynamo build parses its metrics port as a signed 16-bit value.
    for port in sample(range(10000, 20000), 20):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    raise OSError("no available Dynamo system port")


async def observe(source, runtime, path, metrics_port, *, use_ipc):
    from dynamo.llm import KvEventPublisher

    uri = f"ipc://{path}" if use_ipc else f"tcp://127.0.0.1:{loopback_port()}"
    endpoint = runtime.endpoint(f"kv_transport.{'ipc' if use_ipc else 'tcp'}.generate")
    engine = source.ZmqEventPublisher(0, uri, topic="kv-events")
    tap = EventTap((uri,), (metrics_port,))
    try:
        relay = KvEventPublisher(endpoint, worker_id=42, kv_block_size=128, zmq_endpoint=uri)
        try:
            await asyncio.sleep(0.6)
            before = await tap.snapshot()
            store = source.BlockStored(block_hashes=[25], parent_block_hash=None,
                                       token_ids=[26] * 128, block_size=128, lora_id=None,
                                       medium="GPU", lora_name=None)
            engine.publish(source.KVEventBatch(ts=time.time(), events=[store]))
            await asyncio.sleep(0.5)
            after = await tap.snapshot()
        finally:
            relay.shutdown()
    finally:
        tap.close()
        engine.shutdown()
    snapshots = [sample["publisherCaptures"][0] for sample in (before, after)]
    worker, counters = relay_counters(after["bridgeMetrics"][0])
    return {"publisherListens": source.ZmqEventPublisher._is_bind_endpoint(uri),
            "subscriberHandshake": any(HANDSHAKE_SUCCEEDED in row["monitorEvents"] for row in snapshots),
            "socketPresent": snapshots[0].get("socketPresent"),
            "wireStores": sum(len(frame.get("stores", [])) for row in snapshots for frame in row["frames"]),
            "nativeRelayWorkerId": worker,
            "nativeRelayStores": counters.get(("zmq_events_total", "stored", "accepted", None), 0)}


async def run(source, directory):
    from dynamo.runtime import DistributedRuntime

    metrics_port = system_port()
    discovery = directory / "discovery"
    discovery.mkdir()
    os.environ.update(DYN_SYSTEM_PORT=str(metrics_port), DYN_SYSTEM_HOST="127.0.0.1", DYN_HOST_IP="127.0.0.1",
                      DYN_EVENT_PLANE_HOST="127.0.0.1", DYN_FILE_KV=str(discovery))
    runtime = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp", event_plane="zmq")
    try:
        tcp = await observe(source, runtime, directory / "publisher.sock", metrics_port, use_ipc=False)
        ipc = await observe(source, runtime, directory / "publisher.sock", metrics_port, use_ipc=True)
        return {"tcpLoopback": tcp, "privateIpc": ipc}
    finally:
        runtime.shutdown()


def main():
    from dynamo import _core

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="dyno-kv-") as directory:
        arms = asyncio.run(run(publisher_module(args.source), Path(directory)))
    with Path(_core.__file__).open("rb") as native:
        relay_sha = hashlib.file_digest(native, "sha256").hexdigest()
    print(json.dumps({"kind": "pinned-vllm-kv-transport-cpu-control", "publisherSha256": PUBLISHER_SHA256,
                      "nativeRelaySha256": relay_sha, "arms": arms}, indent=2))
    tcp, ipc = arms["tcpLoopback"], arms["privateIpc"]
    if (tcp["publisherListens"] or tcp["subscriberHandshake"] or tcp["wireStores"] or tcp["nativeRelayStores"] or
            not ipc["publisherListens"] or not ipc["subscriberHandshake"] or not ipc["socketPresent"] or
            ipc["wireStores"] != 1 or ipc["nativeRelayStores"] != 1 or
            tcp["nativeRelayWorkerId"] is None or tcp["nativeRelayWorkerId"] != ipc["nativeRelayWorkerId"]):
        raise SystemExit("the pinned publisher/relay pair did not reproduce the expected controls")


if __name__ == "__main__":
    main()
