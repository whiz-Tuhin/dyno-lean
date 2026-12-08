"""Capture vLLM publisher frames and Dynamo relay counters on the worker node."""

import asyncio
import base64
from pathlib import Path
from time import monotonic_ns
from urllib.error import URLError
from urllib.request import urlopen

import msgspec
import zmq
import zmq.asyncio
from zmq.utils.monitor import parse_monitor_message


def describe_store(event):
    if isinstance(event, dict) and event.get("type") == "BlockStored":
        hashes = event.get("block_hashes") or []
        return {"blockSize": event.get("block_size"), "blockCount": len(hashes),
                "hashTypes": sorted({type(value).__name__ for value in hashes}),
                "groupIndex": event.get("group_idx"), "groupKind": event.get("kv_cache_spec_kind"),
                "tokenCount": len(event.get("token_ids") or []), "medium": event.get("medium"),
                "hasLookaheadTokens": bool(event.get("lookahead_token_ids"))}
    if isinstance(event, list) and len(event) > 4 and event[0] == "BlockStored":
        return {"blockSize": event[4], "blockCount": len(event[1]), "tokenCount": len(event[3]),
                "hashTypes": sorted({type(value).__name__ for value in event[1]}),
                "medium": event[6] if len(event) > 6 else None,
                "trailingTypes": [type(field).__name__ for field in event[9:]]}
    return None


def describe_frame(parts):
    frames = [base64.b64encode(value).decode() for value in parts]
    row = {"framesBase64": frames}
    if len(parts) != 3 or len(parts[1]) != 8:
        return {**row, "envelopeError": "expected topic, eight-byte cursor and payload"}
    row.update(topic=parts[0].decode(errors="replace"), cursor=int.from_bytes(parts[1], "big"))
    try:
        batch = msgspec.msgpack.decode(parts[2])
        if not isinstance(batch, list) or len(batch) not in (2, 3) or not isinstance(batch[1], list):
            return {**row, "payloadError": "expected vLLM event batch"}
        stores = [store for event in batch[1] if (store := describe_store(event)) is not None]
    except (TypeError, ValueError, msgspec.DecodeError) as error:
        return {**row, "payloadError": str(error)}
    row.update(eventCount=len(batch[1]), rank=batch[2] if len(batch) == 3 else None, stores=stores)
    return row


def bridge_metrics(ports):
    observations = []
    for port in ports:
        try:
            with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=2) as response:
                body = response.read().decode()
            observations.append({"port": port, "seenNs": monotonic_ns(), "series": [
                line for line in body.splitlines() if line.startswith("dynamo_component_kv_publisher_")]})
        except (URLError, TimeoutError) as error:
            observations.append({"port": port, "seenNs": monotonic_ns(), "error": str(error)})
    return observations


class EventTap:
    """A read-only subscriber to each engine's original loopback publisher."""

    def __init__(self, publisher_endpoints, metrics_ports):
        self.context = zmq.asyncio.Context()
        self.metrics_ports = metrics_ports
        self.sources = []
        for endpoint in publisher_endpoints:
            subscriber = self.context.socket(zmq.SUB)
            subscriber.setsockopt(zmq.SUBSCRIBE, b"")
            monitor = subscriber.get_monitor_socket(events=zmq.EVENT_HANDSHAKE_SUCCEEDED | zmq.EVENT_DISCONNECTED)
            subscriber.connect(endpoint)
            self.sources.append((endpoint, subscriber, monitor))

    def close(self):
        for _, subscriber, monitor in self.sources:
            subscriber.disable_monitor()
            monitor.close(linger=0)
            subscriber.close(linger=0)
        self.context.term()

    async def snapshot(self):
        capture = []
        for endpoint, subscriber, monitor in self.sources:
            events = []
            while await monitor.poll(timeout=0):
                events.append(int(parse_monitor_message(await monitor.recv_multipart())["event"]))
            frames = []
            while len(frames) < 128 and await subscriber.poll(timeout=0):
                frames.append(describe_frame(await subscriber.recv_multipart()))
            row = {"endpoint": endpoint, "monitorEvents": events, "frames": frames,
                   "captureTruncated": bool(await subscriber.poll(timeout=0))}
            if endpoint.startswith("ipc://"):
                row["socketPresent"] = Path(endpoint.removeprefix("ipc://")).is_socket()
            capture.append(row)
        counters = await asyncio.to_thread(bridge_metrics, self.metrics_ports)
        return {"seenNs": monotonic_ns(), "publisherCaptures": capture, "bridgeMetrics": counters}
