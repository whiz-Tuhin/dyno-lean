"""Exercise real peer KV transfer through a local Dynamo HTTP frontend."""

import argparse
from decimal import Decimal
import json
import os
import re
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


TRANSFER_BLOCKS = "vllm:kvcr_transfer_blocks_total"
COUNTERS = {
    "locallyFilledBlocks": (TRANSFER_BLOCKS, "operation", "local_fill"),
    "tierWriteBytes": ("vllm:kv_offload_tiering_write_bytes_total", "tier", "1:kvcr"),
    "peerDeliveredBlocks": (TRANSFER_BLOCKS, "operation", "remote_deliver"),
    "tierReadBytes": ("vllm:kv_offload_tiering_read_bytes_total", "tier", "1:kvcr"),
    "externalPromptTokens": ("vllm:prompt_tokens_by_source_total", "source", "external_kv_transfer"),
}
SAMPLE = re.compile(r"([a-zA-Z_:][a-zA-Z0-9_:]*)\{(.*)\}\s+([^\s]+)(?:\s+\d+)?")
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def counters(exposition, definitions=COUNTERS):
    found = {key: {} for key in definitions}
    for line in exposition.splitlines():
        match = SAMPLE.fullmatch(line)
        if not match:
            continue
        metric, label_text, value_text = match.groups()
        labels = dict(LABEL.findall(label_text))
        series = tuple(sorted(labels.items()))
        for key, (name, label, expected) in definitions.items():
            if metric == name and labels.get(label) == expected:
                count = Decimal(value_text)
                if (not count.is_finite() or count < 0 or count != count.to_integral_value()
                        or series in found[key]):
                    raise ValueError(f"invalid or duplicate series for {key}")
                found[key][series] = int(count)
    return found


def counter_delta(before, after, definitions=COUNTERS):
    result = {}
    for key in definitions:
        initial, final = before[key], after[key]
        if any(final.get(series, -1) < value for series, value in initial.items()):
            raise ValueError(f"{key} reset or lost a metric series")
        result[key] = sum(final.values()) - sum(initial.values())
    return result


def metrics(url):
    with urlopen(url, timeout=3) as response:
        return response.read().decode()


def wait_for_counters(url, initial, required, output):
    deadline = time.monotonic() + 45
    while True:
        exposition = metrics(url)
        final = counters(exposition)
        try:
            delta = counter_delta(initial, final)
        except ValueError:
            output.write_text(exposition)
            raise
        if all(delta[key] > 0 for key in required):
            output.write_text(exposition)
            return delta, final
        if time.monotonic() >= deadline:
            output.write_text(exposition)
            raise RuntimeError(f"metrics did not confirm {', '.join(required)}: {delta}")
        time.sleep(1)


def call(base, path, payload=None, headers=None):
    request = Request(base + path, json.dumps(payload).encode() if payload is not None else None,
                      {"Content-Type": "application/json", **(headers or {})})
    with urlopen(request, timeout=60 if payload is not None else 3) as response:
        return json.load(response)


def collect_seed_events(socket, output):
    import msgspec
    from vllm.distributed.kv_events import KVEventBatch

    observations = []
    deadline = time.monotonic() + 2
    remaining_ms = 2000
    while remaining_ms > 0 and socket.poll(remaining_ms):
        topic, sequence, payload = socket.recv_multipart()
        batch = msgspec.msgpack.decode(payload, type=KVEventBatch)
        observations.append({
            "topic": topic.decode(), "sequence": int.from_bytes(sequence, "big"), "rank": batch.data_parallel_rank,
            "events": [{"kind": type(event).__name__, "medium": getattr(event, "medium", None),
                        "ownership": getattr(event, "ownership", None), "locality": getattr(event, "locality", None),
                        "group": getattr(event, "group_idx", None), "blocks": len(getattr(event, "block_hashes", ())),
                        "blockSize": getattr(event, "block_size", None)} for event in batch.events],
        })
        remaining_ms = int((deadline - time.monotonic()) * 1000)
    output.write_text(json.dumps(observations, indent=2) + "\n")


def run(base, metrics_url, output, serving_pids=(), source_events=None):
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        for pid in serving_pids:
            try:
                os.kill(pid, 0)
            except ProcessLookupError as error:
                raise RuntimeError(f"serving process {pid} exited during startup; inspect the arm logs") from error
        try:
            models = call(base, "/v1/models")["data"]
            if models:
                break
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2)
    else:
        raise RuntimeError("Dynamo did not expose a GPU worker within 240 seconds")
    model = models[0]["id"]

    def complete(prompt, output_tokens, headers=None):
        payload = {"model": model, "prompt": prompt, "max_tokens": output_tokens, "temperature": 0,
                   "nvext": {"extra_fields": ["worker_id"]}}
        return call(base, "/v1/completions", payload, headers)

    identity = complete("Which worker accepted this request?", 1)
    worker_id = identity["nvext"]["worker_id"]["decode_worker_id"]
    prefix = " ".join(f"dynamo-transfer-smoke-{index} read cached context data" for index in range(150))
    exposition = metrics(metrics_url)
    (output / "metrics-before-seed.prom").write_text(exposition)
    before = counters(exposition)
    observations = {}
    for rank, stage, prompt in ((0, "source", prefix + " seed source"), (1, "target", prefix + " retrieve on target")):
        response = complete(prompt, 8, {"x-dynamo-worker-instance-id": str(worker_id),
                                        "x-dynamo-dp-rank": str(rank)})
        (output / f"{stage}-response.json").write_text(json.dumps(response, indent=2) + "\n")
        route = response["nvext"]["worker_id"]
        if route["decode_worker_id"] != worker_id or route["decode_dp_rank"] != rank:
            raise RuntimeError(f"{stage} used the wrong worker or DP rank: {route}")
        usage = response["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        if usage["completion_tokens"] <= 0 or not response["choices"][0]["finish_reason"]:
            raise RuntimeError(f"{stage} returned an incomplete completion")
        if (rank == 0 and cached != 0) or (rank == 1 and (cached <= 0 or cached % 64)):
            if rank == 1:
                (output / "metrics-after-target.prom").write_text(metrics(metrics_url))
            raise RuntimeError(f"{stage} did not exhibit expected cold or peer cache behavior: {cached}")
        observations[stage] = {"rank": rank, "cachedTokens": cached,
                               "promptTokens": usage["prompt_tokens"], "generatedTokens": usage["completion_tokens"]}
        if rank == 0:
            delta, before = wait_for_counters(metrics_url, before, ("locallyFilledBlocks", "tierWriteBytes"),
                                              output / "metrics-before-target.prom")
            if any(delta[key] for key in ("peerDeliveredBlocks", "tierReadBytes", "externalPromptTokens")):
                raise RuntimeError(f"the cold seed unexpectedly retrieved KV: {delta}")
            if source_events is not None:
                collect_seed_events(source_events, output / "source-kv-events.json")
        else:
            delta, _ = wait_for_counters(metrics_url, before,
                                        ("peerDeliveredBlocks", "tierReadBytes", "externalPromptTokens"),
                                        output / "metrics-after-target.prom")
        observations[stage]["metricDelta"] = delta
    (output / "http-receipt.json").write_text(json.dumps({"workerId": worker_id, **observations}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--metrics-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--serving-pid", action="append", type=int, default=[])
    parser.add_argument("--source-event-port", type=int, help="record source-rank loopback ZMQ events during the seed")
    args = parser.parse_args()
    if any(pid <= 0 for pid in args.serving_pid):
        parser.error("serving PIDs must be positive")
    if args.source_event_port is None:
        run(args.base_url, args.metrics_url, args.output, args.serving_pid)
    else:
        if not 0 < args.source_event_port < 65536:
            parser.error("source event port must be in 1–65535")
        import zmq

        with zmq.Context() as context, context.socket(zmq.SUB) as socket:
            socket.setsockopt(zmq.SUBSCRIBE, b"")
            socket.connect(f"tcp://127.0.0.1:{args.source_event_port}")
            run(args.base_url, args.metrics_url, args.output, args.serving_pid, socket)
