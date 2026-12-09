"""Isolate restoring retained G2 KV from computing the same returning prompt."""

import argparse
import hashlib
import http.client
import json
import random
from pathlib import Path
from time import monotonic, sleep

from .kvcr_engine_calibration import alive, g2_gauges, wait_model
from .kvcr_smoke import COUNTERS, counter_delta, counters
from .live_http_ab import request

G2_SLOTS = 512
BLOCK_TOKENS = 64
BLOCK_BYTES = 7_340_032
PREFIX_LENGTHS = (256, 768, 256, 768)
SELECTIVE_PREFIX_LENGTHS = (256, 768, 1024, 1024)
CHURN_COUNT = 12
CHURN_TOKENS = 960
TAIL_TOKENS = 32
OUTPUT_TOKENS = 2
ARM_ORDER = ("cold", "restore", "restore", "cold")
SELECTIVE_ARM_ORDER = ("control", "selective", "selective", "control")
OBSERVED_COUNTERS = {
    **{key: COUNTERS[key] for key in ("locallyFilledBlocks", "tierReadBytes", "externalPromptTokens")},
    "localRestoredBlocks": (COUNTERS["locallyFilledBlocks"][0], "operation", "local_deliver"),
    "computedPromptTokens": (COUNTERS["externalPromptTokens"][0], "source", "local_compute"),
    "gpuCachedPromptTokens": (COUNTERS["externalPromptTokens"][0], "source", "local_cache_hit"),
    "promotionAllocationFailures": ("vllm:kv_offload_tiering_promotion_allocation_failures_total", "model_name", "/model"),
}


def prompt(case, variant, length):
    # Each prefix's first token is unique, including the pressure traffic.
    rng = random.Random(f"kvcr-return-v1:{case}:{variant}")
    return [1000 + case * 20 + variant, *(rng.randrange(1500, 16000) for _ in range(length - 1))]


def episode(case, arm):
    length = prefix_lengths(arm)[case]
    prefix = prompt(case, 0, length)
    seeded = prompt(case, 1, length) if arm == "cold" else prefix
    seed = seeded + prompt(case, 2, TAIL_TOKENS)
    churn = [prompt(case, i + 3, CHURN_TOKENS) for i in range(CHURN_COUNT)]
    returning = prefix + prompt(case, 15, TAIL_TOKENS)
    return seed, churn, returning


def prefix_lengths(arm):
    return SELECTIVE_PREFIX_LENGTHS if arm in SELECTIVE_ARM_ORDER else PREFIX_LENGTHS


def delta(before, after):
    return counter_delta(counters(before, OBSERVED_COUNTERS), counters(after, OBSERVED_COUNTERS), OBSERVED_COUNTERS)


def payload(model, tokens):
    return json.dumps({"model": model, "prompt": tokens, "temperature": 0, "seed": 42, "max_tokens": OUTPUT_TOKENS,
                       "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
                       "nvext": {"extra_fields": ["completion_token_ids"]}}, separators=(",", ":")).encode()


def request_prompt(connection, model, tokens):
    body = payload(model, tokens)
    emitted = []
    usage = {}
    observation = request(connection, body, on_tokens=lambda _, ids: emitted.extend(ids), on_usage=usage.update)
    if (observation["finish"] != "length" or len(emitted) != OUTPUT_TOKENS
            or any(type(token) is not int or token < 0 for token in emitted)
            or usage.get("prompt_tokens") != len(tokens) or usage.get("completion_tokens") != OUTPUT_TOKENS):
        raise ValueError(f"Invalid returning-turn stream for {len(tokens)} input tokens")
    return {**observation, "outputIds": emitted, "usage": usage, "payloadSha256": hashlib.sha256(body).hexdigest()}


def snapshot(registry, output, pids, expected, *, slots=G2_SLOTS, allocated=None):
    from prometheus_client import generate_latest

    deadline = monotonic() + 40
    stable_since = monotonic()
    previous = None
    while monotonic() < deadline:
        alive(pids)
        exposition = generate_latest(registry).decode()
        gauges = g2_gauges(exposition)
        observed = counters(exposition, OBSERVED_COUNTERS)
        tokens = sum(sum(observed[key].values()) for key in
                     ("externalPromptTokens", "computedPromptTokens", "gpuCachedPromptTokens"))
        current = (gauges, observed)
        if current != previous:
            stable_since = monotonic()
            previous = current
        primed = gauges and (allocated is None or gauges["local_g2_allocated_slots"] == allocated)
        settle_seconds = 1 if allocated is None else 0
        if (gauges and gauges["local_g2_total_slots"] == slots and not gauges["in_flight_ops"]
                and primed and (expected is None or tokens == expected)
                and monotonic() - stable_since >= settle_seconds):
            output.write_text(exposition)
            return
        if expected is not None and tokens > expected:
            output.write_text(exposition)
            raise ValueError("Unexpected prompt traffic entered the returning-turn worker")
        sleep(0.25 if allocated is None else 0.05)
    output.write_text(exposition)
    raise TimeoutError(f"Timed out waiting for {expected} prompt tokens, {allocated} slots and drained G2 transfers")


def capture(base, port, metrics_dir, output, pids, arm):
    from prometheus_client import CollectorRegistry, multiprocess

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=str(metrics_dir))
    model = wait_model(base, pids)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    total = 0
    try:
        for case in range(len(prefix_lengths(arm))):
            directory = output / f"case-{case}"
            directory.mkdir()
            seed, churn, returning = episode(case, arm)
            setup = []
            for tokens in [seed, *churn]:
                setup.append(request_prompt(connection, model, tokens))
                total += len(tokens)
            (directory / "setup.json").write_text(json.dumps(setup) + "\n")
            snapshot(registry, directory / "before.prom", pids, total)
            probe = request_prompt(connection, model, returning)
            (directory / "request.json").write_text(json.dumps({"case": case, "model": model, "arm": arm, **probe}) + "\n")
            total += len(returning)
            snapshot(registry, directory / "after.prom", pids, total)
    finally:
        connection.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("cold", "restore", "control", "selective"))
    parser.add_argument("base")
    parser.add_argument("port", type=int)
    parser.add_argument("metrics_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("pids", type=int, nargs="+")
    args = parser.parse_args()
    capture(args.base, args.port, args.metrics_dir, args.output, args.pids, args.arm)
