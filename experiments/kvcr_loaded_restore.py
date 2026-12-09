"""Run identical seeded returning prefixes at fixed offered load."""

import argparse
import hashlib
import http.client
import json
import random
from pathlib import Path

from .kvcr_engine_calibration import wait_model
from .kvcr_returning_turn import (
    CHURN_COUNT,
    CHURN_TOKENS,
    TAIL_TOKENS,
    payload,
    prompt,
    request_prompt,
    snapshot,
)
from .live_http_ab import offered_load

RATES = (32, 96)
PREFIXES = (256, 768, 1024)
OFFERS = 120
G2_SLOTS = 2048
MAX_CLIENTS = 64
TTFT_SLO_NS = 100_000_000
COMPLETION_SLO_NS = 250_000_000
ARM_ORDER = ("control", "control", "control", "selective", "selective", "control")


def inputs():
    order = list(PREFIXES) * (OFFERS // len(PREFIXES))
    random.Random(82413).shuffle(order)
    seeds = []
    returning = []
    for i, length in enumerate(order):
        # Chained hashes begin with a unique first token for each conversation.
        prefix = prompt(i, 0, length)
        seeds.append(prefix + prompt(i, 1, TAIL_TOKENS))
        returning.append(prefix + prompt(i, 2, TAIL_TOKENS))
    churn = [prompt(OFFERS, i + 3, CHURN_TOKENS) for i in range(CHURN_COUNT)]
    return order, seeds, churn, returning


def capture(base, port, metrics_dir, output, pids, rate):
    from prometheus_client import CollectorRegistry, multiprocess

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=str(metrics_dir))
    model = wait_model(base, pids)
    widths, seeds, churn, returning = inputs()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        setup = [request_prompt(connection, model, tokens) for tokens in [*seeds, *churn]]
    finally:
        connection.close()
    (output / "setup.json").write_text(json.dumps(setup) + "\n")
    input_tokens = sum(len(tokens) for tokens in [*seeds, *churn])
    snapshot(registry, output / "before.prom", pids, input_tokens, slots=G2_SLOTS)
    requests = [payload(model, tokens) for tokens in returning]
    wall, rows = offered_load(port, requests, MAX_CLIENTS, rate, token_digests=True)
    (output / "loaded-offers.json").write_text(json.dumps({
        "model": model, "offeredRps": rate, "prefixWidths": widths, "wallNs": wall,
        "requestSha256": [hashlib.sha256(body).hexdigest() for body in requests], "observations": rows,
    }) + "\n")
    expected = None if any("error" in row for row in rows) else input_tokens + sum(map(len, returning))
    snapshot(registry, output / "after.prom", pids, expected, slots=G2_SLOTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", type=int, choices=RATES)
    parser.add_argument("base")
    parser.add_argument("port", type=int)
    parser.add_argument("metrics_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("pids", type=int, nargs="+")
    args = parser.parse_args()
    capture(args.base, args.port, args.metrics_dir, args.output, args.pids, args.rate)
