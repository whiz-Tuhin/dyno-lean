"""Replay the two unstable output prompts with controlled cache and batch factors."""

import argparse
import http.client
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path
from threading import Barrier

from .kvcr_engine_calibration import wait_model
from .kvcr_loaded_restore import G2_SLOTS, inputs
from .kvcr_returning_turn import BLOCK_TOKENS, request_prompt, snapshot

COHORTS = ((33, 2), (97, 5))
ARMS = ("cold-solo", "warm-solo", "cold-pair", "warm-pair", "warm-pair", "cold-pair", "warm-solo", "cold-solo")
ROUNDS = tuple(f"{arm}-{i}" for i, arm in enumerate(ARMS, 1))


def setup_inputs():
    widths, seeds, churn, returning = inputs()
    return widths, [seeds[i] for cohort in COHORTS for i in cohort] + churn, returning


def capture(base, port, metrics, destination, pids, arm):
    from prometheus_client import CollectorRegistry, multiprocess

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=str(metrics))
    model = wait_model(base, pids)
    _, setup, returning = setup_inputs()
    input_tokens = 0
    occupied = 0
    seeded = []
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=25)) as connection:
        for tokens in setup:
            seeded.append(request_prompt(connection, model, tokens))
            input_tokens += len(tokens)
            occupied += len(tokens) // BLOCK_TOKENS
            snapshot(registry, destination / "before.prom", pids, input_tokens, slots=G2_SLOTS, allocated=occupied)
    (destination / "setup.json").write_text(json.dumps(seeded) + "\n")
    def issue(offer, ready=None):
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=25)) as connection:
            if ready is not None:
                connection.connect()
                ready.wait(timeout=10)
            row = request_prompt(connection, model, returning[offer])
        return {"ordinal": offer, **row}

    cohorts = []
    for index, members in enumerate(COHORTS):
        if arm.endswith("pair"):
            read_together = partial(issue, ready=Barrier(len(members)))
            with ThreadPoolExecutor(max_workers=len(members)) as workers:
                observations = list(workers.map(read_together, members))
        else:
            observations = [issue(offer) for offer in members]
        input_tokens += sum(len(returning[offer]) for offer in members)
        snapshot(registry, destination / f"cohort-{index}.prom", pids, input_tokens, slots=G2_SLOTS)
        cohorts.append(observations)
    (destination / "cohorts.json").write_text(json.dumps({"arm": arm, "model": model, "cohorts": cohorts}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=tuple(dict.fromkeys(ARMS)))
    parser.add_argument("base")
    parser.add_argument("port", type=int)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("pids", type=int, nargs="+")
    args = parser.parse_args()
    capture(args.base, args.port, args.metrics, args.destination, args.pids, args.arm)
