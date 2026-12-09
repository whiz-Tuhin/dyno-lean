"""Replay one fixed mix of disk-resident and cold offers at load."""

import argparse
from contextlib import closing
import hashlib
import http.client
import json
from pathlib import Path
import random
from time import monotonic, sleep

from .kvcr_engine_calibration import alive, wait_model
from .kvcr_g3_returning_turn import G2_SLOTS, history, key_evidence
from .kvcr_loaded_restore import COMPLETION_SLO_NS, LARGE_PRIMARY_BYTES, MAX_CLIENTS, TTFT_SLO_NS
from .kvcr_returning_turn import (BLOCK_TOKENS, CHURN_COUNT, CHURN_TOKENS, TAIL_TOKENS,
                                  payload, prompt, request_prompt, snapshot)
from .live_http_ab import offered_load

RATE = 96
RATES = (32, RATE, 192)
OFFERS = 120
G3_SLOTS = 1536
ARMS = ("restore", "restore", "restore", "skip", "skip", "restore")
GATE_REQUEST = prompt(OFFERS + 1, 0, 96)


def inputs():
    widths = [0, 256, 0, 768] * (OFFERS // 4)
    random.Random(32913).shuffle(widths)
    seeds, offers = {}, []
    for ordinal, width in enumerate(widths):
        prefix = prompt(ordinal, 0, width if width else 256)
        if width:
            seeds[ordinal] = prefix + prompt(ordinal, 1, TAIL_TOKENS)
        offers.append(prefix + prompt(ordinal, 2, TAIL_TOKENS))
    churn = [prompt(OFFERS, i + 3, CHURN_TOKENS) for i in range(CHURN_COUNT)]
    return widths, seeds, churn, offers


def last_event(rows):
    return rows[-1]["sequence"] if rows else 0


def after_seed(path, pids, before, blocks):
    deadline = monotonic() + 45
    while monotonic() < deadline:
        alive(pids)
        rows = history(path)
        stored = {key for row in rows if row["sequence"] > before and row["tier"] == "DRAM"
                  and row["event"] == "inventory_accepted" and row["reason"] == "stored" for key in row["keys"]}
        if len(stored) == blocks:
            return last_event(rows)
        if len(stored) > blocks:
            raise ValueError("KVCR admitted unexpected keys during a seed request")
        sleep(.035)
    raise TimeoutError(f"Expected {blocks} seed keys to land in G2")


def disk_seeds(rows, primed, widths, after_churn):
    returning = {index for index, width in enumerate(widths) if width}
    if set(primed) != returning:
        raise ValueError("The disk priming ledger dropped a returning offer")
    result = {index: key_evidence(rows, first, last, after_churn, widths[index])
              for index, (first, last) in primed.items()}
    claimed = [key for keys in result.values() for key in keys]
    if len(claimed) != len(set(claimed)):
        raise ValueError("Different returning offers have the same primed key")
    return result


def capture(base, port, metrics_dir, output, pids, arm, rate=RATE):
    from prometheus_client import CollectorRegistry, multiprocess

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=str(metrics_dir))
    model = wait_model(base, pids)
    widths, seeds, churn, offers = inputs()
    log = output / "history.log"
    gate = output / "end-history.request"
    setup, primed = [], {}
    prompt_tokens = 0
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=45)) as connection:
        sequence = last_event(history(log))
        for ordinal, seed in seeds.items():
            setup.append(request_prompt(connection, model, seed)["payloadSha256"])
            prompt_tokens += len(seed)
            count = widths[ordinal] // BLOCK_TOKENS
            ready = after_seed(log, pids, sequence, count)
            primed[ordinal] = (sequence, ready)
            sequence = ready
        for tokens in churn:
            setup.append(request_prompt(connection, model, tokens)["payloadSha256"])
            prompt_tokens += len(tokens)
        snapshot(registry, output / "churned.prom", pids, prompt_tokens, slots=G2_SLOTS)
        prehistory = history(log)
        resident = disk_seeds(prehistory, primed, widths, last_event(prehistory))

        gate.touch(exist_ok=False)
        setup.append(request_prompt(connection, model, GATE_REQUEST)["payloadSha256"])
        prompt_tokens += len(GATE_REQUEST)
        ack = json.loads(gate.with_suffix(".ack").read_bytes())
        if ack["through"] != last_event(history(log)) or ack["through"] != last_event(prehistory):
            raise ValueError("The history gate did not seal the verified priming window")
        snapshot(registry, output / "before.prom", pids, prompt_tokens, slots=G2_SLOTS)
        (output / "priming.json").write_text(json.dumps({"checkpoints": primed, "diskKeysByOffer": resident,
                                                        "setupSha256": setup, "historyThrough": ack["through"]}) + "\n")

    requests = [payload(model, tokens) for tokens in offers]
    wall, rows = offered_load(port, requests, MAX_CLIENTS, rate, token_digests=True, capture_token_ids=True)
    (output / "loaded-offers.json").write_text(json.dumps({"arm": arm, "model": model, "offeredRps": rate,
        "prefixWidths": widths, "wallNs": wall, "requestSha256": [hashlib.sha256(row).hexdigest() for row in requests],
        "observations": rows}) + "\n")
    expected = None if any("error" in row for row in rows) else prompt_tokens + sum(map(len, offers))
    snapshot(registry, output / "after.prom", pids, expected, slots=G2_SLOTS)
    if last_event(history(log)) != ack["through"]:
        raise ValueError("KVCR history logging ran during the timed offers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("restore", "skip"))
    parser.add_argument("base")
    parser.add_argument("port", type=int)
    parser.add_argument("metrics_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("pids", type=int, nargs="+")
    parser.add_argument("--rate", type=int, choices=RATES, default=RATE)
    args = parser.parse_args()
    capture(args.base, args.port, args.metrics_dir, args.output, args.pids, args.arm, args.rate)
