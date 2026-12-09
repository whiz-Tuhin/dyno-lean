"""Capture a fixed-offer KVCR serving comparison without key-history logging."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from .kvcr_engine_calibration import (
    SLOTS,
    WARMUP,
    alive,
    g2_gauges,
    phase,
    prompt_text,
    wait_model,
)
from .kvcr_g2_single_slot import CHECKER
from .kvcr_serving_pressure import HEX
from .kvcr_smoke import counter_delta, counters
from .live_http_ab import offered_load, percentile

OFFERS = 256
RATE = 32
MAX_CLIENT_LANES = 32
OUTPUT_TOKENS = 2
TTFT_SLO_NS = 500_000_000
RESPONSE_SLO_NS = 1_000_000_000
TIMED_ARMS = {
    "abba": ("parent", "parent", "parent", "candidate", "candidate", "parent"),
    "baab": ("candidate", "parent", "parent", "candidate"),
}


def request_payload(model, index):
    return json.dumps({"model": model, "prompt": prompt_text(index), "temperature": 0, "seed": 42,
                       "max_tokens": OUTPUT_TOKENS, "ignore_eos": True, "stream": True,
                       "stream_options": {"include_usage": True},
                       "nvext": {"extra_fields": ["completion_token_ids"]}}, separators=(",", ":")).encode()


def drained_snapshot(directory, output, pids):
    from prometheus_client import CollectorRegistry, generate_latest, multiprocess

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=str(directory))
    until = time.monotonic() + 120
    last = None
    stable_since = 0.0
    while time.monotonic() < until:
        alive(pids)
        text = generate_latest(registry).decode()
        output.write_text(text)
        capacity = g2_gauges(text)
        if capacity is not None and capacity["local_g2_total_slots"] != SLOTS["steadyEviction"]:
            raise ValueError("Timed run did not serve with the calibrated G2 slot count")
        observed = (capacity, counters(text))
        if observed != last:
            stable_since = time.monotonic()
            last = observed
        if (capacity is not None and capacity["local_g2_free_slots"] == 0 and not capacity["in_flight_ops"]
                and time.monotonic() - stable_since >= 4):
            return observed[1]
        time.sleep(1)
    raise TimeoutError("Timed run never reached a stable, full G2 cache")


def capture(base, port, metrics_dir, output, pids):
    model = wait_model(base, pids)
    warm = phase(base, model, 0, WARMUP)
    (output / "warmup-offers.json").write_text(json.dumps(warm, indent=2) + "\n")
    before = drained_snapshot(metrics_dir, output / "before.prom", pids)
    inputs = [request_payload(model, index) for index in range(WARMUP, WARMUP + OFFERS)]
    hashes = [hashlib.sha256(body).hexdigest() for body in inputs]
    wall, rows = offered_load(port, inputs, MAX_CLIENT_LANES, RATE, token_digests=True)
    (output / "timed-offers.json").write_text(json.dumps({"wallNs": wall, "model": model, "requestSha256": hashes,
                                                        "observations": rows}, indent=2) + "\n")
    after = drained_snapshot(metrics_dir, output / "after.prom", pids)
    delta = counter_delta(before, after)
    (output / "metric-delta.json").write_text(json.dumps(delta, indent=2) + "\n")


def inspect_round(directory, expected_probe, device_count):
    def read(name):
        return json.loads((directory / name).read_bytes())

    if read("probe.json") != expected_probe:
        raise ValueError("A timed round loaded the wrong native runtime or KVCR wheel")
    raw_before, raw_after = ((directory / f"{name}.prom").read_text() for name in ("before", "after"))
    expected_slots = {"local_g2_total_slots": SLOTS["steadyEviction"], "local_g2_allocated_slots": SLOTS["steadyEviction"],
                      "local_g2_free_slots": 0, "in_flight_ops": 0}
    if any(g2_gauges(scrape) != expected_slots for scrape in (raw_before, raw_after)):
        raise ValueError("A timed round did not stay at the calibrated cache occupancy")
    delta = counter_delta(counters(raw_before), counters(raw_after))
    if (delta != read("metric-delta.json") or delta["locallyFilledBlocks"] < SLOTS["steadyEviction"]
            or delta["tierWriteBytes"] <= 0):
        raise ValueError("The measured round did not exercise the calibrated KVCR write path")
    if "TRITON_ATTN" not in (directory / "backend.txt").read_text():
        raise ValueError("The timed worker used a different attention backend")
    captured = read("timed-offers.json")
    wall = captured["wallNs"]
    if type(wall) is not int or wall <= 0 or device_count <= 0:
        raise ValueError("A timed round is missing its wall time or allocated GPU count")
    rows = captured["observations"]
    requests = [hashlib.sha256(request_payload(captured["model"], index)).hexdigest()
                for index in range(WARMUP, WARMUP + OFFERS)]
    if (captured["requestSha256"] != requests or len(rows) != OFFERS
            or [row["ordinal"] for row in rows] != list(range(OFFERS)) or any("error" in row for row in rows)
            or [row["payloadSha256"] for row in rows] != requests
            or any(not HEX.fullmatch(row["outputSha256"]) for row in rows)):
        raise ValueError("Timed offers or exact output evidence are incomplete")
    if max(row["dispatchDelayNs"] for row in rows) > 15_000_000:
        raise ValueError("Client dispatch delay exceeded 15 ms on the fixed-offer run")

    with TemporaryDirectory(prefix="dyno-lean-kvcr-timed-") as temp:
        path = Path(temp) / "ledger.json"
        payload = {"schemaVersion": 1, "kind": "fixed-offer-http", "requests": OFFERS,
                   "outputTokens": OUTPUT_TOKENS, "ttftSloNs": TTFT_SLO_NS, "responseSloNs": RESPONSE_SLO_NS,
                   "observations": rows}
        path.write_text(json.dumps(payload))
        checked = subprocess.run([CHECKER, "check-live-serving", path], capture_output=True, check=True, timeout=12)
        verdict = json.loads(checked.stdout)
    if verdict["status"] != "accepted":
        raise ValueError("Lean rejected the fixed-offer serving ledger")
    qualified = verdict["details"]["qualified"]
    started = rows[-1]["ordinal"] * 1_000_000_000 // RATE
    if wall < started:
        raise ValueError("A round ended before the last offer was scheduled")
    return {"quality": [(row["payloadSha256"], row["outputSha256"]) for row in rows], "qualified": qualified,
            "offerTtftP90Ms": percentile([row["dispatchDelayNs"] + row["ttftNs"] for row in rows], .90),
            "offerCompletionP90Ms": percentile([row["dispatchDelayNs"] + row["elapsedNs"] for row in rows], .90),
            "goodputPerAllocatedGpuSecond": qualified * 1_000_000_000 / (wall * device_count),
            "nativeG2FillBlocks": delta["locallyFilledBlocks"], "nativeTierWriteBytes": delta["tierWriteBytes"],
            "leanVerdict": verdict}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("port", type=int)
    parser.add_argument("metrics_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("pids", type=int, nargs="+")
    args = parser.parse_args()
    capture(args.base, args.port, args.metrics_dir, args.output, args.pids)
