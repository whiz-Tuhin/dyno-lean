"""Drive a real Dynamo/vLLM worker across two verified G2 occupancy windows."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError

from .kvcr_serving_pressure import HISTORY, read_history, witness
from .kvcr_smoke import LABEL, SAMPLE, call

WARMUP = 20
MEASURED = 32
CONCURRENCY = 4
SLOTS = {"headroom": 1024, "steadyEviction": 32}
GAUGE = "vllm:kvcr_state"
CAPACITY_RESOURCES = {"local_g2_total_slots", "local_g2_allocated_slots", "local_g2_free_slots", "in_flight_ops"}


def g2_gauges(exposition):
    gauges = {}
    for line in exposition.splitlines():
        match = SAMPLE.fullmatch(line)
        if not match or match[1] != GAUGE:
            continue
        resource = dict(LABEL.findall(match[2])).get("resource")
        if resource not in CAPACITY_RESOURCES:
            continue
        value = float(match[3])
        if resource in gauges or not value.is_integer() or value < 0:
            raise ValueError(f"Ambiguous or invalid single-engine resource {resource}")
        gauges[resource] = int(value)
    if not CAPACITY_RESOURCES <= gauges.keys():
        return None
    if gauges["local_g2_free_slots"] + gauges["local_g2_allocated_slots"] != gauges["local_g2_total_slots"]:
        raise ValueError("Native G2 gauge violated slot conservation")
    return gauges


def alive(pids):
    for pid in pids:
        os.kill(pid, 0)


def wait_model(base, pids):
    until = time.monotonic() + 240
    while time.monotonic() < until:
        alive(pids)
        try:
            models = call(base, "/v1/models")["data"]
            if len(models) == 1:
                return models[0]["id"]
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(1)
    raise TimeoutError("Dynamo did not register the calibration model")


def prompt_text(index):
    tag = hashlib.sha256(f"kvcr-engine-calibration:{index}".encode()).hexdigest()
    return tag + "\n" + "Read this test document, retain its marker, and reply ready. " * 55


def phase(base, model, start, count):
    def submit(index):
        prompt = prompt_text(index)
        payload = {"model": model, "prompt": prompt, "temperature": 0, "seed": 42, "max_tokens": 2, "ignore_eos": True}
        result = call(base, "/v1/completions", payload)
        choice = result["choices"][0]
        usage = result["usage"]
        if (choice["finish_reason"] != "length" or usage["completion_tokens"] != 2
                or usage["prompt_tokens"] < 128 or not choice["text"]):
            raise ValueError(f"Request {index} did not complete the frozen calibration offer")
        return {"offer": index, "promptSha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "outputSha256": hashlib.sha256(choice["text"].encode()).hexdigest(), "usage": usage}

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        return list(executor.map(submit, range(start, start + count)))


def checkpoint(metrics_dir, log, output, slots, pids, min_sequence):
    from prometheus_client import CollectorRegistry, generate_latest, multiprocess

    # Dynamo's merged HTTP registry can expose the same worker gauges twice.
    # Open the isolated directory created for this arm through one registry.
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=str(metrics_dir))
    deadline = time.monotonic() + 100
    previous = None
    since = None
    while time.monotonic() < deadline:
        alive(pids)
        exposition = generate_latest(registry).decode()
        output.with_suffix(".prom").write_text(exposition)
        gauges = g2_gauges(exposition)
        raw = log.read_text() if log.is_file() else ""
        # A concurrent writer may leave a partial tail line between scrapes.
        raw = raw[:raw.rfind("\n") + 1]
        agents = {match[2] for line in raw.splitlines() if (match := HISTORY.search(line))}
        if len(agents) > 1:
            raise ValueError("Calibration requires one KVCR cache owner")
        if gauges and agents:
            if gauges["local_g2_total_slots"] != slots:
                raise ValueError(f"Expected {slots} native G2 slots, saw {gauges['local_g2_total_slots']}")
            [agent] = agents
            owner, rows = read_history(raw, agent)
            current = (owner, rows[-1]["sequence"], gauges)
            if current != previous:
                previous, since = current, time.monotonic()
            elif current[1] > min_sequence and not gauges["in_flight_ops"] and time.monotonic() - since >= 4:
                result = {"owner": owner, "through": current[1], "allocated": gauges["local_g2_allocated_slots"]}
                output.with_suffix(".json").write_text(json.dumps({**result, "gauges": gauges}, indent=2) + "\n")
                return result, raw
        time.sleep(1)
    raise TimeoutError(f"KVCR did not produce a stable drained snapshot: {previous}")


def calibrate(profile, base, metrics_dir, log, output, pids):
    slots = SLOTS[profile]
    model = wait_model(base, pids)
    warmup = phase(base, model, 0, WARMUP)
    (output / "warmup-offers.json").write_text(json.dumps(warmup, indent=2) + "\n")
    before, _ = checkpoint(metrics_dir, log, output / "before", slots, pids, 0)
    measured = phase(base, model, WARMUP, MEASURED)
    (output / "measured-offers.json").write_text(json.dumps(measured, indent=2) + "\n")
    after, raw = checkpoint(metrics_dir, log, output / "after", slots, pids, before["through"])
    if before["owner"] != after["owner"]:
        raise ValueError("Native KVCR restarted between snapshots")
    replay = witness(raw, before["owner"]["agent"], slots, before, after, profile == "steadyEviction")
    (output / "pressure-witness.json").write_text(json.dumps(replay, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=tuple(SLOTS))
    parser.add_argument("base")
    parser.add_argument("metrics", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("pids", type=int, nargs="+")
    args = parser.parse_args()
    calibrate(args.profile, args.base, args.metrics, args.history, args.output, args.pids)
