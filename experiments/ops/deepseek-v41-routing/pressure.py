"""Check pressure in the frontend that actually dispatches both pinned requests."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import isfinite
from time import monotonic_ns, sleep
from urllib.request import urlopen

from prometheus_client.parser import text_string_to_metric_families


SAMPLE_BUDGET_NS = 100_000_000
PREFILL_TOKENS = "dynamo_frontend_worker_active_prefill_tokens"


def scrape(base):
    with urlopen(base + "/metrics", timeout=3) as response:
        body = response.read().decode()
    return [sample for family in text_string_to_metric_families(body) for sample in family.samples]


def snapshot(base, workers):
    started = monotonic_ns()
    samples = scrape(base)
    seen = monotonic_ns()
    rows = []
    for sample in samples:
        if sample.name != PREFILL_TOKENS or sample.labels.get("worker_type") != "decode":
            continue
        worker_id = int(sample.labels["worker_id"])
        if worker_id not in workers:
            continue
        value = sample.value
        if not isfinite(value) or value < 0 or value != int(value):
            raise ValueError(f"Invalid prefill-token gauge for worker {worker_id}: {value}")
        rows.append({"workerId": worker_id, "rank": int(sample.labels["dp_rank"]), "prefillTokens": int(value)})
    return {"startedNs": started, "seenNs": seen, "workers": sorted(rows, key=lambda row: row["workerId"])}


def wait_for_pressure(base, workers, busy=None):
    deadline = monotonic_ns() + 5_000_000_000
    while True:
        observed = snapshot(base, workers)
        rows = observed["workers"]
        if [row["workerId"] for row in rows] == workers and all(
            row["rank"] == 0 and (row["prefillTokens"] > 0) == (row["workerId"] == busy)
            for row in rows
        ):
            return observed
        if monotonic_ns() >= deadline:
            return observed
        sleep(0.01)


def timed_request(send_request, tokens, worker):
    offered = monotonic_ns()
    response = send_request(tokens, target=worker)
    return {"offeredNs": offered, "workerId": response.worker_id, "firstTokenNs": response.first_token_ns,
            "cachedPromptTokens": response.cached_prompt_tokens, "nativeOutputSha256": response.native_output_sha256}


def audit(workers, send_request, *, base, background_tokens=81, probe_tokens=81, observe_engine=None):
    for worker in workers:
        if send_request([21] * 17, target=worker).worker_id != worker:
            raise ValueError("Initialization did not reach the targeted worker")
    cases = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index, loaded in enumerate(workers * 2):
            idle = workers[1 - index % 2]
            before = wait_for_pressure(base, workers)
            background = [pool.submit(send_request, [26 + 4 * index + offset] * (background_tokens - 1) + [33 + index],
                                      target=loaded) for offset in range(4)]
            during = wait_for_pressure(base, workers, busy=loaded)
            prompt = [16 + index] * (probe_tokens - 1) + [32]
            busy_probe = pool.submit(timed_request, send_request, prompt, loaded)
            idle_probe = pool.submit(timed_request, send_request, prompt, idle)
            native = observe_engine() if observe_engine else None
            pressure = [request.result().worker_id for request in background]
            cases.append({"loadedWorkerId": loaded, "loadedProbe": busy_probe.result(), "idleProbe": idle_probe.result(),
                          "promptSha256": sha256(json.dumps(prompt).encode()).hexdigest(),
                          "backgroundWorkers": pressure, "before": before, "during": during,
                          "after": wait_for_pressure(base, workers), "engineSampleAroundOffers": native})
    return {"schemaVersion": 1, "kind": "dynamo-frontend-pressure-audit", "workerIds": workers,
            "sampleBudgetNs": SAMPLE_BUDGET_NS, "cases": cases}
