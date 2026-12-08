"""Observe serving pressure and native vLLM counters on the sealed DeepSeek GB300 stack."""

import asyncio
from functools import partial
import json
from math import isfinite
import sys
from time import monotonic_ns

from pressure import audit, scrape, timed_request
from probe import BASE, OUTPUT, WORKER_ARGS, send, wait_workers


WORKER_PORTS = (8081, 8082)
METRICS = {
    "completed": "vllm:request_success_total",
    "waiting": "vllm:num_requests_waiting",
    "running": "vllm:num_requests_running",
}


def engine_stats(port):
    started = monotonic_ns()
    series = scrape(f"http://127.0.0.1:{port}")
    seen = monotonic_ns()
    observed = {}
    for name, metric in METRICS.items():
        samples = {}
        for sample in series:
            if sample.name == metric:
                samples.setdefault(tuple(sorted(sample.labels.items())), set()).add(sample.value)
        if not samples or any(len(values) != 1 for values in samples.values()):
            observed[name] = None
            continue
        values = [next(iter(value)) for value in samples.values()]
        observed[name] = int(sum(values)) if all(isfinite(v) and v >= 0 and v == int(v) for v in values) else None
    return {"port": port, "startedNs": started, "seenNs": seen, **observed}


def identify_workers(workers, send_request):
    # Warm both native metric registries before measuring completion-counter deltas.
    for worker in workers:
        send_request([20] * 129, target=worker)
    witnesses = []
    for worker in workers:
        for _ in range(2):
            before = [engine_stats(port) for port in WORKER_PORTS]
            route = send_request([21] * 129, target=worker).worker_id
            after = [engine_stats(port) for port in WORKER_PORTS]
            deltas = [b["completed"] - a["completed"] if None not in (a["completed"], b["completed"]) else None
                      for a, b in zip(before, after)]
            witnesses.append({"targetWorkerId": worker, "responseWorkerId": route, "before": before, "after": after})
            if route != worker or None in deltas or min(deltas) != 0 or max(deltas) <= 0:
                return {}, witnesses
            witnesses[-1]["port"] = WORKER_PORTS[deltas.index(max(deltas))]
        if witnesses[-2]["port"] != witnesses[-1]["port"]:
            return {}, witnesses
    ports = {row["targetWorkerId"]: row["port"] for row in witnesses}
    return (ports if set(ports.values()) == set(WORKER_PORTS) else {}), witnesses


def same_worker_cache_controls(workers, send_request):
    controls = []
    for index, worker in enumerate(workers * 2):
        tokens = [46 + index] * 512 + [32]
        cold = timed_request(send_request, tokens, worker)
        warm = timed_request(send_request, tokens, worker)
        controls.append({"targetWorkerId": worker, "cold": cold, "warm": warm})
    return controls


def main():
    argv = json.loads(WORKER_ARGS.read_text())
    model = argv[argv.index("--served-model-name") + 1]
    workers = sorted(asyncio.run(wait_workers([int(arg) for arg in sys.argv[1:]], model)))
    send_request = partial(send, model=model)
    try:
        ports, witnesses = identify_workers(workers, send_request)
    except (OSError, ValueError) as error:
        ports, witnesses = {}, [{"error": str(error)}]

    def observe_engine():
        try:
            return [{"workerId": worker, **engine_stats(port)} for worker, port in ports.items()]
        except (OSError, ValueError) as error:
            return [{"error": str(error)}]

    (OUTPUT / "engine-identity.json").write_text(json.dumps(witnesses, indent=2) + "\n")
    controls = same_worker_cache_controls(workers, send_request)
    (OUTPUT / "same-worker-cache-controls.json").write_text(json.dumps(controls, indent=2) + "\n")
    # Four 32 Ki-token offers exceed the unchanged 8 Ki-token prefill budget of the selected engine.
    result = audit(workers, send_request, base=BASE, background_tokens=32_769, probe_tokens=8193,
                   observe_engine=observe_engine)
    receipt = {"servedModel": model, "engineWorkerPortWitnesses": witnesses, "sameWorkerCacheControls": controls,
               "backgroundPromptTokens": 32_769, "matchedProbePromptTokens": 8193, **result}
    (OUTPUT / "checked.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
