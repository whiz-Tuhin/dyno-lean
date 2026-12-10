"""Exercise configured class deadlines through Dynamo HTTP with one CPU Mocker worker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .live_http_ab import LOOPBACK, fetch, free_port, process, wait_for_model
from .paired_cpu import CHECKER, ROOT, sha256

EXPIRIES = "dynamo_frontend_router_admission_rejected_total"
DEADLINE = 'reason="due_time_passed"'
ACTIVE_PREFILL = "dynamo_frontend_worker_active_prefill_tokens"
BUDGET_MS = 150


def series(port, prefix, label=None):
    metrics = fetch(port, "/metrics").decode("utf-8")
    return [int(float(line.rsplit(" ", 1)[1])) for line in metrics.splitlines()
            if line.startswith(prefix + "{") and (label is None or label in line)]


def offer(port, model, tokens, offer_id):
    payload = json.dumps({"model": model, "prompt": tokens, "max_tokens": 4, "stream": True, "temperature": 0})
    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=25)
    try:
        conn.request("POST", "/v1/completions", body=payload,
                     headers={"Content-Type": "application/json", "X-Request-Id": f"budget-probe-{offer_id}"})
        response = conn.getresponse()
        body = response.read().decode("utf-8")
        deadline = response.status == 429 and json.loads(body).get("message") == "request deadline exceeded"
        return {"offerId": offer_id, "status": response.status, "done": "data: [DONE]" in body,
                "deadlineExceeded": deadline}
    finally:
        conn.close()


def wait_for_busy_prefill(port, anchor):
    stop = time.monotonic() + 8
    while not (active := sum(series(port, ACTIVE_PREFILL))):
        if anchor.done() or time.monotonic() >= stop:
            raise RuntimeError("the one-worker prefill never became busy")
        time.sleep(0.005)
    return active


@contextmanager
def stack(directory, server_env, worker_env, model_path, enabled, response_replay=None):
    directory.mkdir()
    discovery = directory / "discovery"
    discovery.mkdir()
    file_discovery = {"DYN_FILE_KV": str(discovery)}
    policy = directory / "policy.yaml"
    policy.write_text(
        "default_policy_class: latency\npolicy_classes:\n  - name: latency\n"
        f"    queue_policy: edf\n    quantum: 1\n    slo_ttft_ms: {BUDGET_MS}\n"
        f"    controlled_delay: {str(enabled).lower()}\n    prefill_busy_threshold_frac: 0.0\n"
    )
    port = free_port()
    common = [sys.executable, "-B", "-m"]
    transports = ["--discovery-backend", "file", "--request-plane", "tcp"]
    mocker = [*common, "dynamo.mocker", *transports, "--model-path", str(model_path),
              "--endpoint", "dyn://dynamo.backend.generate", "--num-workers", "1",
              "--speedup-ratio", "0.04", "--max-num-seqs", "1", "--block-size", "16"]
    if response_replay is not None:
        mocker.extend(("--response-replay-trace-path", str(response_replay)))
    frontend = [*common, "dynamo.frontend", *transports, "--http-host", LOOPBACK,
                "--http-port", str(port), "--router-mode", "kv", "--kv-cache-block-size", "16",
                "--router-policy-config", str(policy)]
    with (process(mocker, {**worker_env, **file_discovery, "DYN_SYSTEM_PORT": "0"}, directory / "worker.log") as worker,
          process(frontend, {**server_env, **file_discovery}, directory / "frontend.log") as server):
        yield port, wait_for_model(port, (worker, server), timeout=15), server.pid, sha256(policy)


def arm(out, env, model_path, enabled):
    directory = out / ("enabled" if enabled else "disabled")
    with (stack(directory, env, env, model_path, enabled) as (port, model, _, policy_sha),
          ThreadPoolExecutor(max_workers=8) as pool):
        before = sum(series(port, EXPIRIES, DEADLINE))
        anchor = pool.submit(offer, port, model, [16] * 512, 0)
        active = wait_for_busy_prefill(port, anchor)
        contenders = [pool.submit(offer, port, model, [16 + index] * 64, index) for index in range(1, 7)]
        offers = [item.result(timeout=25) for item in contenders]
        finished = anchor.result(timeout=25)
        after = sum(series(port, EXPIRIES, DEADLINE))
    return {"controlledDelay": enabled, "activePrefillTokens": active, "anchor": finished,
            "contenders": offers, "dueTimePassedCount": after - before, "policySha256": policy_sha}


def native_environment(native, pythonpath):
    env = {key: value for key, value in os.environ.items() if not key.startswith("DYN_")}
    env.update(DYN_EVENT_PLANE="zmq", DYN_HOST_IP=LOOPBACK, DYN_EVENT_PLANE_HOST=LOOPBACK,
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DYN_LOG="error",
               PYTHONPATH=os.pathsep.join((str(native), pythonpath)))
    expected = native / "dynamo/_core.abi3.so"
    loaded = subprocess.check_output([sys.executable, "-c", "import dynamo._core as c; print(c.__file__)"],
                                     env=env, text=True).strip()
    if Path(loaded).resolve() != expected.resolve():
        raise ValueError(f"expected native module {expected}, loaded {loaded}")
    return env, sha256(expected)


def run(out, native, pythonpath, model):
    out.mkdir()
    env, native_sha = native_environment(native, pythonpath)
    observations = {"kind": "admission-budget-http-observations", "schemaVersion": 1,
                    "arms": [arm(out, env, model, enabled) for enabled in (True, False)]}
    evidence = out / "observations.json"
    evidence.write_text(json.dumps(observations, indent=2) + "\n")
    checked = subprocess.run([CHECKER, "check-admission-budget-http", evidence], capture_output=True,
                            text=True, timeout=10)
    verdict = json.loads(checked.stdout)
    checked.check_returncode()
    receipt = {"kind": "dynamo-admission-budget-http", "schemaVersion": 1,
               "measurementScope": "Stock Dynamo HTTP admission with one CPU Mocker worker and two fresh starts",
               "nativeSha256": native_sha, "sloTtftMs": BUDGET_MS, "observations": observations,
               "leanVerdict": verdict}
    (out / "results.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(checked.stdout, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True, help="root of the baseline dynamo package overlay")
    parser.add_argument("--pythonpath", required=True, help="paths for the matching Dynamo Python sources")
    parser.add_argument("--model", type=Path, default=ROOT / "examples/live-mocker-tokenizer")
    args = parser.parse_args()
    run(args.output.resolve(), args.native.resolve(), args.pythonpath, args.model.resolve())


if __name__ == "__main__":
    main()
