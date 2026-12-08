"""Exercise the profiled affinity override through the Dynamo HTTP frontend with CPU workers."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns, sleep

from affinity_calibration import load_snapshot
from check_affinity_wheels import free_port, log_find, process, wait_for_model, wheel_readback
from pressure import scrape
from probe import ENDPOINT, send, wait_workers


ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "examples/live-mocker-tokenizer"
PROMPT = [35] * 32 + [40]
TOKENS = list(range(22, 30))
BUSY = {"activeRequests": 4, "activePrefillTokens": 243, "activeDecodeBlocks": 20}
IDLE = dict.fromkeys(BUSY, 0)
MAX_AGE_NS = 100_000_000
MIN_SAVINGS_NS = 10_000_000
ORDERS = ("AAABBA", "AABAAB")  # A/A control followed by ABBA or BAAB.


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def profile(stack_id):
    common = {"promptTokens": len(PROMPT), "deviceBlocks": 0}
    return {"schemaVersion": 1, "kind": "dyno-lean-affinity-profile", "stackId": stack_id,
            "servedModel": str(MODEL), "blockSize": 16, "maxAgeNs": MAX_AGE_NS, "minSavingsNs": MIN_SAVINGS_NS,
            "regions": [{**common, **BUSY, "lowerFirstTokenNs": 1_000_000_000, "upperFirstTokenNs": 7_000_000_000},
                        {**common, **IDLE, "lowerFirstTokenNs": 1, "upperFirstTokenNs": 400_000_000}]}


def wait_for_load(base, workers, expected):
    deadline = monotonic_ns() + 1_000_000_000
    while monotonic_ns() < deadline:
        started = monotonic_ns()
        loads = load_snapshot(scrape(base), workers)
        if loads == expected:
            return started, loads
        sleep(0.005)
    raise TimeoutError(f"frontend did not report the intended loads {expected}")


def measure(directory, mode, home_slot, profile_path, stack_id, replay):
    directory.mkdir()
    discovery = directory / "discovery"
    discovery.mkdir()
    os.environ["DYN_FILE_KV"] = str(discovery)
    env = os.environ.copy()
    if mode == "B":
        env.update(DYN_LEAN_AFFINITY_STACK_ID=stack_id, DYN_LEAN_AFFINITY_PROFILE=str(profile_path))

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    options = ["--discovery-backend", "file", "--request-plane", "tcp"]
    mocker = [sys.executable, "-m", "dynamo.mocker", *options, "--model-path", str(MODEL),
              "--endpoint", f"dyn://{ENDPOINT}", "--num-workers", "2", "--speedup-ratio", "1",
              "--decode-speedup-ratio", "0.035", "--max-num-seqs", "1", "--block-size", "16",
              "--response-replay-trace-path", str(replay)]
    frontend = [sys.executable, "-m", "dynamo.frontend", *options, "--http-host", "127.0.0.1", "--http-port", str(port),
                "--router-mode", "kv", "--router-kv-events", "--kv-cache-block-size", "16",
                "--router-temperature", "0", "--router-session-affinity-ttl-secs", "60"]
    front_log = directory / "frontend.log"
    with (process(mocker, env, directory / "mocker.log") as backend,
          process(frontend, env, front_log) as server):
        model = wait_for_model(base, (backend, server), front_log)
        workers = sorted(asyncio.run(wait_workers([backend.pid, server.pid], model, base=base)))
        home, peer = workers[home_slot], workers[1 - home_slot]
        call = partial(send, base=base, model=model, annotations=("output_replay_id:affinity-http",))
        seed = call([4, 8, 16], session="returning", target=home)
        other = call([2, 6, 7], target=peer)
        wait_for_load(base, workers, {home: IDLE, peer: IDLE})
        with ThreadPoolExecutor(max_workers=4) as pool:
            pressure = [pool.submit(call, [20 + index] * 80 + [24], target=home) for index in range(4)]
            started, loads = wait_for_load(base, workers, {home: BUSY, peer: IDLE})
            offered = monotonic_ns()
            returning = call(PROMPT, session="returning")
            background_workers = [future.result().worker_id for future in pressure]
        wait_for_load(base, workers, {home: IDLE, peer: IDLE})
        following = call([8, 3, 6], session="returning")
        result = {"mode": mode, "profileLoaded": log_find(front_log, "Dyno-Lean affinity profile loaded"),
                  "homeSlot": home_slot, "workers": workers, "seedWorker": seed.worker_id,
                  "peerInitWorker": other.worker_id, "backgroundWorkers": background_workers,
                  "busyLoad": loads[home], "idleLoad": loads[peer], "snapshotAgeNs": offered - started,
                  "returnWorker": returning.worker_id, "followingWorker": following.worker_id,
                  "cachedPromptTokens": returning.cached_prompt_tokens, "nativeOutputTokens": returning.native_token_ids,
                  "firstTokenNs": returning.first_token_ns}
        write_json(directory / "arm.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    wheel_dir, output = args.wheel_directory.resolve(), args.output_directory.resolve()
    identity = wheel_readback(wheel_dir / "overlay", wheel_dir, "x86_64")
    output.mkdir()
    for name in list(os.environ):
        if name.startswith("DYN_"):
            del os.environ[name]
    os.environ.update(DYN_DISCOVERY_BACKEND="file", DYN_EVENT_PLANE="zmq", DYN_HOST_IP="127.0.0.1",
                      DYN_EVENT_PLANE_HOST="127.0.0.1", DYN_SYSTEM_PORT="0", DYN_LOG="info",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    replay, profile_path = output / "replay.jsonl", output / "profile.json"
    replay.write_text(json.dumps({"request_id": "affinity-http", "output_length": len(TOKENS),
                                  "output_token_ids": TOKENS}) + "\n")
    stack_id = identity["runtimeWheelSha256"]
    config = profile(stack_id)
    write_json(profile_path, config)
    orders = []
    for home_slot, order in enumerate(ORDERS):
        arms = []
        for index, mode in enumerate(order):
            name = f"{order}-{index + 1}-{mode}"
            result = measure(output / name, mode, home_slot, profile_path, stack_id, replay)
            arms.append(result)
            print(f"{name} first token {result['firstTokenNs'] / 1e6:.3f} ms", flush=True)
        orders.append(arms)
    write_json(output / "receipt.json", {"kind": "deepseek-affinity-http-cpu", "schemaVersion": 1,
                                        **identity, "orders": orders})


if __name__ == "__main__":
    main()
