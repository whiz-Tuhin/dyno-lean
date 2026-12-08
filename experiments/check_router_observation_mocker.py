"""Compare booking and cache observations from two real Dynamo router instances."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .check_affinity_mocker import CHECKER, ROOT
from .live_http_ab import LOOPBACK, free_port, process


ENDPOINT = "dynamo.backend.generate"
ROUTER_BLOCK_SIZE = 16
OUTPUT_TOKENS = 8


async def wait_for(check, description):
    try:
        async with asyncio.timeout(10):
            while True:
                if value := await check():
                    return value
                await asyncio.sleep(0.015)
    except TimeoutError as error:
        raise TimeoutError(description) from error


async def observe(runtime, model):
    from dynamo.llm import KvRouter, KvRouterConfig

    endpoint = runtime.endpoint(ENDPOINT)
    client = await endpoint.client()

    async def discovered():
        members = sorted(client.instance_ids())
        return members if len(members) == 2 else None

    members = await wait_for(discovered, "waiting for two worker registrations")
    config = KvRouterConfig(use_kv_events=True, router_replica_sync=False)
    serving = await asyncio.to_thread(KvRouter, endpoint, ROUTER_BLOCK_SIZE, config)
    observer = await asyncio.to_thread(KvRouter, endpoint, ROUTER_BLOCK_SIZE, config)

    def ordered(rows, count):
        return [[row["worker_id"], row["dp_rank"], row[count]] for row in
                sorted(rows, key=lambda row: (row["worker_id"], row["dp_rank"]))]

    async def active(router):
        return ordered(await router.get_potential_loads([]), "active_requests")

    async def overlap(router, tokens):
        result = await router.get_overlap_scores(tokens, include_shared=False)
        return ordered(result["workers"], "device_blocks")

    async def send(worker, tokens):
        stream = await serving.generate(token_ids=tokens, model=model, stop_conditions={"max_tokens": OUTPUT_TOKENS},
                                        worker_id=worker, dp_rank=0)
        tokens_received = 0
        async for row in stream:
            tokens_received += len(row.get("token_ids") or [])
        return tokens_received

    async def bookings():
        return await asyncio.gather(active(serving), active(observer))

    async def quiet():
        sample = await bookings()
        return sample if sample == [[[worker, 0, 0] for worker in members]] * 2 else None

    cases = []
    for case, target in enumerate(members * 2):
        prompt = [16 + case] * 48 + [32]
        seeded = await send(target, prompt)

        async def cache():
            return await asyncio.gather(overlap(serving, prompt), overlap(observer, prompt))

        async def warmed():
            sample = await cache()
            return sample if sample == [[[worker, 0, 3 * (worker == target)] for worker in members]] * 2 else None

        async def busy():
            sample = await bookings()
            return sample if [target, 0, 4] in sample[0] else None

        cache_before = await wait_for(warmed, "both indexes see the seeded prefix")
        before = await wait_for(quiet, "both routers start idle")
        async with asyncio.TaskGroup() as group:
            offers = [group.create_task(send(target, [26 + offset] * 80 + [33 + case])) for offset in range(4)]
            during = await wait_for(busy, "serving router sees the four pinned offers")
            cache_during = await cache()
            still_busy = await bookings()
        cases.append({"target": target, "activeBefore": before, "activeDuring": during,
                      "activeAfterCacheRead": still_busy,
                      "activeAfter": await wait_for(quiet, "bookings drain"), "cacheBefore": cache_before,
                      "cacheDuring": cache_during, "outputTokenCounts": [seeded, *(offer.result() for offer in offers)]})

    return {"schemaVersion": 1, "kind": "dynamo-router-local-observation", "routerReplicaSync": False,
            "workerIds": members, "cases": cases}


async def run_router(model):
    from dynamo.runtime import DistributedRuntime

    runtime = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp", event_plane="zmq")
    try:
        return await observe(runtime, model)
    finally:
        runtime.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output.resolve()
    discovery = output / "discovery"
    discovery.mkdir(parents=True)
    env = {key: value for key, value in os.environ.items() if not key.startswith("DYN_")}
    env.update(DYN_FILE_KV=str(discovery), DYN_EVENT_PLANE="zmq", DYN_HOST_IP=LOOPBACK,
               DYN_EVENT_PLANE_HOST=LOOPBACK, DYN_LOG="warn", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.clear()
    os.environ.update(env)
    model = str(ROOT / "examples/live-mocker-tokenizer")
    mocker = [sys.executable, "-m", "dynamo.mocker", "--discovery-backend", "file", "--request-plane", "tcp",
              "--model-path", model, "--endpoint", f"dyn://{ENDPOINT}", "--num-workers", "2",
              "--speedup-ratio", "10", "--decode-speedup-ratio", "0.01", "--max-num-seqs", "1",
              "--block-size", str(ROUTER_BLOCK_SIZE), "--zmq-kv-events-ports", f"{free_port()},{free_port()}"]
    with process(mocker, {**env, "DYN_SYSTEM_PORT": "0"}, output / "worker.log"):
        receipt = asyncio.run(run_router(model))
    path = output / "receipt.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    checked = subprocess.run([CHECKER, "check-router-local-observation", path], capture_output=True, text=True, timeout=10)
    from dynamo import _core
    with Path(_core.__file__).open("rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    verdict = json.loads(checked.stdout)
    result = {"kind": "dynamo-cpu-mocker-router-local-observation", "nativeSha256": digest,
              "receipt": receipt, "leanVerdict": verdict}
    (output / "results.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(checked.stdout, end="")
    checked.check_returncode()


if __name__ == "__main__":
    main()
