"""Collect disjoint, slot-balanced TTFT probes for the affinity cost verifier."""

import asyncio
from functools import partial
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import sys
from time import monotonic_ns

from calibrate_pressure import identify_workers
from pressure import scrape
from probe import BASE, ENDPOINT, OUTPUT, WORKER_ARGS, send, wait_workers


GAUGES = {
    "dynamo_frontend_worker_active_requests": "activeRequests",
    "dynamo_frontend_worker_active_prefill_tokens": "activePrefillTokens",
    "dynamo_frontend_worker_active_decode_blocks": "activeDecodeBlocks",
}
BLOCK_SIZE = 128
PROBE_TOKENS = 8193


def load_snapshot(samples, workers):
    aliases = {worker: {str(worker), f"{worker:x}", f"{worker:016x}"} for worker in workers}
    rows = {worker: {field: {} for field in GAUGES.values()} for worker in workers}
    for sample in samples:
        field = GAUGES.get(sample.name)
        if field is None or sample.labels.get("dp_rank") != "0":
            continue
        matches = [worker for worker, names in aliases.items() if sample.labels.get("worker_id") in names]
        if not matches:
            continue
        if len(matches) != 1:
            raise ValueError("ambiguous frontend worker ID in calibration metrics")
        value = sample.value
        if not isfinite(value) or value < 0 or value != int(value):
            raise ValueError("invalid frontend load gauge")
        phase = sample.labels.get("request_phase") if field == "activeRequests" else None
        record = rows[matches[0]][field]
        if phase in record:
            raise ValueError("duplicate frontend worker load gauge")
        record[phase] = int(value)
    if any(not counts for row in rows.values() for counts in row.values()):
        return None
    return {worker: {field: sum(counts.values()) for field, counts in row.items()}
            for worker, row in rows.items()}


async def wait_for_sample(router, tokens, salt, workers, busy=None):
    until = asyncio.get_running_loop().time() + 5
    while True:
        started = monotonic_ns()
        loads = load_snapshot(await asyncio.to_thread(scrape, BASE), workers)
        overlap = await router.get_overlap_scores(tokens, include_shared=False, cache_namespace=salt)
        seen = monotonic_ns()
        blocks = {row["worker_id"]: row["device_blocks"] for row in overlap["workers"]
                  if row["dp_rank"] == 0 and row["worker_id"] in workers}
        if loads is not None and all(blocks.get(worker, 0) for worker in workers) and all(
            (load["activeRequests"] == 4 and load["activePrefillTokens"] > 0)
            if worker == busy else not any(load.values())
            for worker, load in loads.items()
        ):
            return {worker: {"snapshotStartedNs": started, "snapshotSeenNs": seen,
                             "deviceBlocks": blocks[worker], **load}
                    for worker, load in loads.items()}
        if asyncio.get_running_loop().time() >= until:
            raise TimeoutError(f"calibration did not reach the intended {'busy' if busy else 'idle'} load")
        await asyncio.sleep(0.01)


def offer(send_request, tokens, salt, worker, slot, snapshot):
    offered = monotonic_ns()
    response = send_request(tokens, target=worker, cache_salt=salt, seed=7)
    return {"slot": slot, "rank": 0, "targetedWorker": worker, "responseWorker": response.worker_id,
            "promptTokens": len(tokens), "offeredNs": offered, **snapshot,
            "cacheTokens": response.cached_prompt_tokens, "firstTokenNs": response.first_token_ns,
            "nativeOutputSha256": response.native_output_sha256}


async def collect(router, workers, ports, send_request):
    slots = {worker: ports[worker] - 8081 for worker in workers}
    cases = []
    for pair in range(8):
        busy, idle = (workers if pair % 2 == 0 else reversed(workers))
        tokens = [46 + pair] * (PROBE_TOKENS - 1) + [32]
        salt = f"affinity-bound-{pair}"
        for worker in workers:
            seeded = await asyncio.to_thread(send_request, tokens, target=worker, cache_salt=salt, seed=7)
            if seeded.worker_id != worker:
                raise ValueError("calibration warmup reached a different worker")
        await wait_for_sample(router, tokens, salt, workers)
        pressure = [
            asyncio.create_task(asyncio.to_thread(send_request, [75 + pair * 4 + index] * 32769,
                                                  target=busy, cache_salt=f"{salt}-load-{index}"))
            for index in range(4)
        ]
        try:
            sample = await wait_for_sample(router, tokens, salt, workers, busy=busy)
            loaded, resting = await asyncio.gather(*[
                asyncio.to_thread(offer, send_request, tokens, salt, worker, slots[worker], sample[worker])
                for worker in (busy, idle)
            ])
            cases.append({"promptSha256": sha256(json.dumps(tokens).encode()).hexdigest(),
                          "loaded": loaded, "idle": resting})
        finally:
            routed_pressure = await asyncio.gather(*pressure)
            if any(response.worker_id != busy for response in routed_pressure):
                raise ValueError("calibration background work reached a different worker")
    return {"training": cases[:4], "holdout": cases[4:]}


async def main():
    from dynamo.llm import KvRouter, KvRouterConfig
    from dynamo.runtime import DistributedRuntime

    plan = json.loads(Path("/bench/affinity-calibration-plan.json").read_text())
    if plan["stackId"] != os.environ["DYN_LEAN_AFFINITY_STACK_ID"]:
        raise ValueError("calibration plan targets a different serving stack")
    argv = json.loads(WORKER_ARGS.read_text())
    model = argv[argv.index("--served-model-name") + 1]
    workers = sorted(await wait_workers([int(arg) for arg in sys.argv[1:]], model))
    request = partial(send, model=model)
    ports, witnesses = await asyncio.to_thread(identify_workers, workers, request)
    (OUTPUT / "engine-identity.json").write_text(json.dumps(witnesses, indent=2) + "\n")
    if not ports:
        raise ValueError("the metrics ports did not map to different pinned workers")
    runtime = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp", event_plane="zmq")
    try:
        router = await asyncio.to_thread(KvRouter, runtime.endpoint(ENDPOINT), BLOCK_SIZE,
                                         KvRouterConfig(use_kv_events=True))
        cases = await collect(router, workers, ports, request)
        receipt = {"schemaVersion": 1, "kind": "dyno-lean-affinity-calibration",
                   "stackId": plan["stackId"], "servedModel": model, "blockSize": BLOCK_SIZE,
                   "maxAgeNs": plan["maxAgeNs"], "minSavingsNs": plan["minSavingsNs"],
                   "paddingNs": plan["paddingNs"], "slotWitnesses": witnesses, **cases}
        (OUTPUT / "checked.json").write_text(json.dumps(receipt, indent=2) + "\n")
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
