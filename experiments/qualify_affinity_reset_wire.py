"""Compare idle prefix resets through the native vLLM and Dynamo event path."""

from __future__ import annotations

import argparse
import asyncio
from base64 import b64encode
from hashlib import sha256
import inspect
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns, time
from types import SimpleNamespace

from .qualify_affinity_engine import ENGINE_VERSION, engine_for_fixture
from .qualify_deepseek_affinity_transport import digest


BLOCK_SIZE = 32
TOPIC = b"kv-events"
IDLE_NS = 300_000_000
STOCK = "stock"
CANDIDATE = "flush-after-reset"
ORDER = (STOCK, CANDIDATE, CANDIDATE, STOCK)


def scheduler_contract() -> dict:
    from vllm.distributed.kv_events import BlockRemoved
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.sched.scheduler import Scheduler

    def event_names(events):
        return [type(event).__name__ for event in events]

    def capture(case, *, held=False, connector=None, enabled=True):
        pool = BlockPool(8, enable_caching=True, hash_block_size=BLOCK_SIZE,
                         enable_kv_cache_events=enabled)
        if held:
            pool.get_new_blocks(1)
        if enabled:
            # Simulate a removal already waiting for the next scheduler step.
            pool.kv_event_queue.append(BlockRemoved(block_hashes=[19], medium="GPU"))
        batches = []
        state = SimpleNamespace(kv_cache_manager=pool, aux_output_connector=None,
                                connector=connector, log_stats=False,
                                kv_event_publisher=SimpleNamespace(publish=batches.append))
        state.reset_connector_cache = lambda: Scheduler.reset_connector_cache(state)
        result = failure = None
        try:
            result = Scheduler.reset_prefix_cache(state, reset_connector=connector is not None)
        except RuntimeError as error:
            if str(error) != "fixture connector reset error":
                raise
            failure = str(error)
        return {"case": case, "returned": result, "error": failure,
                "publishedBatches": [event_names(batch.events) for batch in batches],
                "pending": event_names(pool.take_events())}

    def connector_raises():
        raise RuntimeError("fixture connector reset error")

    return {"resetSourceSha256": digest(Path(inspect.getfile(Scheduler))), "cases": [
        capture("held-local", held=True),
        capture("local-success"),
        capture("connector-refused", connector=SimpleNamespace(reset_cache=lambda: False)),
        capture("connector-raised", connector=SimpleNamespace(reset_cache=connector_raises)),
        capture("events-disabled", enabled=False),
    ]}


async def collect_wire(socket, records: list[dict]) -> None:
    import msgspec

    while await socket.poll(timeout=0):
        topic, raw_cursor, payload = await socket.recv_multipart()
        if topic != TOPIC or len(raw_cursor) != 8:
            raise ValueError("unexpected native KV event envelope")
        _, events, rank = msgspec.msgpack.decode(payload)
        cursor = int.from_bytes(raw_cursor, "big")
        if (records and cursor != records[-1]["cursor"] + 1) or rank != 0:
            raise ValueError("the diagnostic tap missed a batch or observed another rank")
        if not all(isinstance(event, dict) for event in events):
            raise ValueError("this receipt requires map-encoded KV events from the pinned CPU wheel")
        records.append({"cursor": cursor, "rank": rank, "capturedNs": monotonic_ns(),
                        "tags": [event["type"] for event in events],
                        "storedTokenIds": [event["token_ids"] for event in events if event["type"] == "BlockStored"],
                        "payloadSha256": sha256(payload).hexdigest(), "payloadBase64": b64encode(payload).decode()})


async def run_case(arm, index, model, router, worker_id, tap, wire, *, fixture_flush: bool):
    from vllm.distributed.kv_events import AllBlocksCleared, KVEventBatch

    async def overlap(tokens):
        scores = await router.get_overlap_scores(tokens, include_shared=False)
        if scores["block_size"] != BLOCK_SIZE or scores["num_blocks"] != 1:
            raise ValueError(f"router used different prompt geometry: {scores}")
        rows = [row for row in scores["workers"] if row["worker_id"] == worker_id and row["dp_rank"] == 0]
        if len(rows) > 1 or any(row["worker_id"] != worker_id or row["dp_rank"] != 0 for row in scores["workers"]):
            raise ValueError("overlap contained an unknown worker or rank")
        return rows[0]["device_blocks"] if rows else 0

    async def wait_for(tokens, expected):
        deadline = monotonic_ns() + 5_000_000_000
        while monotonic_ns() < deadline:
            await collect_wire(tap, wire)
            if await overlap(tokens) == expected:
                return
            await asyncio.sleep(0.005)
        raise TimeoutError(f"router did not reach {expected} block matches for token {tokens[0]}; "
                           f"recent native batches: {wire[-3:]}; index: {await router.dump_events()}")

    profile = index // 2
    prefix = [11 + profile] * BLOCK_SIZE
    prompt = prefix + [23]
    trigger = [90 + profile] * (BLOCK_SIZE + 1)
    cleanup = [80 + index] * (BLOCK_SIZE + 1)
    scheduler = model.engine.engine_core.engine_core.scheduler
    if not model.engine.reset_prefix_cache():
        raise RuntimeError("the prior case left active cache references")
    model.generate(f"prepare-{index}", cleanup, None)
    await wait_for(cleanup, 1)
    if await overlap(prompt) != 0:
        raise ValueError("the prior case left the matched prompt cached")
    await collect_wire(tap, wire)
    seed_start = len(wire)
    model.generate(f"fill-{index}", prefix + [24], None)
    warmed = model.generate(f"warm-{index}", prompt, "warm")
    await wait_for(prompt, 1)
    await collect_wire(tap, wire)
    wire_start = len(wire)
    warm_match = await overlap(prompt)
    reset_begin = monotonic_ns()
    if not model.engine.reset_prefix_cache(reset_connector=not fixture_flush):
        raise RuntimeError("the quiescent vLLM prefix cache reset failed")
    reset_returned = monotonic_ns()
    flushed_tags = []
    if arm == CANDIDATE and fixture_flush:
        # The probe's only behavior change. Use the same FIFO queue and native
        # publisher as the regular scheduler step, immediately after reset.
        pending = scheduler.kv_cache_manager.take_events()
        if len(pending) != 1 or not isinstance(pending[0], AllBlocksCleared):
            raise ValueError("the fixture requires one clean, quiescent cache clear")
        flushed_tags = [type(event).__name__ for event in pending]
        scheduler.kv_event_publisher.publish(KVEventBatch(ts=time(), events=pending))

    first_zero = None
    idle_samples = []
    while monotonic_ns() < reset_returned + IDLE_NS:
        await collect_wire(tap, wire)
        blocks = await overlap(prompt)
        stamp = monotonic_ns()
        idle_samples.append({"atNs": stamp, "blocks": blocks})
        if blocks == 0 and first_zero is None:
            first_zero = stamp
        await asyncio.sleep(0.005)
    await collect_wire(tap, wire)
    idle_wire_count = len(wire) - wire_start
    trigger_started = monotonic_ns()
    model.generate(f"wake-scheduler-{index}", trigger, None)
    await wait_for(trigger, 1)
    after_trigger = await overlap(prompt)
    await collect_wire(tap, wire)
    boundaries = wire[wire_start:]
    # Probe after the unrelated request. Probing earlier would itself execute
    # a scheduler step and allow the stock publisher to drain the clear.
    cold = model.generate(f"cold-{index}", prompt, "cold")
    return {"arm": arm, "workerId": worker_id, "rank": model.rank, "prompt": prompt, "triggerPrompt": trigger,
            "beforeResetBlocks": warm_match, "resetBeginNs": reset_begin, "resetReturnedNs": reset_returned,
            "flushedTags": flushed_tags, "idleSamples": idle_samples, "firstZeroNs": first_zero,
            "idleWireCount": idle_wire_count, "triggerStartedNs": trigger_started, "afterTriggerBlocks": after_trigger,
            "seedWire": wire[seed_start:wire_start], "wire": boundaries, "warm": warmed, "cold": cold}


async def run(directory: Path, *, native_arm: str | None, case_index: int | None) -> dict:
    from dynamo import _core
    from dynamo.llm import (KvEventPublisher, KvRouter, KvRouterConfig, ModelInput,
                            ModelRuntimeConfig, ModelType, WorkerType, register_model)
    from dynamo.runtime import DistributedRuntime
    from vllm.config import KVEventsConfig
    from vllm.distributed.kv_events import ZmqEventPublisher
    from vllm.v1.core.sched.scheduler import Scheduler
    import zmq
    import zmq.asyncio

    cpus = sorted(os.sched_getaffinity(0))
    endpoint_uri = f"ipc://{directory / 'publisher.sock'}"
    runtime = DistributedRuntime(asyncio.get_running_loop(), "mem", "tcp", event_plane="zmq")
    model = relay = None
    try:
        events = KVEventsConfig(enable_kv_cache_events=True, publisher="zmq", endpoint=endpoint_uri,
                                topic=TOPIC.decode())
        model = engine_for_fixture(directory / "model", prefix_block_size=BLOCK_SIZE, kv_events_config=events)
        scheduler = model.engine.engine_core.engine_core.scheduler
        if not isinstance(scheduler.kv_event_publisher, ZmqEventPublisher):
            raise ValueError("the engine must own the actual vLLM ZMQ publisher")
        if native_arm and type(scheduler).reset_prefix_cache is not Scheduler.reset_prefix_cache:
            raise ValueError("the native arm must use Scheduler.reset_prefix_cache")
        endpoint = runtime.endpoint("affinity_reset.worker.generate")
        await endpoint.register_endpoint_instance()
        config = ModelRuntimeConfig()
        config.kv_event_publishing_enabled = True
        await register_model(ModelInput.Tensor, ModelType.TensorBased, endpoint, "reset-wire-cpu",
                             worker_type=WorkerType.Aggregated, runtime_config=config)
        with zmq.asyncio.Context() as context, context.socket(zmq.SUB) as tap:
            tap.setsockopt(zmq.LINGER, 0)
            tap.setsockopt(zmq.SUBSCRIBE, TOPIC)
            tap.connect(endpoint_uri)
            relay = KvEventPublisher(endpoint, kv_block_size=BLOCK_SIZE, enable_local_indexer=True,
                                     zmq_endpoint=endpoint_uri, zmq_topic=TOPIC.decode(), batching_timeout_ms=0)
            router = KvRouter(endpoint, BLOCK_SIZE, KvRouterConfig(use_kv_events=True))
            await asyncio.sleep(0.25)
            wire = []
            worker_id = endpoint.connection_id()
            cases = ((case_index, native_arm),) if native_arm else enumerate(ORDER)
            rows = [await run_case(arm, index, model, router, worker_id, tap, wire, fixture_flush=native_arm is None)
                    for index, arm in cases]
            return {"schemaVersion": 1, "kind": "affinity-native-reset-wire", "blockSize": BLOCK_SIZE,
                    "idleNs": IDLE_NS, "cpus": cpus,
                    "engineVersion": version("vllm"), "engineExpectedVersion": ENGINE_VERSION,
                    "resetMode": "scheduler" if native_arm else "fixture", "caseIndex": case_index,
                    "resetSourceSha256": digest(Path(inspect.getfile(Scheduler))),
                    "connectorResetRequested": native_arm is not None,
                    "dynamoNativeCoreSha256": digest(Path(_core.__file__)), "engineSources": model.sources,
                    "publisherSha256": digest(Path(inspect.getfile(ZmqEventPublisher))), "rows": rows}
    finally:
        if model is not None:
            model.engine.engine_core.shutdown()
        if relay is not None:
            relay.shutdown()
        runtime.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-arm", choices=(STOCK, CANDIDATE))
    parser.add_argument("--case-index", type=int, choices=range(len(ORDER)))
    parser.add_argument("--scheduler-contract", action="store_true")
    args = parser.parse_args()
    if args.scheduler_contract and (args.native_arm or args.case_index is not None):
        parser.error("scheduler contract controls run independently of the wire comparison")
    if (args.native_arm is None) != (args.case_index is None):
        parser.error("provide both --native-arm and --case-index for a scheduler-source trial")
    if args.native_arm and args.native_arm != ORDER[args.case_index]:
        parser.error("--native-arm must match the declared ABBA order")
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DYN_ROUTER_MIN_INITIAL_WORKERS="0",
                      DYN_TCP_RPC_HOST="127.0.0.1", DYN_EVENT_PLANE_HOST="127.0.0.1")
    if args.scheduler_contract:
        receipt = scheduler_contract()
    else:
        with TemporaryDirectory(prefix="dyno-reset-wire-") as directory:
            receipt = asyncio.run(run(Path(directory), native_arm=args.native_arm, case_index=args.case_index))
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
