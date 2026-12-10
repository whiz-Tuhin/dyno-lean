"""Deterministic backend and KV event fixture for the loopback HTTP benchmark."""

import asyncio
import json
from pathlib import Path
import random
import sys


BLOCKS = 14
BLOCK_SIZE = 16
OUTPUT_TOKEN = 8
# Seed two destination frontiers, two root sources, and two suffix-only sources.
# The start-2 suffix replaces the root runner-up. The start-4 suffix is shorter.
RESIDENCY = (('GPU', 0, 2), ('GPU', 0, 4), ('CPU', 0, 13),
             ('CPU', 0, 8), ('CPU', 2, 12), ('CPU', 4, 9))


def prompt_tokens():
    rng = random.Random(925)
    return [rng.randrange(8, 44) for _ in range(BLOCKS * BLOCK_SIZE)]


async def worker(model, directory, number):
    import msgpack
    import zmq
    from dynamo.llm import KvEventPublisher, ModelInput, ModelRuntimeConfig, ModelType
    from dynamo.llm import WorkerType, register_model
    from dynamo.runtime import DistributedRuntime

    runtime = DistributedRuntime(asyncio.get_running_loop(), 'file', 'tcp')
    endpoint = runtime.endpoint('dynamo.backend.generate')
    config = ModelRuntimeConfig()
    config.total_kv_blocks = 16384
    config.kv_event_publishing_enabled = True
    config.enable_local_indexer = True
    for key, value in {
        'router_hint': True,
        'router_hint_worker_type': 'aggregated',
        'router_hint_source_control_endpoints': {'0': f'tcp://127.0.0.1:{23100 + number}'},
    }.items():
        config.set_engine_specific(key, json.dumps(value))

    socket = zmq.Context.instance().socket(zmq.PUB)
    port = socket.bind_to_random_port('tcp://127.0.0.1')
    publisher = KvEventPublisher(endpoint, kv_block_size=BLOCK_SIZE, enable_local_indexer=True,
                                 zmq_endpoint=f'tcp://127.0.0.1:{port}', idempotent_stores=True)
    await register_model(ModelInput.Tokens, ModelType.Completions, endpoint, model,
                         runtime_config=config, worker_type=WorkerType.Aggregated)
    counts = {'requests': 0, 'fetchHints': 0, 'fetchSources': {}, 'requestsWithoutFetch': 0, 'routes': {}}

    async def respond(request, context):
        counts['requests'] += 1
        fetches = []
        for action in (request.get('kv_hint') or {}).get('actions', []):
            if action['action_type'] == 'kv.fetch':
                counts['fetchHints'] += 1
                payload = action['payload']
                key = f"{payload['source_control_endpoint']}/{len(payload['block_hashes'])}"
                fetches.append(key)
                sources = counts['fetchSources']
                sources[key] = sources.get(key, 0) + 1
        if not fetches:
            counts['requestsWithoutFetch'] += 1
        request_id = context.id()
        if request_id in counts['routes']:
            raise RuntimeError(f'duplicate fixture request ID {request_id}')
        counts['routes'][request_id] = fetches
        size = (request.get('stop_conditions') or {}).get('max_tokens') or 4
        for index in range(size):
            yield {'token_ids': [OUTPUT_TOKEN], 'finish_reason': 'length' if index + 1 == size else None}

    async def publish_and_record():
        (directory / f'worker-{number}.ready').touch()
        published = False
        while True:
            if not published and (directory / 'seed-ready').exists():
                medium, start, end = RESIDENCY[number]
                event = {'type': 'BlockStored', 'medium': medium,
                         'block_hashes': list(range(100 + start, 100 + end)),
                         'parent_block_hash': 99 + start if start else None,
                         'token_ids': prompt_tokens()[start * BLOCK_SIZE:end * BLOCK_SIZE],
                         'block_size': BLOCK_SIZE}
                socket.send_multipart([b'', bytes(8), msgpack.packb([0.0, [event], 0])])
                published = True
            if (directory / 'read-receipts').exists():
                receipt = directory / f'worker-{number}.json'
                staging = receipt.with_suffix('.tmp')
                staging.write_text(json.dumps(counts))
                staging.replace(receipt)
                return
            await asyncio.sleep(0.05)

    await asyncio.gather(endpoint.serve_endpoint(respond), publish_and_record())
    del publisher


if __name__ == '__main__':
    asyncio.run(worker(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])))
