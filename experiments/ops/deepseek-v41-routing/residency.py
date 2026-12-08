"""Compare the event-backed index to cache reuse under explicitly pinned requests."""

import asyncio
from functools import partial
import json
import sys
from time import monotonic_ns

from probe import BASE, ENDPOINT, OUTPUT, WORKER_ARGS, send, wait_workers


async def overlap(router, tokens):
    result = await router.get_overlap_scores(tokens, include_shared=False)
    return {"blockSize": result["block_size"], "numBlocks": result["num_blocks"], "seenNs": monotonic_ns(),
            "workers": [{"workerId": row["worker_id"], "rank": row["dp_rank"], "deviceBlocks": row["device_blocks"]}
                        for row in result["workers"]]}


async def audit(members, send_request, block_size, *, endpoint=ENDPOINT, use_kv_events=True):
    from dynamo.llm import KvRouter, KvRouterConfig
    from dynamo.runtime import DistributedRuntime

    loop = asyncio.get_running_loop()
    runtime = DistributedRuntime(loop, "file", "tcp", event_plane="zmq")
    samples = []
    try:
        router = await asyncio.to_thread(KvRouter, runtime.endpoint(endpoint), block_size,
                                         KvRouterConfig(use_kv_events=use_kv_events))
        for index, target in enumerate(members * 2):
            tokens = [26 + index] * (3 * block_size) + [33 + index]
            before = await overlap(router, tokens)
            seed = await asyncio.to_thread(send_request, tokens, target=target)
            deadline = loop.time() + 5
            after = await overlap(router, tokens)
            while (loop.time() < deadline and not any(row["workerId"] == target and row["rank"] == 0
                                                      and row["deviceBlocks"] == 3 for row in after["workers"])):
                await asyncio.sleep(0.05)
                after = await overlap(router, tokens)
            replays = []
            for worker in members:
                response = await asyncio.to_thread(send_request, tokens, target=worker)
                replays.append({"targetWorkerId": worker, "workerId": response.worker_id,
                                "cachedPromptTokens": response.cached_prompt_tokens})
            samples.append({"seedTargetWorkerId": target, "seedWorkerId": seed.worker_id, "before": before,
                            "after": after, "replays": replays})
        return {"kind": "deepseek-v41-event-residency-audit", "useKvEvents": use_kv_events,
                "workerIds": members, "blockSize": block_size,
                "expectedWarmBlocks": 3, "cases": samples}
    finally:
        runtime.shutdown()


async def main():
    argv = json.loads(WORKER_ARGS.read_text())
    model = argv[argv.index("--served-model-name") + 1]
    members = sorted(await wait_workers([int(arg) for arg in sys.argv[1:]], model, base=BASE))
    result = await audit(members, partial(send, model=model), block_size=128)
    (OUTPUT / "checked.json").write_text(json.dumps({"servedModel": model, **result}, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
