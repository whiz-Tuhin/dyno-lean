"""Compare exact same-worker outputs with cold and warm KV state on DeepSeek 1017."""

import asyncio
from functools import partial
import json
import sys

from calibrate_pressure import identify_workers
from probe import OUTPUT, WORKER_ARGS, send, wait_workers


def replay(workers, send_request):
    cases = []
    for index, worker in enumerate(workers):
        for prompt_length in (513, 8193):
            prompt = [46 if prompt_length == 513 else 47] * (prompt_length - 1) + [32]
            for seed in (None, 7):
                prefix = f"quality-{index}-{prompt_length}-{seed}"
                offers = [("cold", "a"), ("warm", "a"), ("cold", "b"), ("warm", "a"), ("cold", "c")]
                samples = []
                for state, ns in offers:
                    salt = f"{prefix}-{ns}"
                    response = send_request(prompt, target=worker, cache_salt=salt, seed=seed)
                    samples.append({"expectedCache": state, "salt": salt, "workerId": response.worker_id,
                                    "cachedPromptTokens": response.cached_prompt_tokens,
                                    "firstTokenNs": response.first_token_ns, "nativeTokens": response.native_token_ids})
                cases.append({"targetWorkerId": worker, "promptTokens": prompt_length, "seed": seed, "samples": samples})
    return cases


def main():
    argv = json.loads(WORKER_ARGS.read_text())
    model = argv[argv.index("--served-model-name") + 1]
    workers = sorted(asyncio.run(wait_workers([int(arg) for arg in sys.argv[1:]], model)))
    send_request = partial(send, model=model)
    try:
        _, witnesses = identify_workers(workers, send_request)
    except (OSError, ValueError) as error:
        witnesses = [{"error": str(error)}]
    receipt = {"schemaVersion": 1, "kind": "deepseek-same-worker-quality-controls", "servedModel": model,
               "workerIds": workers, "engineWorkerPortWitnesses": witnesses, "cases": replay(workers, send_request)}
    (OUTPUT / "checked.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
