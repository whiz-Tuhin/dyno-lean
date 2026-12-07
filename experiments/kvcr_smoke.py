"""Exercise real peer KV transfer through a local Dynamo HTTP frontend."""

import argparse
import json
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


def call(base, path, payload=None, headers=None):
    request = Request(base + path, json.dumps(payload).encode() if payload is not None else None,
                      {"Content-Type": "application/json", **(headers or {})})
    with urlopen(request, timeout=60 if payload is not None else 3) as response:
        return json.load(response)


def run(base, output):
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        try:
            models = call(base, "/v1/models")["data"]
            if models:
                break
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2)
    else:
        raise RuntimeError("Dynamo did not expose a GPU worker within 240 seconds")
    model = models[0]["id"]

    def complete(prompt, output_tokens, headers=None):
        payload = {"model": model, "prompt": prompt, "max_tokens": output_tokens, "temperature": 0,
                   "nvext": {"extra_fields": ["worker_id"]}}
        return call(base, "/v1/completions", payload, headers)

    identity = complete("Which worker accepted this request?", 1)
    worker_id = identity["nvext"]["worker_id"]["decode_worker_id"]
    prefix = " ".join(f"dynamo-transfer-smoke-{index} read cached context data" for index in range(150))
    observations = {}
    for rank, stage, prompt in ((0, "source", prefix + " seed source"), (1, "target", prefix + " retrieve on target")):
        response = complete(prompt, 8, {"x-dynamo-worker-instance-id": str(worker_id),
                                        "x-dynamo-dp-rank": str(rank)})
        (output / f"{stage}-response.json").write_text(json.dumps(response, indent=2) + "\n")
        route = response["nvext"]["worker_id"]
        if route["decode_worker_id"] != worker_id or route["decode_dp_rank"] != rank:
            raise RuntimeError(f"{stage} used the wrong worker or DP rank: {route}")
        usage = response["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        if usage["completion_tokens"] <= 0 or not response["choices"][0]["finish_reason"]:
            raise RuntimeError(f"{stage} returned an incomplete completion")
        if (rank == 0 and cached != 0) or (rank == 1 and (cached <= 0 or cached % 64)):
            raise RuntimeError(f"{stage} did not exhibit expected cold or peer cache behavior: {cached}")
        observations[stage] = {"rank": rank, "cachedTokens": cached,
                               "generatedTokens": usage["completion_tokens"]}
        if rank == 0:
            time.sleep(15)
    (output / "http-receipt.json").write_text(json.dumps({"workerId": worker_id, **observations}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.base_url, args.output)
