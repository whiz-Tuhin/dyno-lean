"""Check two live TP2 workers and measure session-dispatch observability."""

import asyncio
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns
import urllib.error
import urllib.request


ENDPOINT = "deepseek-routing.backend.generate"
BASE = "http://127.0.0.1:8000"
OUTPUT = Path(os.environ.get("DYN_LEAN_OUTPUT_DIR", "/output"))
WORKER_ARGS = Path("/bench/worker-args.json")


def kv_event_endpoint(index):
    directory = Path(os.environ["DYN_LEAN_KV_SOCKET_DIR"])
    return f"ipc://{directory / f'worker-{index}.sock'}"


def worker(index, *, kv_events=False, dspark_off=False):
    argv = json.loads(WORKER_ARGS.read_text())
    if dspark_off:
        spec = argv.index("--speculative-config")
        if json.loads(argv[spec + 1])["method"] != "dspark":
            raise ValueError("expected the sealed DSpark baseline")
        del argv[spec:spec + 2]
    argv.extend(["--endpoint", ENDPOINT, "--dump-config-to", str(OUTPUT / f"worker-{index}.json")])
    if kv_events:
        config = {"publisher": "zmq", "topic": "kv-events", "endpoint": kv_event_endpoint(index),
                  "enable_kv_cache_events": True}
        argv.extend(["--kv-events-config", json.dumps(config)])
    os.execv(sys.executable, [sys.executable, "-m", "dynamo.vllm", *argv])


async def wait_workers(processes, model, *, base=BASE, endpoint=ENDPOINT):
    from dynamo.runtime import DistributedRuntime

    loop = asyncio.get_running_loop()
    runtime = DistributedRuntime(loop, "file", "tcp", event_plane="zmq")
    deadline = loop.time() + 2100
    try:
        client = await asyncio.wait_for(runtime.endpoint(endpoint).client(), timeout=15)
        while loop.time() < deadline:
            for pid in processes:
                os.kill(pid, 0)
            members = set(client.instance_ids())
            if len(members) == 2:
                try:
                    with urllib.request.urlopen(base + "/v1/models", timeout=3) as response:
                        if any(entry["id"] == model for entry in json.load(response)["data"]):
                            return members
                except (urllib.error.URLError, TimeoutError):
                    pass
            await asyncio.sleep(3)
    finally:
        runtime.shutdown()
    raise TimeoutError("Both worker instances did not become ready")


@dataclass(frozen=True)
class CompletedResponse:
    worker_id: int
    first_token_ns: int | None
    cached_prompt_tokens: int | None
    native_output_sha256: str | None
    native_token_ids: tuple[int, ...] | None = None


def send(content, session=None, target=None, *, model, base=BASE, annotations=(), cache_salt=None, seed=None):
    headers = {"Content-Type": "application/json"}
    if session is not None:
        headers["x-dynamo-session-id"] = session
    if target is not None:
        headers["x-dynamo-worker-instance-id"] = str(target)
        headers["x-dynamo-dp-rank"] = "0"
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 8,
        "stream": True,
        "stream_options": {"include_usage": True},
        "nvext": {"extra_fields": ["worker_id", "completion_token_ids"]},
    }
    if annotations:
        payload["nvext"]["annotations"] = list(annotations)
    if cache_salt is not None:
        payload["nvext"]["cache_salt"] = cache_salt
    if seed is not None:
        payload["seed"] = seed
    if isinstance(content, list):
        payload["prompt"] = content
        path = "/v1/completions"
    else:
        payload["messages"] = [{"role": "user", "content": content}]
        path = "/v1/chat/completions"
    request = urllib.request.Request(base + path, json.dumps(payload).encode(), headers)
    worker_ids = set()
    finish = None
    stream_done = False
    first_token_ns = None
    cached_prompt_tokens = None
    completion_tokens = None
    token_ids = []
    started = monotonic_ns()
    with urllib.request.urlopen(request, timeout=90) as response:
        for line in response:
            observed = monotonic_ns()
            if not line.startswith(b"data: "):
                continue
            body = line[6:].strip()
            if body == b"[DONE]":
                stream_done = True
                break
            chunk = json.loads(body)
            if reported_model := chunk.get("model"):
                if reported_model != model:
                    raise ValueError(f"Response reported a different served model: {reported_model}")
            extension = chunk.get("nvext") or {}
            if ids := extension.get("completion_token_ids"):
                if first_token_ns is None:
                    first_token_ns = observed - started
                token_ids.extend(ids)
            if usage := chunk.get("usage"):
                cached_prompt_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                completion_tokens = usage.get("completion_tokens")
            field = extension.get("worker_id") or {}
            if (worker_id := field.get("decode_worker_id")) is not None:
                worker_ids.add(int(worker_id))
            for choice in chunk.get("choices", []):
                finish = choice.get("finish_reason") or finish
    if not stream_done or finish not in {"length", "stop"} or len(worker_ids) != 1:
        raise ValueError(f"Incomplete stream or ambiguous route: {finish=}, workers={sorted(worker_ids)}")
    digest = None
    native_tokens = None
    if token_ids and len(token_ids) == completion_tokens:
        digest = hashlib.sha256(json.dumps(token_ids).encode()).hexdigest()
        native_tokens = tuple(token_ids)
    return CompletedResponse(worker_ids.pop(), first_token_ns, cached_prompt_tokens, digest, native_tokens)


def crossover(members, send_request):
    first = "Summarize why requests wait for a compute worker in one sentence."
    direct = [send_request(first, target=member).worker_id for member in members]
    choices = []
    for index, cue in enumerate(("you", "hello", "please", "local")):
        session = f"deepseek-affinity-probe-{index}"
        seeded, other = members[index % 2], members[1 - index % 2]
        returning = f"{cue}. " + ("The empty queue sits beside the loading dock. " * 64)
        established = send_request(first, session=session, target=seeded)
        warmed = send_request(returning, target=other)
        unbound = send_request(returning)
        returned = send_request(returning, session=session)
        choices.append({"firstWorkerId": established.worker_id, "returnWorkerId": returned.worker_id,
                        "seededTargetId": seeded, "warmupWorkerId": warmed.worker_id, "unboundWorkerId": unbound.worker_id,
                        "unboundFirstTokenNs": unbound.first_token_ns, "returnFirstTokenNs": returned.first_token_ns,
                        "unboundCachedPromptTokens": unbound.cached_prompt_tokens,
                        "returnCachedPromptTokens": returned.cached_prompt_tokens,
                        "unboundNativeOutputSha256": unbound.native_output_sha256,
                        "returnNativeOutputSha256": returned.native_output_sha256})
    return {"kind": "deepseek-v41-flash-affinity-crossover", "workerIds": members,
            "directRoutes": direct, "sessionRoutes": choices, "completed": len(direct) + 4 * len(choices)}


def main():
    argv = json.loads(WORKER_ARGS.read_text())
    model = argv[argv.index("--served-model-name") + 1]
    members = sorted(asyncio.run(wait_workers([int(arg) for arg in sys.argv[1:]], model)))
    (OUTPUT / "workers.json").write_text(json.dumps(members) + "\n")
    receipt = {"servedModel": model, **crossover(members, partial(send, model=model))}
    (OUTPUT / "checked.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(int(sys.argv[2]), kv_events="--kv-events" in sys.argv[3:], dspark_off="--no-dspark" in sys.argv[3:])
    else:
        main()
