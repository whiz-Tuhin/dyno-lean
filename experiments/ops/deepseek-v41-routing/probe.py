"""Check two live TP2 workers and measure session-dispatch observability."""

import asyncio
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request


MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
ENDPOINT = "deepseek-routing.backend.generate"
BASE = "http://127.0.0.1:8000"
OUTPUT = Path("/output")


def worker(index):
    argv = json.loads(Path("/bench/worker-args.json").read_text())
    argv.extend(["--endpoint", ENDPOINT, "--dump-config-to", str(OUTPUT / f"worker-{index}.json")])
    os.execv(sys.executable, [sys.executable, "-m", "dynamo.vllm", *argv])


async def wait_workers(processes):
    from dynamo.runtime import DistributedRuntime

    loop = asyncio.get_running_loop()
    runtime = DistributedRuntime(loop, "file", "tcp", event_plane="zmq")
    deadline = loop.time() + 1800
    try:
        client = await asyncio.wait_for(runtime.endpoint(ENDPOINT).client(), timeout=15)
        while loop.time() < deadline:
            for pid in processes:
                os.kill(pid, 0)
            members = set(client.instance_ids())
            if len(members) == 2:
                try:
                    with urllib.request.urlopen(BASE + "/v1/models", timeout=3) as response:
                        if any(entry["id"] == MODEL for entry in json.load(response)["data"]):
                            return members
                except (urllib.error.URLError, TimeoutError):
                    pass
            await asyncio.sleep(3)
    finally:
        runtime.shutdown()
    raise TimeoutError("Both worker instances did not become ready")


def send(content, session=None, target=None):
    headers = {"Content-Type": "application/json"}
    if session is not None:
        headers["x-dynamo-session-id"] = session
    if target is not None:
        headers["x-dynamo-worker-instance-id"] = str(target)
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 8,
        "stream": True,
        "nvext": {"extra_fields": ["worker_id"]},
    }
    request = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(payload).encode(), headers)
    worker_ids = set()
    finish = None
    stream_done = False
    with urllib.request.urlopen(request, timeout=90) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            body = line[6:].strip()
            if body == b"[DONE]":
                stream_done = True
                break
            chunk = json.loads(body)
            field = chunk.get("nvext", {}).get("worker_id", {})
            if (worker_id := field.get("decode_worker_id")) is not None:
                worker_ids.add(int(worker_id))
            for choice in chunk.get("choices", []):
                finish = choice.get("finish_reason") or finish
    if not stream_done or finish not in {"length", "stop"} or len(worker_ids) != 1:
        raise ValueError(f"Incomplete stream or ambiguous route: {finish=}, workers={sorted(worker_ids)}")
    return worker_ids.pop()


def main():
    members = sorted(asyncio.run(wait_workers([int(arg) for arg in sys.argv[1:]])))
    (OUTPUT / "workers.json").write_text(json.dumps(members) + "\n")
    first = "Summarize why requests wait for a compute worker in one sentence."
    returning = "Give one short example of a request waiting for a compute worker."
    direct = [send(first, target=member) for member in members]
    if direct != members:
        raise ValueError("Request routing did not match explicitly targeted workers")
    choices = []
    for index in range(4):
        session = f"deepseek-affinity-probe-{index}"
        established = send(first, session=session)
        returned = send(returning, session=session)
        if established not in members or returned != established:
            raise ValueError(f"Hard affinity did not retain a discovered worker: {established=}, {returned=}")
        choices.append({"firstWorkerId": established, "returnWorkerId": returned})
    receipt = {"kind": "deepseek-v41-flash-two-worker-routing-qualification", "workerIds": members,
               "directRoutes": direct, "sessionRoutes": choices, "completed": 2 + 2 * len(choices)}
    (OUTPUT / "checked.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(int(sys.argv[2]))
    else:
        main()
