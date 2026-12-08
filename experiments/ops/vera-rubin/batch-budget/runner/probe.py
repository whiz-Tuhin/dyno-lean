"""Qualify a one-tray Dynamo chat endpoint with two bounded, natural responses."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request


def query(base, path, timeout, payload=None):
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    body = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(base + path, data=body, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--wait-model", action="store_true")
    parser.add_argument("--startup-timeout", type=int, required=True)
    parser.add_argument("--request-timeout", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    deadline = start + args.startup_timeout
    while True:
        try:
            models = query(args.base_url, "/v1/models", 5)
            if any(model["id"] == args.model for model in models["data"]):
                break
        except (urllib.error.URLError, TimeoutError):
            pass
        for name in ("FRONTEND_PID", "WORKER_PID"):
            if name in os.environ:
                os.kill(int(os.environ[name]), 0)
        if not args.wait_model or time.monotonic() >= deadline:
            raise TimeoutError(f"model {args.model} did not register")
        time.sleep(2)

    ready_seconds = time.monotonic() - start
    rows = []
    for prompt in ("What is the capital of Japan? Reply in one short sentence.",
                   "Explain the difference between a queue and a stack in one short sentence."):
        sent = time.monotonic()
        reply = query(args.base_url, "/v1/chat/completions", args.request_timeout, {
            "model": args.model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 64, "stream": False,
        })
        choice = reply["choices"][0]
        message = choice["message"]
        usage = reply["usage"]
        if (reply["model"] != args.model or not 0 < usage["completion_tokens"] <= 64
                or choice["finish_reason"] not in {"stop", "length"}
                or not any(message.get(key) for key in ("content", "reasoning_content", "reasoning"))):
            raise ValueError("chat response is incomplete or has inconsistent token accounting")
        rows.append({"responseId": reply.get("id"), "promptTokens": usage["prompt_tokens"],
                     "completionTokens": usage["completion_tokens"], "finishReason": choice["finish_reason"],
                     "elapsedMs": round(1000 * (time.monotonic() - sent), 3)})
    versions = {}
    for package in ("ai-dynamo", "ai-dynamo-runtime", "vllm", "torch"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    args.output.write_text(json.dumps({"kind": "vera-rubin-serving-qualification",
                                      "model": args.model, "readySeconds": round(ready_seconds, 3),
                                      "versions": versions, "requests": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
