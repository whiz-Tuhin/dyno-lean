"""Exercise one near-limit prompt and a separate 16-way serving window."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
from threading import Barrier
import time
from urllib.request import Request, urlopen


NEAR_LIMIT_TOKENS = 983040
CONCURRENT_LENGTHS = (2048, 8192, 32768, 65536) * 4
MAX_OUTPUT_TOKENS = 8


def completion(url, model, prompt, request_id, timeout):
    body = json.dumps({
        "model": model, "prompt": prompt, "max_tokens": MAX_OUTPUT_TOKENS,
        "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
    }, separators=(",", ":")).encode()
    start = time.monotonic_ns()
    query = Request(f"{url}/v1/completions", data=body, headers={
        "Content-Type": "application/json", "X-Request-Id": request_id,
    })
    first_ns, usage, finish_reason, done = None, None, None, False
    with urlopen(query, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(f"{request_id}: {event['error']}")
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", ()):
                if first_ns is None and choice.get("text"):
                    first_ns = time.monotonic_ns()
                finish_reason = choice.get("finish_reason") or finish_reason
    finish_ns = time.monotonic_ns()
    if (not done or not usage or usage.get("prompt_tokens") != len(prompt)
            or not 0 < usage.get("completion_tokens", 0) <= MAX_OUTPUT_TOKENS
            or finish_reason not in ("stop", "length")):
        raise RuntimeError(f"{request_id}: incomplete or mismatched response accounting: {usage}")
    return {
        "id": request_id, "promptTokens": usage["prompt_tokens"], "completionTokens": usage["completion_tokens"],
        "finishReason": finish_reason, "startNs": start, "finishNs": finish_ns,
        "firstTextMs": (first_ns - start) / 1e6 if first_ns is not None else None,
        "elapsedMs": (finish_ns - start) / 1e6,
        "promptSha256": hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest(),
    }


def run(url, model, token_pool):
    if len(set(token_pool)) < 16:
        raise ValueError("the deterministic prompt vocabulary is too small")

    def prompt(seed, length):
        return random.Random(seed).choices(token_pool, k=length)

    long = completion(url, model, prompt(9173, NEAR_LIMIT_TOKENS), "rubin-near-limit", 480)
    lanes = Barrier(len(CONCURRENT_LENGTHS))

    def concurrent(lane, length):
        tokens = prompt(9174 + lane, length)
        lanes.wait(timeout=30)
        return completion(url, model, tokens, f"rubin-c16-{lane:02}", 240)

    with ThreadPoolExecutor(max_workers=len(CONCURRENT_LENGTHS)) as pool:
        jobs = [pool.submit(concurrent, lane, length) for lane, length in enumerate(CONCURRENT_LENGTHS)]
        rows = [job.result() for job in jobs]
    shared_ns = min(row["finishNs"] for row in rows) - max(row["startNs"] for row in rows)
    if shared_ns <= 0:
        raise RuntimeError("the client records did not demonstrate a shared window for all 16 requests")
    return {
        "schemaVersion": 1, "kind": "vera-rubin-long-context-qualification", "model": model,
        "contextLimit": 1048576, "batchTokens": 8192, "concurrency": len(rows),
        "nearLimit": long, "concurrent": rows, "sharedWindowMs": shared_ns / 1e6,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    vocabulary = tokenizer.encode(
        "A request arrives with ordinary text about scheduling, history, reasoning, "
        "memory, workers, messages, books, maps, numbers, documents and calendars. "
        "Measure the response while several other readers use the application.",
        add_special_tokens=False,
    )
    result = run(args.base_url, args.model, vocabulary)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
