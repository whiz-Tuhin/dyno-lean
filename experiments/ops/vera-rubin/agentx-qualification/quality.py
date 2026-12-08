"""Evaluate the pinned natural-output smoke using the server's streamed chat API."""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.request import ProxyHandler, Request, build_opener


def gsm_answer(output):
    match = re.search(r"^####\s+(-?\d[\d,]*(?:\.\d+)?)\.?\s*\Z", output.strip(), re.MULTILINE)
    return Decimal(match[1].replace(",", "")) if match else None


def natural_answer(output, expected):
    if isinstance(expected, dict):
        try:
            value = json.loads(output)
        except ValueError:
            return False
        return json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True)
    return re.sub(r"\s*,\s*", ",", output.strip()) == expected


def chat(prompt, protocol):
    quality = protocol["quality"]
    payload = {"model": protocol["model"], "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_completion_tokens": quality["maxCompletionTokens"],
               "stream": True, "stream_options": {"include_usage": True}}
    request = Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    content, usage, finish, done = [], None, None, False
    with build_opener(ProxyHandler({})).open(request, timeout=quality["requestTimeoutSeconds"]) as stream:
        if stream.headers.get_content_type() != "text/event-stream":
            raise ValueError("the server did not return an SSE stream")
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            item = line[5:].strip()
            if item == b"[DONE]":
                done = True
                break
            event = json.loads(item)
            if "error" in event or event.get("model") != protocol["model"]:
                raise ValueError("the response contains an error or an unexpected model")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                content.append(choice.get("delta", {}).get("content") or "")
                finish = choice.get("finish_reason") or finish
    output = "".join(content).strip()
    usage = usage or {}
    prompt_tokens, output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if not done or finish not in {"stop", "length"} or not isinstance(prompt_tokens, int) or prompt_tokens <= 0 \
            or not isinstance(output_tokens, int) or not 0 < output_tokens <= quality["maxCompletionTokens"]:
        raise ValueError("the server did not return native usage and a terminal SSE event")
    return output, {"promptTokens": prompt_tokens, "completionTokens": output_tokens, "finishReason": finish}


def score(label, prompt, check, protocol):
    try:
        output, usage = chat(prompt, protocol)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"id": label, "success": False, "correct": False, "errorClass": type(error).__name__}
    return {"id": label, "success": True, "correct": usage["finishReason"] == "stop" and check(output),
            "outputSha256": hashlib.sha256(output.encode()).hexdigest(), **usage}


def main(protocol_path, corpus, output):
    import pyarrow.parquet as parquet

    protocol = json.loads(protocol_path.read_bytes())
    quality = protocol["quality"]
    with corpus.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != quality["parquetSha256"]:
        raise ValueError("the GSM8K test split differs from the pinned input")
    table = parquet.read_table(corpus, columns=["question", "answer"])
    if len(table) != quality["parquetRows"]:
        raise ValueError("unexpected GSM8K evaluation row count")
    selected = table.take(quality["positions"]).to_pylist()
    cases = []
    for position, entry in zip(quality["positions"], selected, strict=True):
        expected = gsm_answer(entry["answer"])
        if expected is None:
            raise ValueError(f"pinned GSM8K row {position} lacks a strict answer")
        prompt = entry["question"] + "\nPut the final numeric answer alone on the last line in this format: #### [number]"
        cases.append((f"gsm8k-{position}", prompt, lambda response, target=expected: gsm_answer(response) == target))
    for entry in quality["natural"]:
        cases.append((entry["id"], entry["prompt"], lambda response, target=entry["expected"]: natural_answer(response, target)))
    with ThreadPoolExecutor(max_workers=quality["requestConcurrency"]) as pool:
        rows = list(pool.map(lambda case: score(*case, protocol), cases))
    output.write_text(json.dumps({"protocol": protocol["protocol"], "parquetSha256": digest, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
