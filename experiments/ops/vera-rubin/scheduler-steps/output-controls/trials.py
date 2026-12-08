"""Offer the same token prompt with pinned and default sampling seeds."""

from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
from time import monotonic_ns
from urllib.request import Request, urlopen


def capture(url, model, prompt, offer_id, seed):
    payload = {"model": model, "prompt": prompt, "max_tokens": 8, "temperature": 0, "stream": True,
               "stream_options": {"include_usage": True}}
    if seed is not None:
        payload["seed"] = seed
    query = Request(url + "/v1/completions", data=json.dumps(payload, separators=(",", ":")).encode(),
                    headers={"Content-Type": "application/json", "X-Request-Id": offer_id})
    started = monotonic_ns()
    text, usage, finish, ended = [], None, None, False
    first_text_ns = None
    with urlopen(query, timeout=480) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                ended = True
                break
            event = json.loads(value)
            if "error" in event:
                raise RuntimeError(f"inference failed for {offer_id}")
            if event.get("usage") is not None:
                if usage is not None:
                    raise ValueError(f"repeated usage for {offer_id}")
                usage = event["usage"]
            for choice in event.get("choices", ()):
                if choice["index"] != 0 or finish is not None:
                    raise ValueError(f"invalid completion sequence for {offer_id}")
                if fragment := choice.get("text"):
                    if first_text_ns is None:
                        first_text_ns = monotonic_ns()
                    text.append(fragment)
                finish = choice.get("finish_reason")
    finished = monotonic_ns()
    if (not ended or first_text_ns is None or usage is None or usage.get("prompt_tokens") != len(prompt)
            or usage.get("completion_tokens") != 8 or finish != "length"):
        raise ValueError(f"incomplete bounded completion for {offer_id}")
    return {"id": offer_id, "seed": seed, "promptTokens": len(prompt), "completionTokens": 8,
            "finish": finish, "firstTextNs": first_text_ns - started, "elapsedNs": finished - started,
            "visibleSha256": sha256("".join(text).encode()).hexdigest()}


def main():
    from transformers import AutoTokenizer

    model_path, model, url = sys.argv[1:]
    output = Path(os.environ["OUTPUT_DIR"])
    plan = json.loads((Path(__file__).parent / "output-plan.json").read_bytes())
    start = int(os.environ["RUBIN_OUTPUT_START"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    vocabulary = tokenizer.encode(
        "A request arrives with ordinary text about scheduling, history, reasoning, "
        "memory, workers, messages, books, maps, numbers, documents and calendars. "
        "Measure the response while several other readers use the application.", add_special_tokens=False)
    prompt = random.Random(9173).choices(vocabulary, k=plan["promptTokens"])
    digest = sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
    if digest != plan["promptSha256"]:
        raise ValueError("the tokenizer did not reconstruct the frozen long prompt")
    with (output / "trials.jsonl").open("x") as stream:
        for index, seed in enumerate(plan["seedOrders"][start - 1], 1):
            row = capture(url, model, prompt, f"rubin-output-{start}-{index}", seed)
            row["promptSha256"] = digest
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            stream.flush()


if __name__ == "__main__":
    main()
