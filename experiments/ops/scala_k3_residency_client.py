"""Drive a fixed, greedy Kimi K3 residency workload and retain native output IDs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
from threading import Barrier
from time import monotonic_ns

import requests


CLIENTS = 48
INPUT_TOKENS = 65536
OUTPUT_TOKENS = 512
SEED = 20261119
STREAM_IDLE_TIMEOUT_SECONDS = 420


def request_rows(url, label, seed=SEED):
    generator = random.Random(seed)
    prompts = [[generator.randrange(1000, 150000) for _ in range(INPUT_TOKENS)] for _ in range(CLIENTS)]
    start = Barrier(CLIENTS + 1, timeout=45)

    def run(item):
        index, prompt = item
        identity = f"{label}-{index:02d}"
        payload = {"rid": identity, "input_ids": prompt, "stream": True,
                   "sampling_params": {"temperature": 0.0, "max_new_tokens": OUTPUT_TOKENS, "ignore_eos": True}}
        prompt_digest = hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
        start.wait()
        offered = monotonic_ns()
        tokens, arrivals, finish = [], [], None
        # A cold wave can take more than three minutes to reach the last request's first token.
        with requests.post(url + "/generate", json=payload, stream=True,
                           timeout=(10, STREAM_IDLE_TIMEOUT_SECONDS)) as response:
            response.raise_for_status()
            for raw in response.iter_lines(chunk_size=1024):
                if not raw.startswith(b"data: ") or raw == b"data: [DONE]":
                    continue
                if finish is not None:
                    raise ValueError(f"{identity} emitted another response after its terminal result")
                result = json.loads(raw[6:])
                ids, meta = result["output_ids"], result["meta_info"]
                produced = meta["completion_tokens"]
                if produced < len(tokens) or produced > OUTPUT_TOKENS:
                    raise ValueError(f"{identity} changed the cumulative completion count")
                delta = produced - len(tokens)
                if len(ids) == produced and ids[:len(tokens)] == tokens:
                    ids = ids[len(tokens):]
                if len(ids) != delta or any(type(token) is not int or token < 0 for token in ids):
                    raise ValueError(f"{identity} did not provide native output IDs for each streamed token")
                tokens.extend(ids)
                arrivals.extend([monotonic_ns()] * delta)
                finish = meta.get("finish_reason")
        if len(tokens) != OUTPUT_TOKENS or not isinstance(finish, dict) or finish.get("type") != "length":
            raise ValueError(f"{identity} did not complete the fixed-length workload")
        return {"id": identity, "inputSha256": prompt_digest, "outputIds": tokens,
                "offeredNs": offered, "arrivalsNs": arrivals, "finishReason": finish}

    with ThreadPoolExecutor(max_workers=CLIENTS) as workers:
        futures = [workers.submit(run, item) for item in enumerate(prompts)]
        print(f"{label}: offering {CLIENTS} requests with {INPUT_TOKENS} input tokens each", flush=True)
        start.wait()
        rows = [future.result() for future in futures]
    last_first_token = max(row["arrivalsNs"][0] - row["offeredNs"] for row in rows)
    print(f"{label}: completed {len(rows)} requests, max first-token delay {last_first_token / 1e9:.1f} s", flush=True)
    return rows


def read_scala_state(url):
    result = requests.get(url + "/server_info", timeout=(10, 30))
    result.raise_for_status()
    workers = result.json()["internal_states"]
    return [state["scala_transfer_stats"] for state in workers]


def decode_window(rows):
    begin = max(row["arrivalsNs"][1] for row in rows)
    end = min(row["arrivalsNs"][-1] for row in rows)
    tokens = sum(begin <= ns <= end for row in rows for ns in row["arrivalsNs"])
    if begin >= end or tokens < len(rows):
        raise ValueError("the client did not observe all requests decoding together")
    return {"windowNs": end - begin, "decodeTokens": tokens}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    warm = request_rows(args.url, "warm", SEED + 1)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "warm.json").write_text(json.dumps(warm, separators=(",", ":")) + "\n")
    for trial in range(1, 3):
        before = read_scala_state(args.url)
        rows = request_rows(args.url, f"measure-{trial}")
        after = read_scala_state(args.url)
        record = {"schemaVersion": 1, "clients": CLIENTS, "inputTokens": INPUT_TOKENS,
                  "outputTokens": OUTPUT_TOKENS, "before": before, "after": after, "offers": rows,
                  **decode_window(rows)}
        output = args.output / f"measure-{trial}.json"
        output.write_text(json.dumps(record, separators=(",", ":")) + "\n")
        print(f"trial {trial}: {record['decodeTokens'] * 10**9 / record['windowNs']:.1f} output tokens/s", flush=True)
