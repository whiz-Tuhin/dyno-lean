"""Repeat the stock split workload with passive stream and cache-usage capture."""

from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from dynosim.capture import json_bytes, sha256
from experiments.live_engine_codesign import observe, request_body
from experiments.ops.trtllm_smoke.serve import CompletionHTTPError, post
from replay import main, window

STOCK_KIND = "gb300-trtllm-stock-reference-stability"
CACHE_FIELDS = ("enable_block_reuse", "enable_partial_reuse", "copy_on_partial_reuse")
CACHE_FILE = "cache-defaults.json"


def inspect_cache_defaults(plan: dict, output: Path) -> dict:
    # Import in a short-lived process to keep the serving driver's CUDA state unchanged.
    code = """
from importlib.metadata import version
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
import json
import sys
cfg = KvCacheConfig()
print(json.dumps({
    'dynamoVersion': version('ai-dynamo'),
    'tensorrtLlmVersion': version('tensorrt_llm'),
    'defaults': {name: getattr(cfg, name) for name in sys.argv[1:]},
}))
"""
    raw = subprocess.check_output([sys.executable, "-B", "-c", code, *CACHE_FIELDS], text=True, timeout=90,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    # Installed packages may emit startup logs before their JSON line.
    receipt = json.loads(raw.splitlines()[-1])
    if (receipt["defaults"] != plan["cacheDefaults"] or receipt["dynamoVersion"] != plan["dynamoVersion"]
            or receipt["tensorrtLlmVersion"] != plan["tensorrtLlmVersion"]):
        raise ValueError("installed stock cache defaults or versions differ from the sealed diagnostic")
    data = json_bytes(receipt)
    (output / CACHE_FILE).write_bytes(data)
    return {"diagnostic": STOCK_KIND, "cacheDefaultsSha256": sha256(data)}


def wait_for_stock_route(port: int, request: dict) -> dict:
    # File discovery can expose model cards immediately before the frontend admits the prefill worker to its routing pool.
    ready_deadline = time.monotonic() + 5
    while True:
        try:
            return post(port, request)
        except CompletionHTTPError as error:
            if error.status != 503 or time.monotonic() >= ready_deadline:
                raise
        print("Stock route smoke received HTTP 503 while waiting for worker registration.", flush=True)
        time.sleep(.1)


def capture_window(port: int, plan: dict) -> dict:
    capture = window(port, plan, observe_request=partial(observe, capture_stream_details=True))
    by_id = {row["id"]: row for row in plan["requests"]}
    forward = plan["postWindowProbeIds"]
    probes = []
    for repeat, case_ids in enumerate((forward, reversed(forward)), start=1):
        for case_id in case_ids:
            original = by_id[case_id]
            row = {**original, "id": f"post-window-{repeat}-{case_id}", "arrivalUs": 0}
            origin = time.perf_counter_ns()
            observed = observe(port, row, request_body(plan["model"], row), origin,
                               origin + 30_000_000_000, True, capture_stream_details=True)
            probes.append({"sourceCaseId": case_id, "repeat": repeat, "startedMonotonicNs": origin, **observed})
    capture["postWindowProbes"] = probes
    return capture


if __name__ == "__main__":
    main(capture_window=capture_window, preflight=inspect_cache_defaults, startup_smoke=wait_for_stock_route)
