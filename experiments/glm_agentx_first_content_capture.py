"""Observe the native AgentX content selected for TTFT after a request completes."""

from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
from time import time_ns


ENV = "DYNO_LEAN_AGENTX_FIRST_CONTENT"
DIRECTORY = "/logs/agentic/dyno-lean-first-content"
KIND = "agentx-first-content"
SOURCE_HASHES = {
    "records.inference_result_parser": "21a00e0f005bf907f289d544c6002985719dd083544227aa485d26122a540ca3",
    "endpoints.openai_chat": "1560670c574c9633411e2171717be8ba7eacdbe3429a820250bfcbb2fbb54b22",
    "common.models.record_models": "43f818a03b55de6c23d714987bf95b7b7713c044a30d691b35dc03618999d65c",
    "metrics.types.ttft_metric": "c7387399f5bcef3e2be6b066756dee0fcface22d6d1211817ed0f3986bfaad3c",
    "metrics.types.time_to_first_output_token_metric": "aacca5ddf1b90f57e98190ab7ff5df8392e0d39e4984c238438d2beb92083383",
}


def request_fields(payload):
    if not payload:
        return {}
    try:
        value = json.loads(payload)
    except (TypeError, ValueError):
        return {}
    if not isinstance(value, dict):
        return {}
    stop = value.get("stop")
    if stop is None or isinstance(stop, str):
        count = int(bool(stop))
    elif isinstance(stop, list) and all(isinstance(item, str) for item in stop):
        count = len(stop)
    else:
        count = None
    return {"bodySha256": sha256(payload).hexdigest(), "stopSequences": count}


def first_chat_frame(endpoint, raw_responses, first):
    matches = []
    for response in raw_responses:
        if response.perf_ns != first.perf_ns:
            continue
        value = response.get_json()
        if isinstance(value, dict) and endpoint._parse_json_response(response.perf_ns, value) == first:
            matches.append(value)
    if len(matches) != 1:
        return {"matchingFrames": len(matches)}
    # Digest the same JSON object used by the native endpoint. No response strings are retained.
    frame = matches[0]
    digest = sha256(json.dumps(frame, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()
    choice = frame["choices"][0]
    return {"matchingFrames": 1, "chatObjectSha256": digest, "wireLogprobs": bool(choice.get("logprobs"))}


def observe(method, endpoint_cls, ttft_metric, ttfo_metric, missing_metric, emit):
    @wraps(method)
    async def parse(self, request_record):
        # The native parser releases its own reference to this list after extraction.
        raw_responses = request_record.responses
        result = await method(self, request_record)
        info = request_record.request_info
        if (result.has_error or info is None or not info.x_request_id or
                type(self.endpoint) is not endpoint_cls or not result.content_responses):
            return result
        first = result.content_responses[0]
        ttft = ttft_metric._parse_record(None, result, {})
        if ttft != first.perf_ns - request_record.start_perf_ns:
            raise ValueError("first AgentX content disagrees with the native TTFT metric")
        try:
            ttfo = ttfo_metric._parse_record(None, result, {})
        except missing_metric:
            ttfo = None
        emit({"requestId": info.x_request_id, "ttftNs": ttft, "ttfoNs": ttfo,
              "firstContentKind": type(first.data).__name__,
              **request_fields(info.payload_bytes), **first_chat_frame(self.endpoint, raw_responses or (), first)})
        return result

    return parse


def install(output, job_id):
    from importlib import import_module

    from aiperf.common.exceptions import NoMetricValue

    if version("agentx-harness") != "1.0.14" or not job_id.isascii() or not job_id.isdecimal():
        raise ValueError("first-content capture needs the pinned AgentX harness and a numeric Slurm job ID")
    modules = {name: import_module(f"aiperf.{name}") for name in SOURCE_HASHES}
    if any(sha256(Path(module.__file__).read_bytes()).hexdigest() != SOURCE_HASHES[name] for name, module in modules.items()):
        raise ValueError("the installed AgentX metric or response parser differs from the pinned source")
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    prefix = f"{job_id}-{socket.gethostname()}-{time_ns()}"

    def emit(row):
        path = output / f"{prefix}-{os.getpid()}.jsonl"
        line = json.dumps({"kind": KIND, "jobId": job_id, **row}, separators=(",", ":")).encode() + b"\n"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "wb", buffering=0) as journal:
            journal.write(line)

    parser = modules["records.inference_result_parser"].InferenceResultParser
    parser.parse_request_record = observe(parser.parse_request_record, modules["endpoints.openai_chat"].ChatEndpoint,
                                         modules["metrics.types.ttft_metric"].TTFTMetric,
                                         modules["metrics.types.time_to_first_output_token_metric"].TimeToFirstOutputTokenMetric,
                                         NoMetricValue, emit)
