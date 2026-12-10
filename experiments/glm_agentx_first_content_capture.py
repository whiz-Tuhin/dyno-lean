"""Observe the native AgentX content selected for TTFT after a request completes."""

from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
from struct import pack
from time import time_ns


ENV = "DYNO_LEAN_AGENTX_FIRST_CONTENT"
TOKEN_IDS_ENV = "DYNO_LEAN_AGENTX_REQUEST_TOKEN_IDS"
DIRECTORY = "/logs/agentic/dyno-lean-first-content"
KIND = "agentx-first-content"
OUTPUT_ENV = "DYNO_LEAN_AGENTX_OUTPUT_PARITY"
OUTPUT_JOURNAL = "dyno-lean-agentx-outputs"
OUTPUT_DIRECTORY = f"/logs/agentic/{OUTPUT_JOURNAL}"
OUTPUT_KIND = "agentx-completion-digest"
_OUTPUT = ContextVar("agentx_completion_digest", default=None)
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
    extension = value.get("nvext")
    fields = extension.get("extra_fields") if isinstance(extension, dict) else None
    return {"bodySha256": sha256(payload).hexdigest(), "stopSequences": count,
            "completionTokenIdsRequested": isinstance(fields, list) and "completion_token_ids" in fields}


def metadata_frame(value):
    if not isinstance(value, dict) or value.get("object") != "chat.completion.chunk":
        return False
    choices = value.get("choices")
    if choices == []:
        return bool(value.get("usage")) and not value.get("nvext")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return False
    choice = choices[0]
    delta = choice.get("delta")
    return (choice.get("index") == 0 and isinstance(delta, dict) and set(delta) <= {"role", "content"}
            and delta.get("role") == "assistant" and delta.get("content") in (None, "") and not choice.get("finish_reason")
            and not choice.get("logprobs") and not value.get("nvext"))


def first_chat_frame(endpoint, raw_responses, first, *, with_token_ids=False):
    matches = []
    # Looking for the selected frame reparses it after the native parser has recorded its tokens.
    prior_output = _OUTPUT.set(None)
    try:
        for index, response in enumerate(raw_responses):
            if response.perf_ns != first.perf_ns:
                continue
            value = response.get_json()
            if isinstance(value, dict) and endpoint._parse_json_response(response.perf_ns, value) == first:
                matches.append((index, value))
    finally:
        _OUTPUT.reset(prior_output)
    if len(matches) != 1:
        return {"matchingFrames": len(matches)}
    # Digest the same JSON object used by the native endpoint. No response strings are retained.
    index, frame = matches[0]
    digest = sha256(json.dumps(frame, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()
    choice = frame["choices"][0]
    matched = {"matchingFrames": 1, "chatObjectSha256": digest, "wireLogprobs": bool(choice.get("logprobs"))}
    extension = frame.get("nvext")
    ids = extension.get("completion_token_ids") if isinstance(extension, dict) else None
    if with_token_ids and len(frame["choices"]) == 1 and isinstance(ids, list) and ids and all(
            type(token) is int and 0 <= token < 2**32 for token in ids):
        matched["firstContentTokenIds"] = ids
        matched["priorFramesMetadataOnly"] = all(metadata_frame(response.get_json()) for response in raw_responses[:index])
    return matched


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
        fields = request_fields(info.payload_bytes)
        emit({"requestId": info.x_request_id, "ttftNs": ttft, "ttfoNs": ttfo,
              "firstContentKind": type(first.data).__name__,
              **fields, **first_chat_frame(self.endpoint, raw_responses or (), first,
                                           with_token_ids=fields.get("completionTokenIdsRequested", False))})
        return result

    return parse


def pinned_modules():
    from importlib import import_module

    if version("agentx-harness") != "1.0.14":
        raise ValueError("first-content capture needs the pinned AgentX harness")
    modules = {name: import_module(f"aiperf.{name}") for name in SOURCE_HASHES}
    if any(sha256(Path(module.__file__).read_bytes()).hexdigest() != SOURCE_HASHES[name] for name, module in modules.items()):
        raise ValueError("the installed AgentX metric or response parser differs from the pinned source")
    return modules


def request_token_ids(format_payload):
    @wraps(format_payload)
    def format_diagnostic(self, request_info):
        payload = format_payload(self, request_info)
        extension = payload.get("nvext", {})
        if payload.get("stream") is not True or not isinstance(extension, dict):
            raise ValueError("first-token identity capture requires streaming and an object-valued nvext")
        fields = extension.get("extra_fields", [])
        if not isinstance(fields, list) or not all(isinstance(field, str) for field in fields):
            raise ValueError("first-token identity capture requires a list of nvext extra fields")
        if "completion_token_ids" not in fields:
            payload["nvext"] = {**extension, "extra_fields": [*fields, "completion_token_ids"]}
        return payload

    return format_diagnostic


class CompletionDigest:
    """Hash ordered token IDs from JSON the native parser has already decoded."""

    def __init__(self):
        self.digest = sha256()
        self.count = 0
        self.finish = None
        self.invalid = False

    def add(self, frame):
        self.invalid = self.invalid or not self._add(frame)

    def _add(self, frame):
        if not isinstance(frame, dict):
            return False
        if frame.get("object") != "chat.completion.chunk" or "error" in frame:
            return False
        choices = frame.get("choices")
        if not isinstance(choices, list) or len(choices) > 1:
            return False
        extension = frame.get("nvext")
        ids = extension.get("completion_token_ids") if isinstance(extension, dict) else None
        if ids is not None and (not isinstance(ids, list) or
                                not all(type(token) is int and 0 <= token < 2**32 for token in ids)):
            return False
        if ids:
            if len(choices) != 1 or self.finish is not None:
                return False
            self.digest.update(pack(f"<{len(ids)}I", *ids))
            self.count += len(ids)
        if choices:
            choice, = choices
            if not isinstance(choice, dict) or choice.get("index") != 0:
                return False
            terminal = choice.get("finish_reason")
            if terminal is not None:
                if not isinstance(terminal, str) or not terminal or self.finish is not None:
                    return False
                self.finish = terminal
        return True

    def result(self):
        if self.invalid or not self.count or self.finish is None:
            return None
        return {"completionTokenCount": self.count, "completionTokenSha256": self.digest.hexdigest(),
                "finishReason": self.finish}


def observe_outputs(method, endpoint_cls, emit):
    @wraps(method)
    async def parse(self, request_record):
        info = request_record.request_info
        if info is None or not info.x_request_id or type(self.endpoint) is not endpoint_cls:
            return await method(self, request_record)
        output = CompletionDigest()
        token = _OUTPUT.set(output)
        try:
            result = await method(self, request_record)
        finally:
            _OUTPUT.reset(token)
        if not result.has_error:
            emit({"requestId": info.x_request_id, "result": output.result()})
        return result
    return parse


def install_output_parity(emit):
    modules = pinned_modules()
    parser = modules["records.inference_result_parser"].InferenceResultParser
    endpoint = modules["endpoints.openai_chat"].ChatEndpoint
    original_frame = endpoint._parse_json_response

    @wraps(original_frame)
    def parse_frame(self, perf_ns, frame):
        if (output := _OUTPUT.get()) is not None:
            output.add(frame)
        return original_frame(self, perf_ns, frame)

    endpoint.format_payload = request_token_ids(endpoint.format_payload)
    endpoint._parse_json_response = parse_frame
    parser.parse_request_record = observe_outputs(parser.parse_request_record, endpoint, emit)


def install(output, job_id, *, annotate_tokens=False):
    from aiperf.common.exceptions import NoMetricValue

    if not job_id.isascii() or not job_id.isdecimal():
        raise ValueError("first-content capture needs a numeric Slurm job ID")
    modules = pinned_modules()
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
    endpoint = modules["endpoints.openai_chat"].ChatEndpoint
    if annotate_tokens:
        endpoint.format_payload = request_token_ids(endpoint.format_payload)
    parser.parse_request_record = observe(parser.parse_request_record, endpoint,
                                         modules["metrics.types.ttft_metric"].TTFTMetric,
                                         modules["metrics.types.time_to_first_output_token_metric"].TimeToFirstOutputTokenMetric,
                                         NoMetricValue, emit)
