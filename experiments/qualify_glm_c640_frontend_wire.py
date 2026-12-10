"""Exercise the archived-version Dynamo frontend with deterministic backend token IDs."""

import argparse
import asyncio
from copy import deepcopy
from hashlib import file_digest, sha256
import http.client
from importlib import metadata
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import shutil
import sys

from dynosim.capture import json_bytes
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .glm_agentx_first_content_capture import first_chat_frame, pinned_modules
from .live_http_ab import free_port, process, wait_for_model


VERSION = "1.7.0.dev20261030"
TOKENS = [8, 12, 8, 14]
WHEEL_SHA256 = {
    "python": "5a22a97f5d35851799c91b15e9ead0f3039f26d4a72d7871d77a7dd0b339aa46",
    "runtimeX86": "c878e4030dd914a97cc9028c0a747f553173490551b7caae8bf8dc843b0d1f73",
    "publishedRuntimeArm64": "0b7dfb76001dc48102d68613b8c3a79b69cb49a4435cdc779778481b0075ced2",
}
LIBRARY_SHA256 = {
    "x86_64": "d10e67f1c6a412459311601bcd13f08a64e806a7825625e9efaf04bca3ebb5d1",
    "aarch64": "4322b0dd1bb11813d2a7779825b655ddfc8245d476bdb4da0552e584d7972462",
}
CASES = {"stock": {}, "extensions": {"nvext": {"extra_fields": ["completion_token_ids"]}},
         "idMode": {"return_tokens_as_token_ids": True},
         "idLogprobs": {"return_tokens_as_token_ids": True, "logprobs": True, "top_logprobs": 0}}
FIXTURE = Path(__file__).resolve().parents[1] / "examples/live-mocker-tokenizer"


async def serve(model):
    from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
    from dynamo.runtime import DistributedRuntime

    runtime = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp")
    endpoint = runtime.endpoint("dynamo.backend.generate")

    async def generate(_request):
        for index, token in enumerate(TOKENS):
            yield {"token_ids": [token], "finish_reason": "length" if index + 1 == len(TOKENS) else None}

    await register_model(ModelInput.Tokens, ModelType.Chat, endpoint, str(model), worker_type=WorkerType.Aggregated)
    await endpoint.serve_endpoint(generate)


def response(port, body, name):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("POST", "/v1/chat/completions", json_bytes(body),
                           {"Content-Type": "application/json", "X-Request-ID": name})
        result = connection.getresponse()
        return result.status, result.read()
    finally:
        connection.close()


def inspect_stream(raw):
    text = raw.decode()
    events = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
    if not events or events[-1] != "[DONE]":
        raise ValueError("the frontend did not complete its SSE response")
    return [json.loads(line) for line in events[:-1]]


def frames(events):
    rows = []
    for event in events:
        response = {name: value for name, value in event.items() if name not in ("id", "created")}
        extension = dict(response.pop("nvext", None) or {})
        tokens = extension.pop("completion_token_ids", None)
        if extension:
            response["nvext"] = extension
        rows.append({"response": response, "tokenIds": tokens})
    return rows


def check_streams(streams):
    stock = frames(streams["stock"])
    diagnostic = frames(streams["extensions"])
    payload = {"schemaVersion": 1, "kind": "frontend-wire-tokens", "stock": stock,
               "diagnostic": diagnostic, "expectedTokenIds": TOKENS}
    command = "check-frontend-wire-tokens"
    verdict = check(LEAN, payload, "accepted", command=command)
    changed = deepcopy(diagnostic)
    changed[0]["response"]["choices"][0]["delta"]["content"] = "changed"
    changed_delta = check(LEAN, {**payload, "diagnostic": changed}, "rejected", command=command)
    dropped = deepcopy(diagnostic)
    repeated_index = [index for index, row in enumerate(dropped) if 8 in (row["tokenIds"] or [])][-1]
    dropped[repeated_index]["tokenIds"].remove(8)
    missing_repeat = check(LEAN, {**payload, "diagnostic": dropped}, "rejected", command=command)
    alternatives = {name: {"sameProjectedStream": frames(streams[name]) == stock,
                           "framesWithTokenIds": sum(row["tokenIds"] is not None for row in frames(streams[name]))}
                    for name in ("idMode", "idLogprobs")}
    return {"leanVerdict": verdict, "mutationControls": {"changedContent": changed_delta["reason"],
                                                         "droppedRepeatedId": missing_repeat["reason"]},
            "alternativeCases": alternatives,
            "firstDiagnosticIds": next(row["tokenIds"] for row in diagnostic if row["tokenIds"]),
            "tokenIdsByFrame": [row["tokenIds"] for row in diagnostic],
            "stockFramesWithTokenIds": sum(row["tokenIds"] is not None for row in stock)}


def parsed_client_frames(directory, cases):
    modules = pinned_modules()
    endpoint = modules["endpoints.openai_chat"].ChatEndpoint(model_endpoint=None)
    sse = modules["common.models.record_models"].SSEMessage
    messages = {}
    for label, annotate in cases.items():
        raw = (directory / f"{label}.sse").read_text()
        replies = [sse.parse(line, index) for index, line in enumerate(raw.splitlines(), start=1) if line.startswith("data: ")]
        first = next((parsed for reply in replies if (parsed := endpoint.parse_response(reply)) and parsed.data), None)
        messages[label] = first_chat_frame(endpoint, replies, first, with_token_ids=annotate) if first else {"matchingFrames": 0}
    return messages


def check_client_frames(directory):
    messages = parsed_client_frames(directory, {"stock": False, "extensions": True})
    if (messages["stock"]["matchingFrames"] != 1 or messages["extensions"]["matchingFrames"] != 1 or
            "firstContentTokenIds" in messages["stock"] or messages["extensions"].get("firstContentTokenIds") != TOKENS[:1]):
        raise ValueError("the pinned AgentX parser failed to bind the frontend's diagnostic ID to first content")
    return {"matchedFirstContentInBothCases": True, "diagnosticFirstContentIds": messages["extensions"]["firstContentTokenIds"]}


def capture(directory):
    versions = {name: metadata.version(name) for name in ("ai-dynamo", "ai-dynamo-runtime")}
    if any(version != VERSION for version in versions.values()):
        raise ValueError("first-token frontend qualification needs the archived Dynamo wheel version")
    architecture = platform.machine()
    with Path(find_spec("dynamo._core").origin).open("rb") as binary:
        digest = file_digest(binary, "sha256").hexdigest()
    if digest != LIBRARY_SHA256.get(architecture):
        raise ValueError("the runtime library differs from the verified published wheel for this architecture")
    model = directory / "model"
    shutil.copytree(FIXTURE, model)
    tokenizer_config = model / "tokenizer_config.json"
    config = json.loads(tokenizer_config.read_bytes())
    config["chat_template"] = "{{ messages[0]['content'] }}"
    tokenizer_config.write_bytes(json_bytes(config))
    discovery = directory / "discovery"
    discovery.mkdir()
    env = {name: value for name, value in os.environ.items() if not name.startswith("DYN_")}
    env.update(DYN_EVENT_PLANE="zmq", DYN_HOST_IP="127.0.0.1", DYN_EVENT_PLANE_HOST="127.0.0.1",
               DYN_LOG="warn", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DYN_FILE_KV=str(discovery))
    port = free_port()
    frontend = [sys.executable, "-B", "-m", "dynamo.frontend", "--discovery-backend", "file", "--request-plane", "tcp",
                "--http-host", "127.0.0.1", "--http-port", str(port)]
    worker = [sys.executable, "-B", "-m", "experiments.qualify_glm_c640_frontend_wire", "--serve", str(model)]
    hashes = {}
    with (process(worker, env, directory / "worker.log") as backend,
          process(frontend, env, directory / "frontend.log") as server):
        name = wait_for_model(port, (backend, server), timeout=20)
        base = {"model": name, "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0, "stream": True, "max_tokens": len(TOKENS)}
        for label, extra in CASES.items():
            status, raw = response(port, {**base, **extra}, label)
            (directory / f"{label}.sse").write_bytes(raw)
            if status != 200:
                raise ValueError(f"{label} returned HTTP {status} in {directory}")
            inspect_stream(raw)
            hashes[label] = sha256(raw).hexdigest()
    return {"schemaVersion": 1, "kind": "glm-c640-dynamo-frontend-wire-capture", "versions": versions,
            "architecture": architecture, "slurmJobId": os.environ.get("SLURM_JOB_ID"),
            "nativeLibrarySha256": digest, "rawSseSha256ByCase": hashes}


def qualify_capture(directory, observed):
    architecture = observed["architecture"]
    if (observed.get("schemaVersion") != 1 or observed.get("kind") != "glm-c640-dynamo-frontend-wire-capture" or
            not LIBRARY_SHA256.get(architecture) or observed["nativeLibrarySha256"] != LIBRARY_SHA256[architecture] or
            observed["versions"] != {"ai-dynamo": VERSION, "ai-dynamo-runtime": VERSION} or
            set(observed["rawSseSha256ByCase"]) != set(CASES)):
        raise ValueError("the capture metadata does not bind the published runtime and the expected cases")
    streams = {}
    for label, digest in observed["rawSseSha256ByCase"].items():
        raw = (directory / f"{label}.sse").read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"captured response changed for {label}")
        streams[label] = inspect_stream(raw)
    return {**observed, "kind": "glm-c640-dynamo-frontend-wire-qualification",
            "publicWheelSha256": WHEEL_SHA256, "fixtureTokenIds": TOKENS,
            **check_streams(streams), "client": check_client_frames(directory),
            "measurementScope": (f"Published {architecture} Dynamo frontend, TCP, pinned AgentX parser, "
                                 "and deterministic CPU backend")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--capture-only", type=Path, help="record native SSE for separate Lean checking")
    mode.add_argument("--verify-capture", type=Path, help="check a previously recorded capture")
    mode.add_argument("--serve", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve is not None:
        asyncio.run(serve(args.serve))
    elif args.verify_capture is not None:
        directory = args.verify_capture.resolve()
        (directory / "result.json").write_bytes(json_bytes(qualify_capture(directory, json.loads(
            (directory / "capture.json").read_bytes()))))
    else:
        output = (args.output or args.capture_only).resolve()
        output.mkdir(parents=True)
        observed = capture(output)
        (output / "capture.json").write_bytes(json_bytes(observed))
        if args.output is not None:
            (output / "result.json").write_bytes(json_bytes(qualify_capture(output, observed)))


if __name__ == "__main__":
    main()
