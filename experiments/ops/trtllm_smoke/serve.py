#!/usr/bin/env python3
"""Serve one Qwen3-0.6B prefill/decode pair and prove a live handoff."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import errno
import hashlib
import http.client
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def free_system_port(excluded: set[int]) -> int:
    # DYN_SYSTEM_PORT is parsed as a signed 16-bit value by the runtime.
    for port in range(19000, 19100):
        if port in excluded:
            continue
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
                return port
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
    raise RuntimeError("no free Dynamo system port in 19000–19099")


def get(port: int, path: str, timeout: float = 2) -> bytes:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"GET {path}: HTTP {response.status} {body[:200]!r}")
        return body
    finally:
        connection.close()


class CompletionHTTPError(RuntimeError):
    """A completion endpoint returned an unsuccessful HTTP status."""

    def __init__(self, status: int, body: bytes):
        self.status = status
        super().__init__(f"POST /v1/completions: HTTP {status} {body[:300]!r}")


def post(port: int, body: dict, timeout: float = 90) -> dict:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("POST", "/v1/completions", json.dumps(body).encode(),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        raw = response.read()
        if response.status != 200:
            raise CompletionHTTPError(response.status, raw)
        return json.loads(raw)
    finally:
        connection.close()


def model_cards(discovery: Path, model: str) -> list[dict]:
    cards = []
    for path in sorted((discovery / "v1" / "mdc").glob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        record = json.loads(path.read_bytes())
        if record.get("type") == "Model" and record.get("card_json", {}).get("display_name") == model:
            cards.append(record)
    return cards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("/model"))
    parser.add_argument("--stage-dir", type=Path, default=Path("/stage"))
    parser.add_argument("--output", type=Path, default=Path("/output"))
    parser.add_argument("--model", default="Qwen3-0.6B")
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument("--reference-cases", type=Path,
                        help="capture both isolated passes of the sealed token-reference cases after the route smoke")
    parser.add_argument("--expected-model-config-sha256",
                         default="660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd")
    args = parser.parse_args()

    sys.path.insert(0, "/runner")
    from experiments.live_http_ab import process, wait_for_model

    model_config = args.model_dir / "config.json"
    for required in (model_config, args.stage_dir / "prefill.yaml", args.stage_dir / "decode.yaml"):
        if not required.is_file():
            raise FileNotFoundError(required)
    model_config_sha = sha256(model_config)
    if model_config_sha != args.expected_model_config_sha256:
        raise RuntimeError(f"Qwen config identity mismatch: {model_config_sha}")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"output directory must be empty: {args.output}")

    http_port = free_port()
    system_ports = (free_system_port({http_port}), free_system_port({http_port}))
    while system_ports[1] == system_ports[0]:
        system_ports = (system_ports[0], free_system_port({http_port, system_ports[0]}))
    if len(set((http_port, *system_ports))) != 3:
        raise RuntimeError("could not reserve distinct local ports")
    discovery = args.output / "discovery"
    discovery.mkdir()
    common = dict(os.environ)
    common.update(DYN_DISCOVERY_BACKEND="file", DYN_FILE_KV=str(discovery), DYN_REQUEST_PLANE="tcp",
                  DYN_EVENT_PLANE="zmq", DYN_SYSTEM_HOST="127.0.0.1", DYN_LOG="info",
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TQDM_DISABLE="1")
    frontend_env = {**common, "DYN_SYSTEM_PORT": "0"}
    frontend = [sys.executable, "-m", "dynamo.frontend", "--router-mode", "kv",
                "--http-host", "127.0.0.1", "--http-port", str(http_port)]
    workers = []
    worker_args = []
    with ExitStack() as stack:
        server = stack.enter_context(process(frontend, frontend_env, args.output / "frontend.log"))
        for rank, role in enumerate(("prefill", "decode")):
            env = {**common, "CUDA_VISIBLE_DEVICES": str(rank), "DYN_SYSTEM_PORT": str(system_ports[rank])}
            config = args.stage_dir / f"{role}.yaml"
            command = [sys.executable, "-m", "dynamo.trtllm", "--model-path", str(args.model_dir),
                       "--served-model-name", args.model, "--extra-engine-args", str(config),
                       "--disaggregation-mode", role]
            if role == "prefill":
                command.append("--publish-kv-events")
            worker_args.append(command)
            workers.append(stack.enter_context(
                process(command, env, args.output / f"{role}.log")))

        children = (server, *workers)
        served = wait_for_model(http_port, children, timeout=args.startup_timeout)
        if served != args.model:
            raise RuntimeError(f"served model {served!r} != expected {args.model!r}")
        deadline = time.monotonic() + args.startup_timeout
        cards = []
        while time.monotonic() < deadline:
            cards = model_cards(discovery, args.model)
            if len(cards) >= 2:
                break
            if any(child.poll() is not None for child in children):
                raise RuntimeError("frontend or worker exited before both discovery cards registered")
            time.sleep(0.2)
        observed = {card["card_json"].get("worker_type"): card for card in cards}
        if set(observed) != {"prefill", "decode"} or len(cards) != 2:
            raise RuntimeError(f"expected one prefill and one decode discovery card; saw {list(observed)}")
        instance_ids = {role: card.get("instance_id") for role, card in observed.items()}
        if not all(instance_ids.values()) or instance_ids["prefill"] == instance_ids["decode"]:
            raise RuntimeError(f"prefill/decode registrations are not distinct: {instance_ids}")

        payload = {"model": args.model, "prompt": "Write a short greeting.", "stream": False,
                   "temperature": 0, "ignore_eos": True, "max_tokens": 8,
                   "nvext": {"extra_fields": ["worker_id"]}}
        reply = post(http_port, payload)
        usage = reply.get("usage", {})
        route = (reply.get("nvext") or {}).get("worker_id") or {}
        if (usage.get("completion_tokens") != 8
                or route.get("prefill_worker_id") != instance_ids["prefill"]
                or route.get("decode_worker_id") != instance_ids["decode"]):
            raise RuntimeError(f"smoke response did not prove 8 tokens through both expected roles: "
                               f"usage={usage}, route={route}, registrations={instance_ids}")

        try:
            trtllm_version = version("tensorrt_llm")
        except PackageNotFoundError:
            trtllm_version = "unknown"

        result = {
            "schemaVersion": 1,
            "kind": "qwen3-0.6b-trtllm-pd-smoke",
            "model": args.model,
            "modelConfigSha256": model_config_sha,
            "machine": platform.machine(),
            "tensorrtLlmVersion": trtllm_version,
            "expectedContainerImage": "nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime@sha256:"
                                     "46e8aff664e29cb42d302f557188cba25c2adf69db46671c605424c65bcbeb30",
            "frontendPort": http_port,
            "workerSystemPorts": list(system_ports),
            "workerGpuOrdinal": {"prefill": 0, "decode": 1},
            "workerArgs": {"prefill": worker_args[0], "decode": worker_args[1]},
            "workerInstanceIds": instance_ids,
            "route": route,
            "completionTokens": usage["completion_tokens"],
            "completionText": reply["choices"][0].get("text", ""),
            "roleConfigsSha256": {role: sha256(args.stage_dir / f"{role}.yaml")
                                   for role in ("prefill", "decode")},
        }
        (args.output / "smoke.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        if args.reference_cases is not None:
            from reference import capture

            reference = capture(http_port, args.model, args.reference_cases, args.output)
            print(json.dumps({"referenceCases": len(reference["references"]),
                              "referenceObservations": reference["observations"], "verified": reference["verified"]}))


if __name__ == "__main__":
    main()
