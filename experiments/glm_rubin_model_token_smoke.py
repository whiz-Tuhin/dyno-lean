"""Serve the pinned GLM checkpoint with two local GPU roles and record diagnostic SSE."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import socket
import sys
import time

from dynosim.capture import json_bytes
from .live_http_ab import free_port, process, wait_for_model
from .qualify_glm_c640_frontend_wire import frames, inspect_stream, parsed_client_frames


MODEL_NAME = "GLM-5.3-NVFP4"
MODEL_PATH = "/model"
FROZEN_BODY = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "Name one primary color."}],
               "temperature": 0, "seed": 37, "stream": True, "max_tokens": 8}
ARMS = ("warmup", "stock-before", "diagnostic", "stock-after")


def launch_commands(stage, ports, role):
    grpc_port = ports[role]
    engine = [sys.executable, "-B", "-m", "tensorrt_llm.commands.serve", MODEL_PATH, "--grpc", "--grpc-protocol",
              "openengine", "--host", "127.0.0.1", "--port", str(grpc_port), "--served_model_name", MODEL_NAME,
              "--extra_llm_api_options", str(stage / f"{role}.yaml"), "--tensor_parallel_size", "2",
              "--moe_expert_parallel_size", "2", "--pipeline_parallel_size", "1"]
    sidecar = [sys.executable, "-B", "-m", "dynamo.trtllm.sidecar", "--model-path", MODEL_PATH,
               "--grpc-endpoint", f"127.0.0.1:{grpc_port}", "--disaggregation-mode", role, "--context-length", "2048",
               "--grpc-startup-deadline-secs", "420", "--discovery-backend", "file", "--request-plane", "tcp"]
    return engine, sidecar


def capture(port, job, arm, directory):
    body = dict(FROZEN_BODY)
    if arm == "diagnostic":
        body["nvext"] = {"extra_fields": ["completion_token_ids"]}
    request_id = f"glm-smoke-{job}-{arm}"
    trace_id = sha256(request_id.encode()).hexdigest()
    encoded = json_bytes(body)
    headers = {"Content-Type": "application/json", "X-Request-ID": request_id,
               "traceparent": f"00-{trace_id[:32]}-{trace_id[32:48]}-01"}
    (directory / f"{arm}-request.json").write_bytes(encoded)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120 if arm == "warmup" else 60)
    try:
        connection.request("POST", "/v1/chat/completions", encoded, headers)
        response = connection.getresponse()
        raw = response.read()
    finally:
        connection.close()
    (directory / f"{arm}.sse").write_bytes(raw)
    if response.status != 200:
        raise ValueError(f"{arm} returned HTTP {response.status}; see the captured response")
    events = inspect_stream(raw)
    if not events or any("error" in event for event in events) or not any(
            choice.get("finish_reason") for event in events for choice in event.get("choices", ())):
        raise ValueError(f"{arm} did not emit a complete generated response")
    return {"requestId": request_id, "traceIdSent": trace_id[:32], "bodySha256": sha256(encoded).hexdigest(),
            "responseSha256": sha256(raw).hexdigest(), "sseFrames": len(events)}


def wait_engine_ports(ports, children):
    pending = set(ports)
    deadline = time.monotonic() + 420
    while pending and time.monotonic() < deadline:
        if any(child.poll() is not None for child in children):
            raise RuntimeError("a TensorRT-LLM or Dynamo process exited during startup")
        for port in tuple(pending):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    pending.remove(port)
            except OSError:
                continue
        if pending:
            time.sleep(0.5)
    if pending:
        raise TimeoutError("both model roles must open their OpenEngine listeners")


def run(stage, output):
    job = os.environ["SLURM_JOB_ID"]
    if not job.isascii() or not job.isdecimal():
        raise ValueError("expected a Slurm allocation")
    discovery = output / "discovery"
    discovery.mkdir()
    env = {name: value for name, value in os.environ.items() if not name.startswith("DYN_")}
    env.update(DYN_EVENT_PLANE="zmq", DYN_HOST_IP="127.0.0.1", DYN_EVENT_PLANE_HOST="127.0.0.1",
               DYN_TCP_RPC_HOST="127.0.0.1", DYN_TCP_RESPONSE_STREAM_HOST="127.0.0.1", DYN_FILE_KV=str(discovery),
               DYN_LOG="info", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", NCCL_SOCKET_IFNAME="lo",
               UCX_TLS="cuda_ipc,cuda_copy,sm,self,tcp", TLLM_LOG_LEVEL="INFO", OMP_NUM_THREADS="8")
    engine_env = dict(env, PYTHONPATH=f"{stage}/overlay-packet/bootstrap:{env['PYTHONPATH']}",
                      DYNO_LEAN_GLM_FIRST_TOKEN="1", DYNO_LEAN_GLM_FIRST_TOKEN_STRIDE="1",
                      DYNO_LEAN_GLM_TRACE_SCOPE="glm-c640")
    ports = {role: free_port() for role in ("prefill", "decode", "frontend")}
    if len(set(ports.values())) != len(ports):
        raise RuntimeError("selected duplicate local ports")
    frontend = [sys.executable, "-B", "-m", "dynamo.frontend", "--discovery-backend", "file", "--request-plane", "tcp",
                "--http-host", "127.0.0.1", "--http-port", str(ports["frontend"]), "--enforce-disagg"]
    observations = {}
    with ExitStack() as stack:
        children = []
        for role, gpus in (("prefill", "0,1"), ("decode", "2,3")):
            engine, sidecar = launch_commands(stage, ports, role)
            children.append(stack.enter_context(process(engine, {**engine_env, "CUDA_VISIBLE_DEVICES": gpus},
                                                        output / f"{role}-engine.log")))
            children.append(stack.enter_context(process(sidecar, {**env, "CUDA_VISIBLE_DEVICES": ""},
                                                        output / f"{role}-sidecar.log")))
        children.append(stack.enter_context(process(frontend, {**env, "CUDA_VISIBLE_DEVICES": ""}, output / "frontend.log")))
        wait_engine_ports((ports["prefill"], ports["decode"]), children)
        if wait_for_model(ports["frontend"], tuple(children), timeout=25) != MODEL_NAME:
            raise ValueError("the Dynamo frontend registered an unexpected model")
        for arm in ARMS:
            observations[arm] = capture(ports["frontend"], job, arm, output)
    (output / "capture.json").write_bytes(json_bytes({"schemaVersion": 1, "kind": "glm-rubin-model-token-smoke",
                                                        "slurmJobId": job, "arms": observations}))


def qualify_capture(directory):
    capture_record = json.loads((directory / "capture.json").read_bytes())
    if (capture_record.get("schemaVersion") != 1 or capture_record.get("kind") != "glm-rubin-model-token-smoke" or
            set(capture_record.get("arms", ())) != set(ARMS)):
        raise ValueError("capture lacks the complete model smoke request sequence")
    streams = {}
    diagnostic_options = {"nvext": {"extra_fields": ["completion_token_ids"]}}
    for arm, observed in capture_record["arms"].items():
        body = (directory / f"{arm}-request.json").read_bytes()
        raw = (directory / f"{arm}.sse").read_bytes()
        expected = {**FROZEN_BODY, **diagnostic_options} if arm == "diagnostic" else FROZEN_BODY
        if (json.loads(body) != expected or sha256(body).hexdigest() != observed["bodySha256"] or
                sha256(raw).hexdigest() != observed["responseSha256"]):
            raise ValueError(f"model smoke body or response digest mismatch for {arm}")
        streams[arm] = frames(inspect_stream(raw))
        if len(streams[arm]) != observed["sseFrames"]:
            raise ValueError(f"model smoke response count changed for {arm}")
    before, after = streams["stock-before"], streams["stock-after"]
    diagnostic = streams["diagnostic"]
    stable = before == after
    projected_parity = stable and [frame["response"] for frame in before] == [frame["response"] for frame in diagnostic]
    selected = parsed_client_frames(directory, {"stock-before": False, "diagnostic": True, "stock-after": False})
    first_ids = selected["diagnostic"].get("firstContentTokenIds", [])
    first_position = selected["diagnostic"].get("priorFramesMetadataOnly") is True
    return {**capture_record, "stockFramesRepeated": stable, "diagnosticProjectionMatched": projected_parity,
            "clientFirstContentTokenIds": first_ids, "firstWirePositionVerified": first_position,
            "status": "model_smoke_checked" if projected_parity and first_ids and first_position else "inconclusive",
            "measurementScope": "One Rubin node, native GLM-5.3, separate prefill/decode roles, and a bounded diagnostic request"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--stage", type=Path)
    modes.add_argument("--verify-capture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.verify_capture is not None:
        args.output.write_bytes(json_bytes(qualify_capture(args.verify_capture)))
    else:
        run(args.stage, args.output)


if __name__ == "__main__":
    main()
