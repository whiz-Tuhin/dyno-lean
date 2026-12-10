"""Serve the pinned GLM checkpoint with two local GPU roles and record diagnostic SSE."""

import argparse
from contextlib import ExitStack
from hashlib import file_digest, sha256
import http.client
import json
import os
from pathlib import Path
import re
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
TRACE_FILES = ("native-spans.jsonl", "first-token-events.log")
SIDECAR_ARMS = ("stock", "candidate")
PAIR_KIND = "glm-rubin-model-token-pair"


def launch_commands(stage, ports, role, sidecar_binary=None):
    grpc_port = ports[role]
    engine = [sys.executable, "-B", "-m", "tensorrt_llm.commands.serve", MODEL_PATH, "--grpc", "--grpc-protocol",
              "openengine", "--host", "127.0.0.1", "--port", str(grpc_port), "--openengine-metrics-port",
              str(ports[f"{role}-metrics"]), "--served_model_name", MODEL_NAME,
              "--extra_llm_api_options", str(stage / f"{role}.yaml"), "--tensor_parallel_size", "2",
              "--moe_expert_parallel_size", "2", "--pipeline_parallel_size", "1"]
    sidecar = [str(sidecar_binary)] if sidecar_binary else [sys.executable, "-B", "-m", "dynamo.trtllm.sidecar"]
    sidecar.extend(["--model-path", MODEL_PATH, "--grpc-endpoint", f"127.0.0.1:{grpc_port}",
                    "--disaggregation-mode", role, "--context-length", "2048", "--grpc-startup-deadline-secs", "420",
                    "--discovery-backend", "file", "--request-plane", "tcp"])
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


def wait_tcp_ports(ports, children, timeout):
    pending = set(ports)
    deadline = time.monotonic() + timeout
    while pending and time.monotonic() < deadline:
        if any(child.poll() is not None for child in children):
            raise RuntimeError("a diagnostic process exited during startup")
        for port in tuple(pending):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    pending.remove(port)
            except OSError:
                continue
        if pending:
            time.sleep(0.5)
    if pending:
        raise TimeoutError(f"diagnostic listeners did not open on ports {sorted(pending)}")


def wait_worker_registration(discovery, children):
    deadline = time.monotonic() + 25
    instances = discovery / "v1" / "instances"
    while time.monotonic() < deadline:
        if any(child.poll() is not None for child in children):
            raise RuntimeError("a diagnostic process exited before both worker roles registered")
        if all(any(instances.glob(f"dynamo%2F{role}%2Fgenerate%2F*")) for role in ("prefill", "backend")):
            return
        time.sleep(0.25)
    raise TimeoutError("both prefill and decode must register before the request sequence")


def start_collector(stack, stage, output, env, port):
    config = output / "otel-collector.json"
    config.write_bytes(json_bytes({
        "receivers": {"otlp": {"protocols": {"grpc": {"endpoint": f"127.0.0.1:{port}"}}}},
        "exporters": {"file/traces": {"path": str(output / TRACE_FILES[0]), "format": "json", "flush_interval": "1s"}},
        "service": {"telemetry": {"metrics": {"level": "none"}},
                    "pipelines": {"traces": {"receivers": ["otlp"], "exporters": ["file/traces"]}}},
    }))
    collector = stack.enter_context(process([str(stage / "otelcol-contrib"), "--config", str(config)], env,
                                             output / "otel-collector.log"))
    wait_tcp_ports((port,), (collector,), 15)
    return {"DYN_LIFECYCLE_TRACE_ENABLED": "1", "OTEL_EXPORT_ENABLED": "1", "OTEL_TRACES_EXPORTER": "otlp",
            "OTEL_LOGS_EXPORTER": "none", "OTEL_EXPORTER_OTLP_PROTOCOL": "grpc", "OTEL_TRACES_SAMPLE_RATIO": "1",
            "OTEL_EXPORTER_OTLP_ENDPOINT": f"http://127.0.0.1:{port}", "OTEL_BSP_SCHEDULE_DELAY": "250"}


def run(stage, output, *, capture_traces=False, sidecar_binary=None, workload=None, receive_stages=False,
        idle_batch_mode=None, handoff_phases=False, early_receive_mode=None, padding_trace=False, padding_elision_mode=None,
        receive_poll_brackets=False):
    job = os.environ["SLURM_JOB_ID"]
    if not job.isascii() or not job.isdecimal():
        raise ValueError("expected a Slurm allocation")
    discovery = output / "discovery"
    discovery.mkdir()
    cache = output / "cache"
    cache.mkdir(exist_ok=True)
    env = {name: value for name, value in os.environ.items() if not name.startswith(("DYN_", "OTEL_"))}
    env.update(DYN_EVENT_PLANE="zmq", DYN_HOST_IP="127.0.0.1", DYN_EVENT_PLANE_HOST="127.0.0.1",
               DYN_TCP_RPC_HOST="127.0.0.1", DYN_TCP_RESPONSE_STREAM_HOST="127.0.0.1", DYN_FILE_KV=str(discovery),
               DYN_LOG="info", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", NCCL_SOCKET_IFNAME="lo",
               UCX_TLS="cuda_ipc,cuda_copy,sm,self,tcp", TLLM_LOG_LEVEL="INFO", OMP_NUM_THREADS="8",
               XDG_CACHE_HOME=str(cache))
    engine_env = dict(env, PYTHONPATH=f"{stage}/overlay-packet/bootstrap:{env['PYTHONPATH']}",
                      DYNO_LEAN_GLM_FIRST_TOKEN="1", DYNO_LEAN_GLM_FIRST_TOKEN_STRIDE="1",
                      DYNO_LEAN_GLM_TRACE_SCOPE="glm-c640")
    if receive_stages:
        engine_env["DYNO_LEAN_GLM_RECEIVE_STAGES"] = "1"
    ports = {service: free_port() for service in ("prefill", "decode", "frontend", "prefill-metrics", "decode-metrics", "otel")}
    if len(set(ports.values())) != len(ports):
        raise RuntimeError("selected duplicate local ports")
    sidecar_binary = sidecar_binary or stage / "dynamo-trtllm-sidecar"
    sidecar_digest = None
    if sidecar_binary.is_file():
        with sidecar_binary.open("rb") as binary:
            sidecar_digest = file_digest(binary, "sha256").hexdigest()
    else:
        sidecar_binary = None
    frontend = [sys.executable, "-B", "-m", "dynamo.frontend", "--discovery-backend", "file", "--request-plane", "tcp",
                "--http-host", "127.0.0.1", "--http-port", str(ports["frontend"]), "--enforce-disagg"]
    observations = {}
    with ExitStack() as stack:
        trace_env = start_collector(stack, stage, output, env, ports["otel"]) if capture_traces else {}
        children = []
        for role, gpus in (("prefill", "0,1"), ("decode", "2,3")):
            engine, sidecar = launch_commands(stage, ports, role, sidecar_binary)
            role_env = {**engine_env, "CUDA_VISIBLE_DEVICES": gpus}
            if role == "decode" and handoff_phases:
                role_env["DYNO_LEAN_GLM_HANDOFF_PHASES"] = "1"
            if role == "decode" and early_receive_mode is not None:
                role_env["DYNO_LEAN_GLM_EARLY_RECEIVE_MODE"] = str(early_receive_mode)
                if receive_poll_brackets:
                    role_env["DYNO_LEAN_GLM_RECEIVE_POLL_BRACKETS"] = "1"
            if role == "decode" and padding_trace:
                role_env["DYNO_LEAN_GLM_PADDING_TRACE"] = "1"
                if padding_elision_mode is not None:
                    role_env["DYNO_LEAN_GLM_PADDING_ELISION_MODE"] = str(padding_elision_mode)
            if role == "decode" and idle_batch_mode is not None:
                role_env["DYNO_LEAN_GLM_IDLE_BATCH_MODE"] = str(idle_batch_mode)
            children.append(stack.enter_context(process(engine, role_env, output / f"{role}-engine.log")))
            children.append(stack.enter_context(process(sidecar, {**env, **trace_env, "CUDA_VISIBLE_DEVICES": "",
                                                                  "OTEL_SERVICE_NAME": f"dynamo-{role}"},
                                                        output / f"{role}-sidecar.log")))
        frontend_env = {**env, **trace_env, "CUDA_VISIBLE_DEVICES": "", "OTEL_SERVICE_NAME": "dynamo-frontend"}
        children.append(stack.enter_context(process(frontend, frontend_env, output / "frontend.log")))
        wait_tcp_ports((ports["prefill"], ports["decode"]), children, 420)
        wait_worker_registration(discovery, children)
        if wait_for_model(ports["frontend"], tuple(children), timeout=25) != MODEL_NAME:
            raise ValueError("the Dynamo frontend registered an unexpected model")
        if workload is None:
            for arm in ARMS:
                observations[arm] = capture(ports["frontend"], job, arm, output)
        else:
            observations = workload(ports["frontend"], job, output)
        if capture_traces:
            time.sleep(2)
    record = {"schemaVersion": 1, "kind": "glm-rubin-model-token-smoke", "slurmJobId": job, "arms": observations}
    if sidecar_digest is not None:
        record["sidecarBinarySha256"] = sidecar_digest
    if capture_traces:
        from .check_glm_prefill_trace import MARKER, read_events

        (output / TRACE_FILES[0]).touch(exist_ok=True)
        logs = [output / f"{role}-engine.log" for role in ("prefill", "decode")]
        with (output / TRACE_FILES[1]).open("w", encoding="utf-8") as journal:
            for event in read_events(logs):
                journal.write(MARKER + json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
        record["traceArtifacts"] = {name: sha256((output / name).read_bytes()).hexdigest() for name in TRACE_FILES}
    (output / "capture.json").write_bytes(json_bytes(record))


def run_pair(stage, output):
    identity = json.loads((stage / "sidecar-pair.json").read_bytes())
    digests = identity["binariesSha256"]
    if (not re.fullmatch(r"[0-9]+", identity["buildJobId"]) or set(digests) != set(SIDECAR_ARMS)
            or len(set(digests.values())) != len(SIDECAR_ARMS)):
        raise ValueError("the matched run requires two distinct sidecars from one verified build")
    for arm in SIDECAR_ARMS:
        binary = stage / "sidecars" / arm
        with binary.open("rb") as stream:
            if not os.access(binary, os.X_OK) or file_digest(stream, "sha256").hexdigest() != digests[arm]:
                raise ValueError(f"the staged {arm} sidecar differs from the verified build")
    for arm in SIDECAR_ARMS:
        directory = output / arm
        directory.mkdir(mode=0o700)
        run(stage, directory, capture_traces=True, sidecar_binary=stage / "sidecars" / arm)
    record = {"schemaVersion": 1, "kind": PAIR_KIND, "slurmJobId": os.environ["SLURM_JOB_ID"],
              "sidecarPair": identity, "order": list(SIDECAR_ARMS)}
    (output / "capture.json").write_bytes(json_bytes(record))


def native_provenance(directory, record, first_token):
    from .audit_glm_c640 import serving_spans, traces
    from .check_glm_first_token_tap import summarize
    from .check_glm_prefill_trace import read_events

    artifacts = record["traceArtifacts"]
    if set(artifacts) != set(TRACE_FILES) or any(
            sha256((directory / name).read_bytes()).hexdigest() != artifacts[name] for name in TRACE_FILES):
        raise ValueError("the independently collected trace artifacts changed")
    if first_token is None:
        return {"status": "inconclusive", "reason": "first_wire_token_unbound"}
    diagnostic = record["arms"]["diagnostic"]
    offer = f"glm-smoke-{record['slurmJobId']}-diagnostic"
    predicted_trace = sha256(offer.encode()).hexdigest()[:32]
    if diagnostic["requestId"] != offer or diagnostic["traceIdSent"] != predicted_trace:
        raise ValueError("diagnostic request identity differs from the submitted trace context")
    groups, counts = traces(directory / TRACE_FILES[0], {offer: {}})
    matched = [trace_id for trace_id, group in groups.items() if group.get("http")]
    if matched != [predicted_trace]:
        return {"status": "inconclusive", "reason": "missing_or_ambiguous_http_trace", "observedSpans": dict(counts)}
    spans, reason = serving_spans(groups[predicted_trace])
    if spans is None:
        return {"status": "inconclusive", "reason": reason, "observedSpans": dict(counts)}
    http, prefill, decode, _ = spans
    events = list(read_events((directory / TRACE_FILES[1],)))
    if not events:
        return {"status": "inconclusive", "reason": "missing_first_token_events", "observedSpans": dict(counts)}
    job = record["slurmJobId"]
    repaired = 0
    for event in events:
        suffix = f"/{job}/{event['hostname']}"
        # The original bootstrap appended the same job and host twice in a spawned process.
        if event["scope"] == "glm-c640" + suffix + suffix:
            event["scope"] = "glm-c640" + suffix
            repaired += 1
    attempts = {(predicted_trace, http.request): {"offerId": offer, "prefillSpanId": prefill.span_id,
                                                "decodeSpanId": decode.span_id}}
    result = summarize(events, job, attempts=attempts, bound_tokens={offer: first_token},
                       allow_rejected=True)
    verdict = result["chainLeanVerdict"]
    return {"status": verdict["status"], "reason": verdict["reason"], "observedSpans": dict(counts),
            "duplicatedLocalScopeSuffixes": repaired, "hostTrace": result}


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
    result = {**capture_record, "stockFramesRepeated": stable, "diagnosticProjectionMatched": projected_parity,
              "clientFirstContentTokenIds": first_ids, "firstWirePositionVerified": first_position,
              "status": "model_smoke_checked" if projected_parity and first_ids and first_position else "inconclusive",
              "measurementScope": "One Rubin node, native GLM-5.3, separate prefill/decode roles, and a bounded diagnostic request"}
    if "traceArtifacts" in capture_record:
        token = first_ids[0] if result["status"] == "model_smoke_checked" else None
        result["nativeFirstTokenProvenance"] = native_provenance(directory, capture_record, token)
    return result


def qualify_pair(directory, record):
    if record.get("schemaVersion") != 1 or record.get("order") != list(SIDECAR_ARMS):
        raise ValueError("invalid stock/candidate sidecar capture")
    outcomes = {arm: qualify_capture(directory / arm) for arm in SIDECAR_ARMS}
    if any(outcome["slurmJobId"] != record["slurmJobId"] or
           outcome.get("sidecarBinarySha256") != record["sidecarPair"]["binariesSha256"][arm]
           for arm, outcome in outcomes.items()):
        raise ValueError("a sidecar arm does not belong to the submitted pair")
    by_arm = {arm: {request: frames(inspect_stream((directory / arm / f"{request}.sse").read_bytes()))
                   for request in ARMS} for arm in SIDECAR_ARMS}
    parity = all(by_arm["stock"][request] == by_arm["candidate"][request] for request in ARMS)
    provenance = {arm: outcome.get("nativeFirstTokenProvenance", {}) for arm, outcome in outcomes.items()}
    if (parity and all(arm["status"] == "model_smoke_checked" for arm in outcomes.values())
            and provenance["stock"].get("reason") == "no_independently_joined_first_token_chain"
            and provenance["candidate"].get("status") == "accepted"):
        status = "sidecar_pair_checked"
    elif not parity or provenance["candidate"].get("status") == "rejected":
        status = "rejected"
    else:
        status = "inconclusive"
    return {**record, "status": status, "exactResponseAndTokenParity": parity, "armResults": outcomes,
            "measurementScope": "Matched stock and candidate sidecars in one Rubin allocation. Bounded token-identity diagnostic."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--stage", type=Path)
    modes.add_argument("--verify-capture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-traces", action="store_true", help="start the staged native OTLP collector")
    args = parser.parse_args()
    if args.verify_capture is not None:
        record = json.loads((args.verify_capture / "capture.json").read_bytes())
        verifier = qualify_pair(args.verify_capture, record) if record.get("kind") == PAIR_KIND else qualify_capture(args.verify_capture)
        args.output.write_bytes(json_bytes(verifier))
    elif (args.stage / "sidecar-pair.json").is_file():
        run_pair(args.stage, args.output)
    else:
        run(args.stage, args.output, capture_traces=args.capture_traces)


if __name__ == "__main__":
    main()
