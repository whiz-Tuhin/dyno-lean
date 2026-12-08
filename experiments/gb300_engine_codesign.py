"""Launch fresh Dynamo and engine processes for four settings inside one GPU allocation."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from decimal import Decimal
import errno
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
from types import SimpleNamespace

from dynosim.capture import json_bytes
from .gb300_handoff_metrics import checked_conditional_config, conditional_factors, registered_split_budgets, split_budget_factors
from .live_engine_codesign import (ARMS, DECODE_GRAPH_ENV, DECODE_RUNNER_SLOTS, FIRST_OUTPUT_ENV, LENGTH_BATCH_BOUND_ENV,
                                  LENGTH_BATCH_MODE_ENV, PROBE_ON_ARMS, capture, decode_admission_limit, graph_batch_policy,
                                  early_receive_enabled, early_receive_factors, load_plan, request_body, require_factors)
from .vllm_decode_graph import BOUND_ENV as DECODE_GRAPH_BOUND_ENV
from .live_http_ab import LOOPBACK, fetch, free_port, process, request, wait_for_model


PENDING = b"dynamo_frontend_router_queue_pending_requests{"
PREEMPTION = re.compile(rb"(vllm:num_preemptions_total(?:\{.*\})?)\s+([+0-9.eE-]+)(?:\s+\d+)?")
SGLANG_SCHEDULER = re.compile(r"\bchunked_prefill_size=(\d+), max_prefill_tokens=(\d+)\b")


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_imported_readiness_probe(plan: dict, env: dict) -> dict:
    receipt = Path(os.environ["DYNO_LEAN_GB300_PROBE_RECEIPT"])
    receipt_digest = file_sha256(receipt)
    if receipt_digest != plan["probeReceiptSha256"]:
        raise ValueError("the mounted readiness probe receipt differs from the sealed plan")
    code = """
import json
from vllm.v1.engine import async_llm
from vllm.v1.core.sched import scheduler
from experiments import vllm_kv_ready_probe
print(json.dumps({
    'async_llm.py': async_llm.__file__,
    'scheduler.py': scheduler.__file__,
    'probe': vllm_kv_ready_probe.__file__,
}))
"""
    paths = json.loads(subprocess.check_output(
        [sys.executable, "-B", "-c", code], env=env, text=True, timeout=90,
    ).splitlines()[-1])
    expected = json.loads(receipt.read_bytes())
    probe_digest = file_sha256(Path(paths.pop("probe")))
    module_digests = {name: file_sha256(Path(path)) for name, path in paths.items()}
    if module_digests != expected["instrumentedSha256"] or probe_digest != expected["probeSha256"]:
        raise RuntimeError("the imported vLLM probe files differ from the sealed overlay")
    return {"receiptSha256": receipt_digest, "moduleSha256": module_digests, "probeSha256": probe_digest}


def check_imported_nixl_probe(plan: dict, env: dict) -> dict:
    receipt = Path(os.environ["DYNO_LEAN_GB300_NIXL_PROBE_RECEIPT"])
    digest = file_sha256(receipt)
    if digest != plan["nixlReceiveProbeSha256"]:
        raise ValueError("the mounted NIXL probe receipt differs from the sealed plan")
    code = """
import json, sys
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker
from experiments import vllm_nixl_receive_probe
paths = [base_worker.__file__, vllm_nixl_receive_probe.__file__]
if sys.argv[1] == '1':
    from vllm.v1.engine import core
    paths.append(core.__file__)
print(json.dumps(paths))
"""
    core_receive = plan.get("nixlCoreReceive", False)
    paths = json.loads(subprocess.check_output(
        [sys.executable, "-B", "-c", code, "1" if core_receive else "0"], env=env, text=True, timeout=90,
    ).splitlines()[-1])
    module, recorder, *core = (file_sha256(Path(path)) for path in paths)
    expected = json.loads(receipt.read_bytes())
    if (expected.get("kind") != "vllm-nixl-receive-probe-source"
            or expected.get("queuePhases", False) is not plan.get("nixlQueuePhases", False)
            or module != expected["instrumentedSha256"] or recorder != expected["probeSha256"]
            or core_receive and core != [expected["instrumentedCoreSha256"]]):
        raise RuntimeError("the imported NIXL probe files differ from the sealed overlay")
    imported = {"receiptSha256": digest, "moduleSha256": module, "probeSha256": recorder}
    if core_receive:
        imported["coreModuleSha256"] = core[0]
    return imported


def flush_readiness(fifo: Path, trace: Path, workers: tuple, *, receipt: Path | None = None, signal: bytes = b"F") -> None:
    from .vllm_kv_ready_probe import readiness_receipt

    stop = time.monotonic() + 10
    while True:
        try:
            descriptor = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            break
        except OSError as error:
            if error.errno != errno.ENXIO or time.monotonic() >= stop:
                raise
            if any(worker.poll() is not None for worker in workers):
                raise RuntimeError("worker stopped before receiving the readiness flush command") from error
            time.sleep(0.02)
    with os.fdopen(descriptor, "wb", buffering=0) as command:
        command.write(signal)
    receipt = receipt if receipt is not None else readiness_receipt(trace)
    while not receipt.is_file():
        if time.monotonic() >= stop or any(worker.poll() is not None for worker in workers):
            raise RuntimeError("the decode worker did not acknowledge the readiness drain")
        time.sleep(0.02)


def router_factor(threshold: float | None, token_limit: int | None = None) -> str:
    if token_limit is not None:
        return f"prefill-queue-tokens:{token_limit}"
    return "prefill-queue:off" if threshold is None else f"prefill-queue:{threshold:g}"


def engine_factor(budget: int, kv_blocks: int | None = None, sglang_prefill_tokens: int | None = None) -> str:
    if sglang_prefill_tokens is not None:
        return f"sglang-prefill-chunk:{budget}/max-prefill-tokens:{sglang_prefill_tokens}"
    label = f"vllm-token-budget:{budget}"
    return label if kv_blocks is None else f"{label}/kv-blocks-per-rank:{kv_blocks}"


def model_cards(discovery: Path, model: str) -> list[dict]:
    entries = []
    for path in sorted((discovery / "v1" / "mdc").glob("*")):
        if path.is_file() and not path.name.startswith("."):
            record = json.loads(path.read_bytes())
            if record["type"] == "Model" and record["card_json"]["display_name"] == model:
                entries.append(record)
    return entries


def read_runtime(dump: Path, discovery: Path, plan: dict, threshold: float | None, budget: int,
                 token_limit: int | None = None, kv_blocks: int | None = None, *,
                 sglang_prefill_tokens: int | None = None, topology: str | None = None,
                 role_budgets: dict | None = None) -> dict:
    actual_threshold = json.loads(dump.read_bytes())["config"]["router_queue_threshold"]
    cards = model_cards(discovery, plan["model"])
    configs = [card["card_json"]["runtime_config"] for card in cards]
    advertised_budget = budget if sglang_prefill_tokens is None else sglang_prefill_tokens
    per_gpu = kv_blocks is not None or sglang_prefill_tokens is not None or topology is not None
    expected_ranks = 1 if per_gpu else plan["gpuCount"]
    expected_cards = plan["gpuCount"] if per_gpu else 1
    observed = {(cfg["max_num_batched_tokens"], cfg["data_parallel_size"]) for cfg in configs}
    matches = (observed == {(advertised_budget, expected_ranks)} if role_budgets is None
               else registered_split_budgets(cards) == role_budgets)
    if actual_threshold != threshold or not matches or len(configs) != expected_cards:
        raise RuntimeError(f"configuration readback differed: threshold={actual_threshold}, workers={observed}")
    capacities = [cfg.get("total_kv_blocks") for cfg in configs]
    if kv_blocks is not None and any(count != kv_blocks for count in capacities):
        raise RuntimeError(f"KV cache blocks per rank differed: expected {kv_blocks}, registered {capacities}")
    if token_limit is not None and (actual_threshold is None or actual_threshold * advertised_budget != token_limit):
        raise RuntimeError("the loaded fractional threshold does not realize the sealed token limit")
    if topology is not None:
        expected_roles = ["decode", "prefill"] if topology == "disaggregated" else ["aggregated"] * 2
        if sorted(card["card_json"]["worker_type"] for card in cards) != expected_roles:
            raise RuntimeError(f"worker registrations do not realize {topology}")
    router = f"topology:{topology}" if topology else router_factor(actual_threshold, token_limit)
    engine = engine_factor(budget, kv_blocks, sglang_prefill_tokens)
    if role_budgets is not None:
        router, engine = split_budget_factors(role_budgets)
    return {"router": router, "engine": engine,
            **({"topology": f"topology:{topology}", "roleBudgets": role_budgets} if role_budgets is not None else {}),
            "prefillQueueFraction": actual_threshold, "advertisedBatchTokens": advertised_budget,
            "busyAboveTokens": token_limit if token_limit is not None else (
                None if threshold is None else float(Decimal(str(threshold)) * advertised_budget)),
            "reportedKvBlocks": capacities, "ranksPerWorker": expected_ranks, "modelDeploymentCards": cards}


def queue_settings(args, arm: str, advertised_budget: int) -> tuple[float | None, int | None]:
    if args.disaggregation or arm not in ("routerOnly", "joint"):
        return None, None
    if args.queue_threshold_tokens is not None:
        return args.queue_threshold_tokens / advertised_budget, args.queue_threshold_tokens
    return args.queue_threshold, None


def arm_topology(args, arm: str) -> str | None:
    if args.split_role_budgets:
        return "disaggregated"
    if args.disaggregation:
        return "disaggregated" if arm in ("routerOnly", "joint") else "aggregated"
    return None


def check_handoff_route(port: int, plan: dict, runtime: dict) -> dict:
    # Both comparator arms use the same untimed remote canary, independently of the shuffled first length.
    canary = (next(row for row in plan["requests"] if len(row["prompt"]) >= 128)
              if "conditionalControlPolicy" in plan else plan["requests"][0])
    payload = json.loads(request_body(plan["model"], canary))
    payload.pop("stream_options")
    payload.update(stream=False, nvext={"extra_fields": ["worker_id"]})
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=60)
    try:
        connection.request("POST", "/v1/completions", json_bytes(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"handoff sentinel returned HTTP {response.status}: {response.read(240)!r}")
        reply = json.load(response)
    finally:
        connection.close()
    route = reply["nvext"]["worker_id"]
    workers = {card["card_json"]["worker_type"]: card["instance_id"] for card in runtime["modelDeploymentCards"]}
    if (route.get("prefill_worker_id") != workers["prefill"] or route.get("decode_worker_id") != workers["decode"]
            or workers["prefill"] == workers["decode"] or reply["usage"]["completion_tokens"] != payload["max_tokens"]):
        raise RuntimeError("the sentinel did not use the registered prefill and decode workers")
    return route


def engine_settings(args, arm: str) -> tuple[int, int | None]:
    if arm in ("engineOnly", "joint"):
        return args.engine_budget, args.engine_kv_blocks
    return args.base_budget, args.base_kv_blocks


def arm_role_budgets(args, arm: str) -> dict | None:
    if not args.split_role_budgets:
        return None
    prefill = args.engine_budget if arm in ("routerOnly", "joint") else args.base_budget
    decode = (args.engine_budget if arm in ("engineOnly", "joint")
              and not getattr(args, "prefill_readiness_crossover", False) else args.base_budget)
    return {"prefill": prefill, "decode": decode}


def free_system_port(excluded: set[int]) -> int:
    # DYN_SYSTEM_PORT uses a signed 16-bit value. The OS ephemeral range can exceed it.
    for port in range(19000, 19100):
        if port in excluded:
            continue
        with socket.socket() as probe:
            try:
                probe.bind((LOOPBACK, port))
                return port
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
    raise RuntimeError("no free Dynamo system port in 19000–19099")


def preemption_counters(metrics: bytes) -> dict[str, int]:
    counters = {}
    for line in metrics.splitlines():
        match = PREEMPTION.fullmatch(line)
        if match:
            series = match[1].decode()
            count = Decimal(match[2].decode())
            if count < 0 or count != count.to_integral_value() or series in counters:
                raise ValueError("invalid or duplicate vLLM preemption counter")
            counters[series] = int(count)
    return counters


def observe_preemptions(port: int) -> dict[str, int]:
    try:
        return preemption_counters(fetch(port, "/metrics", timeout=1))
    except (OSError, http.client.HTTPException, RuntimeError, ValueError, ArithmeticError):
        return {}


def preemption_delta(before: dict, after: dict) -> int | None:
    if before and before.keys() == after.keys() and all(after[key] >= before[key] for key in before):
        return sum(after[key] - before[key] for key in before)
    return None


def sample_queue(port: int, stop: Event, samples: list[dict]) -> None:
    origin = time.perf_counter_ns()
    while not stop.is_set():
        try:
            values = [int(line.rsplit(maxsplit=1)[1]) for line in fetch(port, "/metrics", timeout=0.3).splitlines()
                      if line.startswith(PENDING)]
            pending = sum(values) if values else None
        except (OSError, http.client.HTTPException, RuntimeError, ValueError):
            pending = None
        samples.append({"sinceSamplerStartUs": (time.perf_counter_ns() - origin) // 1000, "pending": pending})
        stop.wait(0.05)


def sglang_scheduler_settings(path: Path, chunk: int, capacity: int) -> dict:
    observed = {tuple(map(int, match.groups())) for line in path.read_text(errors="replace").splitlines()
                if "scheduler.init_model_worker" in line and (match := SGLANG_SCHEDULER.search(line))}
    if observed != {(chunk, capacity)}:
        raise RuntimeError(f"SGLang scheduler did not report chunk {chunk} and prefill capacity {capacity}: {observed}")
    return {"chunkedPrefillTokens": chunk, "maxPrefillTokens": capacity}


def launch_arm(args, common: dict, plan: dict, digest: str, arm: str) -> dict:
    budget, kv_blocks = engine_settings(args, arm)
    role_budgets = arm_role_budgets(args, arm)
    if role_budgets is not None:
        budget = role_budgets["prefill"]
    topology = arm_topology(args, arm)
    crossover = plan.get("prefillReadinessCrossover", False)
    handoff_readiness = crossover and arm in PROBE_ON_ARMS
    capture_readiness = handoff_readiness or plan.get("captureDecodeReadiness", False) and topology == "disaggregated"
    buffered_readiness = handoff_readiness or capture_readiness and plan.get("bufferDecodeReadiness", False)
    capture_nixl = "nixlReceiveProbeSha256" in plan
    early_receive = "earlyReceiveCoreSha256" in plan
    capacity_trial = plan.get("earlyReceiveDecodeCapacity", False)
    fixed_decode_limit = plan.get("earlyReceiveFixedDecodeLimit")
    priority_trial = plan.get("earlyReceivePriorityTrial", False)
    graph_trial = "earlyReceiveGraphRunnerSha256" in plan
    native_graph_attention = plan.get("earlyReceiveGraphNativeAttention", False)
    graph_context_cap = plan.get("earlyReceiveGraphContextCap")
    graph_without_early_receive = plan.get("decodeGraphWithoutEarlyReceive", False)
    graph_capture_bound = plan.get("decodeGraphCaptureBound")
    graph_length_batches = "decodeGraphCohortSchedulerSha256" in plan
    graph_ready_batches = plan.get("decodeGraphReadyLengthBatches", False)
    batch_policy = graph_batch_policy(arm, graph_ready_batches) if graph_length_batches else None
    passive_handoff = plan.get("earlyReceiveHandoffWorkerSha256")
    forward_events = plan.get("earlyReceiveForwardRunnerSha256")
    output_events = plan.get("earlyReceiveFirstOutputSha256")
    graph_attribution = "decodeGraphAttribution" in plan
    native_checkpoints = plan.get("decodeGraphNativeCheckpoints", False)
    profile_decode = ((plan.get("earlyReceiveDeviceTrace") or graph_attribution) and args.output.name != "calibration"
                      and arm in ("baseline", "engineOnly"))
    sglang_capacity = args.sglang_prefill_tokens
    advertised_budget = budget if sglang_capacity is None else sglang_capacity
    threshold, token_limit = queue_settings(args, arm, advertised_budget)
    output = args.output / arm
    output.mkdir()
    if profile_decode:
        from .vllm_decode_gpu_trace import MODEL_FORWARD_ENV, PROFILE_ITERATIONS, RECEIPT, export_trace, profile_control
    if graph_attribution:
        from .vllm_token_production import ENV as TOKEN_PRODUCTION_ENV, FILE as TOKEN_PRODUCTION_FILE
    if native_checkpoints:
        from .vllm_native_token_timeline import ENV as TIMELINE_ENV, FILE as TIMELINE_FILE
    if profile_decode and not native_checkpoints:
        profile_dir = args.output.parent / "device-profiles" / arm
        profile_dir.mkdir(parents=True)
    port = free_port()
    dump = output / "frontend-config.json"
    frontend = [
        sys.executable, "-m", "dynamo.frontend", "--router-mode", "kv", "--http-host", LOOPBACK,
        "--http-port", str(port), "--kv-cache-block-size", str(args.block_size), "--dump-config-to", str(dump),
    ]
    conditional = "conditionalRouteTrial" in plan
    bypass_enabled = conditional and arm in ("routerOnly", "joint")
    policy = plan["conditionalRouteTrial"] if bypass_enabled else plan.get("conditionalControlPolicy")
    if policy is not None:
        frontend.extend(["--router-conditional-disagg", "--router-conditional-disagg-config", json.dumps(policy)])
    if threshold is not None:
        frontend.extend(["--router-queue-threshold", str(threshold)])
    if sglang_capacity is None:
        dp_size = plan["gpuCount"] if kv_blocks is None and topology is None else 1
        worker = [
            sys.executable, "-m", "dynamo.vllm", "--model", str(args.model_dir), "--served-model-name", plan["model"],
            "--tensor-parallel-size", "1", "--data-parallel-size", str(dp_size), "--enable-chunked-prefill",
            "--max-num-batched-tokens", str(budget), "--max-num-seqs", str(args.max_seqs),
            "--max-model-len", str(args.max_model_len), "--block-size", str(args.block_size),
            "--gpu-memory-utilization", str(args.gpu_memory_utilization), "--no-enable-prefix-caching", "--enforce-eager",
        ]
        if kv_blocks is not None:
            worker.extend(["--num-gpu-blocks-override", str(kv_blocks)])
    else:
        worker = [
            sys.executable, "-m", "dynamo.sglang", "--model-path", str(args.model_dir),
            "--served-model-name", plan["model"], "--tp", "1", "--disable-radix-cache", "--disable-cuda-graph",
            "--chunked-prefill-size", str(budget), "--max-prefill-tokens", str(sglang_capacity),
            "--max-running-requests", str(args.max_seqs), "--context-length", str(args.max_model_len),
            "--page-size", str(args.block_size), "--mem-fraction-static", str(args.gpu_memory_utilization),
        ]
    per_gpu = kv_blocks is not None or sglang_capacity is not None or topology is not None
    devices = common["CUDA_VISIBLE_DEVICES"].split(",") if per_gpu else [None]
    telemetry = []
    with TemporaryDirectory(prefix="dyno-lean-gb300-") as temp:
        discovery = Path(temp) / "discovery"
        readiness = Path(temp) / "decode-kv-ready.jsonl"
        readiness_fifo = Path(temp) / "decode-kv-ready.fifo"
        receive = Path(temp) / "nixl-receive.jsonl"
        receive_fifo = Path(temp) / "nixl-receive.fifo"
        receive_receipt = receive.with_suffix(".receipt.json")
        if early_receive:
            from .vllm_early_receive import AFTER, BEFORE

            early_fifo = Path(temp) / "early-receive.fifo"
            os.mkfifo(early_fifo, 0o600)
        if buffered_readiness:
            os.mkfifo(readiness_fifo, 0o600)
        if capture_nixl:
            os.mkfifo(receive_fifo, 0o600)
        if passive_handoff:
            from .vllm_passive_handoff import FILE as PASSIVE_FILE, FORWARD_ENV
            from .vllm_first_output import ENV as OUTPUT_ENV

            passive_trace = Path(temp) / PASSIVE_FILE
            passive_fifo = Path(temp) / "handoff.fifo"
            os.mkfifo(passive_fifo, 0o600)
        discovery.mkdir()
        env = {**common, "DYN_FILE_KV": str(discovery), "DYN_SYSTEM_HOST": LOOPBACK, "DYN_SYSTEM_PORT": "0"}
        frontend_env = env
        if plan.get("captureTokenIds", False):
            frontend_env = {**env, "DYN_REQUEST_TRACE_RECORDS": "request_end", "DYN_REQUEST_TRACE_SINKS": "file",
                            "DYN_REQUEST_TRACE_FILE_FORMAT": "jsonl", "DYN_REQUEST_TRACE_FILE_FLUSH_INTERVAL_MS": "150",
                            "DYN_REQUEST_TRACE_FILE_PATH": str(output / "frontend-request")}
        decision_log = plan.get("conditionalDecisionLog")
        if decision_log:
            frontend_env = {**frontend_env, "DYN_LOG": decision_log}
        with ExitStack() as stack:
            server = stack.enter_context(process(frontend, frontend_env, output / "frontend.log"))
            ports = []
            workers = []
            role_commands = {}
            for rank, device in enumerate(devices):
                metrics_port = free_system_port({port, *ports})
                ports.append(metrics_port)
                prometheus = Path(temp) / f"prometheus-{rank}"
                prometheus.mkdir()
                engine_env = {**env, "DYN_SYSTEM_PORT": str(metrics_port),
                              "PROMETHEUS_MULTIPROC_DIR": str(prometheus)}
                engine_env.pop("DYNO_LEAN_DECODE_DEVICE_TRACE", None)
                engine_env.pop("DYNO_LEAN_PASSIVE_HANDOFF", None)
                engine_env.pop("DYNO_LEAN_GPU_FORWARD_EVENTS", None)
                engine_env.pop("DYNO_LEAN_FIRST_OUTPUT", None)
                engine_env.pop("DYNO_LEAN_TRACE_MODEL_FORWARD", None)
                engine_env.pop("DYNO_LEAN_TOKEN_PRODUCTION_FILE", None)
                engine_env.pop("DYNO_LEAN_NATIVE_TOKEN_TIMELINE_FILE", None)
                if device is not None:
                    engine_env["CUDA_VISIBLE_DEVICES"] = device
                worker_args = worker
                if topology is not None:
                    role = ("prefill", "decode")[rank] if topology == "disaggregated" else "agg"
                    worker_args = [*worker, "--disaggregation-mode", role]
                    if capture_readiness and role == "decode":
                        engine_env["DYNO_LEAN_KV_READY_FILE"] = str(readiness)
                        if buffered_readiness:
                            engine_env["DYNO_LEAN_KV_READY_FLUSH_FIFO"] = str(readiness_fifo)
                        if handoff_readiness:
                            engine_env["DYNO_LEAN_KV_READY_HANDOFF"] = "1"
                    if capture_nixl and role == "decode":
                        engine_env["DYNO_LEAN_NIXL_RECEIVE_FILE"] = str(receive)
                        engine_env["DYNO_LEAN_NIXL_RECEIVE_FLUSH_FIFO"] = str(receive_fifo)
                        if plan.get("nixlCoreReceive", False):
                            engine_env["DYNO_LEAN_NIXL_CORE_TIMING"] = "1"
                    if early_receive and role == "decode":
                        enabled = early_receive_enabled(arm, capacity_trial, priority_trial=priority_trial, graph_trial=graph_trial,
                                                        graph_without_early_receive=graph_without_early_receive)
                        engine_env.update(DYNO_LEAN_EARLY_RECEIVE="1" if enabled else "0",
                                          DYNO_LEAN_EARLY_RECEIVE_FIFO=str(early_fifo),
                                          DYNO_LEAN_EARLY_RECEIVE_OUTPUT=str(output))
                        if priority_trial:
                            engine_env[FIRST_OUTPUT_ENV] = "1" if arm in PROBE_ON_ARMS else "0"
                        if graph_trial:
                            from .vllm_decode_graph import decode_arguments

                            graph_enabled = graph_length_batches or arm in PROBE_ON_ARMS
                            engine_env[DECODE_GRAPH_ENV] = "1" if graph_enabled else "0"
                            if graph_capture_bound is not None:
                                engine_env[DECODE_GRAPH_BOUND_ENV] = str(graph_capture_bound)
                            if graph_length_batches:
                                mode = "1" if batch_policy == "strict" else "0"
                                engine_env[LENGTH_BATCH_MODE_ENV] = batch_policy if graph_ready_batches else mode
                                engine_env[LENGTH_BATCH_BOUND_ENV] = str(graph_capture_bound)
                            worker_args = decode_arguments(worker_args, graph_enabled,
                                                           native_attention=native_graph_attention, context_cap=graph_context_cap)
                        if (limit := decode_admission_limit(arm, capacity_trial, fixed_decode_limit)) is not None:
                            worker_args[worker_args.index("--max-num-seqs") + 1] = str(DECODE_RUNNER_SLOTS)
                            worker_args.extend(["--max-num-active-seqs", str(limit)])
                        if passive_handoff:
                            engine_env["DYNO_LEAN_PASSIVE_HANDOFF"] = temp
                        if forward_events:
                            engine_env[FORWARD_ENV] = "1"
                        if output_events:
                            engine_env[OUTPUT_ENV] = "1"
                        if profile_decode:
                            if graph_attribution:
                                engine_env[TOKEN_PRODUCTION_ENV] = str(output / TOKEN_PRODUCTION_FILE)
                            if native_checkpoints:
                                engine_env[TIMELINE_ENV] = str(output / TIMELINE_FILE)
                            else:
                                engine_env["DYNO_LEAN_DECODE_DEVICE_TRACE"] = "1"
                                if graph_attribution:
                                    engine_env[MODEL_FORWARD_ENV] = "1"
                                worker_args.extend(["--profiler-config", json.dumps({
                                    "profiler": "torch", "torch_profiler_dir": str(profile_dir),
                                    "torch_profiler_with_stack": False, "torch_profiler_dump_cuda_time_total": False,
                                    **({} if graph_attribution else {"max_iterations": PROFILE_ITERATIONS}),
                                })])
                    if role_budgets is not None:
                        worker_args[worker_args.index("--max-num-batched-tokens") + 1] = str(role_budgets[role])
                        role_commands[role] = worker_args
                    if role != "agg":
                        transfer = {"kv_connector": "NixlConnector", "kv_role": ("kv_producer", "kv_consumer")[rank]}
                        worker_args.extend(["--kv-transfer-config", json.dumps(transfer)])
                        engine_env.update(VLLM_NIXL_SIDE_CHANNEL_HOST=LOOPBACK,
                                          VLLM_NIXL_SIDE_CHANNEL_PORT=str(20097 + rank))
                workers.append(stack.enter_context(process(worker_args, engine_env, output / f"worker-{rank}.log")))
            children = (server, *workers)
            if wait_for_model(port, children, timeout=240) != plan["model"]:
                raise RuntimeError("registered HTTP model differs from the plan")
            end = time.monotonic() + 240
            while len(model_cards(discovery, plan["model"])) < len(workers):
                if time.monotonic() >= end or any(child.poll() is not None for child in children):
                    raise RuntimeError("the expected worker cards did not reach discovery")
                time.sleep(0.1)
            runtime = read_runtime(dump, discovery, plan, threshold, budget, token_limit, kv_blocks,
                                   sglang_prefill_tokens=sglang_capacity, topology=topology, role_budgets=role_budgets)
            if conditional:
                checked_conditional_config(json.loads(dump.read_bytes())["config"], policy is not None, policy)
                runtime["readinessProbeEnabled"] = False
                runtime["router"], runtime["engine"] = conditional_factors(bypass_enabled, "conditionalControlPolicy" in plan, plan["conditionalRouteTrial"])
            if crossover:
                runtime["readinessProbeEnabled"] = handoff_readiness
                runtime["router"], runtime["engine"] = split_budget_factors(role_budgets, handoff_readiness)
            if early_receive:
                runtime["earlyReceiveEnabled"] = early_receive_enabled(arm, capacity_trial, priority_trial=priority_trial,
                    graph_trial=graph_trial, graph_without_early_receive=graph_without_early_receive)
                runtime["router"], runtime["engine"] = early_receive_factors(arm, capacity_trial, fixed_decode_limit,
                    priority_trial=priority_trial, graph_trial=graph_trial, native_graph_attention=native_graph_attention,
                    graph_context_cap=graph_context_cap, graph_without_early_receive=graph_without_early_receive,
                    graph_capture_bound=graph_capture_bound, graph_length_batches=graph_length_batches,
                    graph_ready_batches=graph_ready_batches)
                if graph_capture_bound is not None:
                    runtime["decodeGraphCaptureBound"] = graph_capture_bound
                if graph_length_batches:
                    runtime["decodeGraphLengthBatching"] = batch_policy != "stock"
                if graph_ready_batches:
                    runtime["decodeGraphBatchPolicy"] = batch_policy
                if priority_trial:
                    runtime["priorityFirstTokenEnabled"] = arm in PROBE_ON_ARMS
            if topology == "disaggregated":
                runtime["verifiedHandoffRoute"] = check_handoff_route(port, plan, runtime)
            if sglang_capacity is not None:
                runtime["schedulerSettings"] = [sglang_scheduler_settings(
                    output / f"worker-{rank}.log", budget, sglang_capacity,
                ) for rank in range(len(workers))]
            require_factors(plan, arm, runtime["router"], runtime["engine"])
            runtime.update(frontendArgv=frontend, workerArgv=worker, warmupRequests=args.warmup)
            if decision_log:
                runtime["conditionalDecisionLog"] = frontend_env["DYN_LOG"]
            if role_budgets is not None:
                runtime["workerArgvByRole"] = role_commands
            (output / "runtime.json").write_bytes(json_bytes(runtime))
            for row in plan["requests"][:args.warmup]:
                connection = http.client.HTTPConnection(LOOPBACK, port, timeout=60)
                try:
                    reply = request(connection, request_body(plan["model"], row))
                    if reply["completionTokens"] != row["outputTokens"]:
                        raise RuntimeError("warmup produced a different output length")
                finally:
                    connection.close()
            metric_names = []
            if topology is not None:
                # Let completed warmup observations reach the vLLM exporters before taking the baseline.
                time.sleep(1)
                for rank, worker_port in enumerate(ports):
                    name = f"worker-{rank}-before.prom"
                    (output / name).write_bytes(fetch(worker_port, "/metrics", timeout=5))
                    metric_names.append(name)
            if buffered_readiness and not readiness_fifo.with_suffix(".armed").is_file():
                raise RuntimeError("the decode readiness buffer never armed during setup")
            if capture_nixl and not receive_fifo.with_suffix(".armed").is_file():
                raise RuntimeError("the decode NIXL receiver never armed during setup")
            before = [observe_preemptions(worker_port) if sglang_capacity is None else {} for worker_port in ports]
            if early_receive:
                flush_readiness(early_fifo, output / BEFORE, children, receipt=output / BEFORE)
            if forward_events:
                forward_ready = passive_fifo.with_suffix(".gpu-ready")
                flush_readiness(passive_fifo, forward_ready, children, receipt=forward_ready, signal=b"A")
            stop = Event()
            samples = []
            monitor = Thread(target=sample_queue, args=(port, stop, samples))
            if profile_decode:
                profile_control(ports[1], start=True)
            monitor.start()
            try:
                captured = capture(SimpleNamespace(arm=arm, port=port, router=runtime["router"],
                                                   engine=runtime["engine"]), plan, digest)
            finally:
                stop.set()
                monitor.join()
                (output / "queue-samples.json").write_bytes(json_bytes(samples))
                if profile_decode:
                    profile_control(ports[1], start=False)
            if any(child.poll() is not None for child in children):
                raise RuntimeError("a serving process exited before the fixed observation window ended")
            if early_receive:
                flush_readiness(early_fifo, output / AFTER, children, receipt=output / AFTER)
                metric_names.extend((BEFORE, AFTER))
            if passive_handoff:
                flush_readiness(passive_fifo, passive_trace, children, receipt=passive_trace)
                (output / PASSIVE_FILE).write_bytes(passive_trace.read_bytes())
                metric_names.append(PASSIVE_FILE)
            if topology is not None:
                # The capture window stays fixed. This barrier only allows metric export to catch up.
                time.sleep(1)
                for rank, worker_port in enumerate(ports):
                    name = f"worker-{rank}-after.prom"
                    (output / name).write_bytes(fetch(worker_port, "/metrics", timeout=5))
                    metric_names.append(name)
            if buffered_readiness:
                flush_readiness(readiness_fifo, readiness, children)
            if capture_nixl:
                flush_readiness(receive_fifo, receive, children, receipt=receive_receipt)
            for rank, (worker_port, initial) in enumerate(zip(ports, before, strict=True)):
                after = observe_preemptions(worker_port) if sglang_capacity is None else {}
                telemetry.append({"worker": rank, "before": initial, "after": after,
                                  "preemptionDelta": preemption_delta(initial, after)})
            (output / "engine-telemetry.json").write_bytes(json_bytes(telemetry))
            (output / "capture.json").write_bytes(json_bytes(captured))
        if profile_decode and not native_checkpoints:
            try:
                export_trace(profile_dir, output / RECEIPT, require_model_marker=graph_attribution)
            except (OSError, ValueError, KeyError) as error:
                if not graph_attribution:
                    raise
                (output / RECEIPT).write_bytes(json_bytes({"kind": "incomplete-short-graph-trace", "error": str(error)}))
            metric_names.append(RECEIPT)
        if profile_decode and graph_attribution and (output / TOKEN_PRODUCTION_FILE).is_file():
            metric_names.append(TOKEN_PRODUCTION_FILE)
        if profile_decode and native_checkpoints and (output / TIMELINE_FILE).is_file():
            metric_names.append(TIMELINE_FILE)
        if capture_readiness:
            (output / readiness.name).write_bytes(readiness.read_bytes())
            metric_names.append(readiness.name)
        if buffered_readiness:
            from .vllm_kv_ready_probe import readiness_receipt

            receipt = readiness_receipt(readiness)
            (output / receipt.name).write_bytes(receipt.read_bytes())
            metric_names.append(receipt.name)
        if capture_nixl:
            for source in (receive, receive_receipt):
                (output / source.name).write_bytes(source.read_bytes())
                metric_names.append(source.name)
    if conditional:
        metric_names.extend(["frontend.log", "frontend-config.json"])
    if native_graph_attention or graph_context_cap is not None or graph_capture_bound is not None:
        metric_names.append("worker-1.log")
    observed = [sample["pending"] for sample in samples if sample["pending"] is not None]
    preemptions = [row["preemptionDelta"] for row in telemetry]
    trace = output / "frontend-request"
    frontend_traces = (trace.name,) if trace.is_file() else ()
    return {
        "files": {name: file_sha256(output / name) for name in (
            "capture.json", "runtime.json", "queue-samples.json", "engine-telemetry.json", *metric_names, *frontend_traces,
        )},
        "advertisedBatchTokens": runtime["advertisedBatchTokens"], "busyAboveTokens": runtime["busyAboveTokens"],
        "reportedKvBlocks": runtime["reportedKvBlocks"], "ranksPerWorker": runtime["ranksPerWorker"],
        "preemptions": sum(preemptions) if all(count is not None for count in preemptions) else None,
        "queueSamples": len(observed), "queueSamplesMissing": len(samples) - len(observed),
        "peakSampledPending": max(observed, default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True, help="unpacked matched ARM64 Dynamo wheels")
    parser.add_argument("--base-budget", type=int, required=True)
    parser.add_argument("--engine-budget", type=int, required=True)
    parser.add_argument("--sglang-prefill-tokens", type=int,
                        help="use SGLang at this fixed prefill capacity and vary the two chunk sizes")
    parser.add_argument("--disaggregation", action="store_true",
                        help="compare two aggregated workers against one NIXL prefill and one decode worker")
    parser.add_argument("--split-role-budgets", action="store_true",
                        help="use one NIXL prefill and one decode worker, varying each budget independently")
    parser.add_argument("--prefill-readiness-crossover", action="store_true",
                        help="hold decode fixed and run an on or off block of the sealed prefill crossover")
    parser.add_argument("--base-kv-blocks", type=int, help="override KV blocks per single-GPU worker")
    parser.add_argument("--engine-kv-blocks", type=int, help="change KV blocks per worker in the engine factor")
    parser.add_argument("--gpu-devices", help="comma-separated CUDA device selection within a whole-node allocation")
    queue = parser.add_mutually_exclusive_group()
    queue.add_argument("--queue-threshold", type=float, default=0.35)
    queue.add_argument("--queue-threshold-tokens", type=int, help="hold the token cutoff fixed across both budgets")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-seqs", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    parser.add_argument("--order", nargs=4, choices=ARMS, default=list(ARMS))
    parser.add_argument("--arm-subset", nargs=2, choices=ARMS, help="two settings in one sealed probe block")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.model_dir = args.model_dir.resolve(strict=True)
    overlay = args.overlay.resolve(strict=True)
    plan, digest = load_plan(args.plan)
    if args.split_role_budgets != plan.get("splitRoleBudgets", False):
        parser.error("split-role budget mode differs from the sealed plan")
    conditional = "conditionalRouteTrial" in plan
    early_receive = "earlyReceiveCoreSha256" in plan
    capacity_trial = plan.get("earlyReceiveDecodeCapacity", False)
    fixed_decode_limit = plan.get("earlyReceiveFixedDecodeLimit")
    priority_trial = plan.get("earlyReceivePriorityTrial", False)
    graph_runner = plan.get("earlyReceiveGraphRunnerSha256")
    native_graph_attention = plan.get("earlyReceiveGraphNativeAttention", False)
    graph_context_cap = plan.get("earlyReceiveGraphContextCap")
    graph_without_early_receive = plan.get("decodeGraphWithoutEarlyReceive", False)
    graph_capture_bound = plan.get("decodeGraphCaptureBound")
    graph_length_batches = "decodeGraphCohortSchedulerSha256" in plan
    graph_ready_batches = plan.get("decodeGraphReadyLengthBatches", False)
    if (conditional or early_receive) and (args.base_budget != 512 or args.engine_budget != 512 or args.gpu_devices != "0,1"
            or (args.block_size, args.max_seqs, args.max_model_len, args.gpu_memory_utilization, args.warmup)
            != (16, 16, 4096, 0.35, 8)):
        parser.error("this matched experiment requires stock P512/D512 on devices 0,1 and the sealed serving geometry")
    if args.prefill_readiness_crossover != plan.get("prefillReadinessCrossover", False):
        parser.error("prefill readiness crossover mode differs from the sealed plan")
    if args.prefill_readiness_crossover:
        blocks = ([arm for arm in args.order if arm in PROBE_ON_ARMS],
                  [arm for arm in args.order if arm not in PROBE_ON_ARMS])
        if args.arm_subset not in blocks:
            parser.error("the crossover arm subset must match one probe block in the sealed phase")
    elif args.arm_subset is not None:
        parser.error("only a sealed prefill readiness crossover can run a partial phase")
    receive_diagnostic = "nixlReceiveProbeSha256" in plan
    if receive_diagnostic and (args.base_budget != 512 or args.gpu_devices != "0,1"
            or (args.block_size, args.max_seqs, args.max_model_len, args.gpu_memory_utilization, args.warmup)
            != (16, 16, 4096, 0.35, 8)
            or not os.environ.get("DYNO_LEAN_GB300_NIXL_PROBE_RECEIPT")):
        parser.error("the receive diagnostic requires the sealed stock P512/D512 baseline and both mounted probes")
    reference_only = plan.get("earlyReceiveReference", False)
    launch_order = (plan["calibrationOrder"] if reference_only else
                    ["baseline"] if receive_diagnostic else args.arm_subset or args.order)
    block_probe_enabled = args.prefill_readiness_crossover and all(arm in PROBE_ON_ARMS for arm in launch_order)
    args.disaggregation |= args.split_role_budgets
    if plan.get("captureDecodeReadiness") or block_probe_enabled:
        from .vllm_kv_ready_probe import MAX_ATTEMPTS, MAX_BUFFERED_ATTEMPTS

        buffered_readiness = block_probe_enabled or plan.get("bufferDecodeReadiness", False)
        limit = MAX_BUFFERED_ATTEMPTS if buffered_readiness else MAX_ATTEMPTS
        if (not args.disaggregation or not plan.get("captureTokenIds")
                or len(plan["requests"]) + args.warmup + 1 > limit):
            parser.error("the readiness probe requires split vLLM, request traces and a bounded attempt cohort")
        if buffered_readiness and not os.environ.get("DYNO_LEAN_GB300_PROBE_RECEIPT"):
            parser.error("buffered readiness requires a mounted source receipt")
    if "armOrder" in plan and args.order != plan["armOrder"]:
        parser.error("the launch order differs from the sealed plan")
    kv_caps = (args.base_kv_blocks, args.engine_kv_blocks)
    sglang_capacity = args.sglang_prefill_tokens
    if args.disaggregation and (sglang_capacity is not None or any(cap is not None for cap in kv_caps)
                              or plan["gpuCount"] != 2 or args.queue_threshold_tokens is not None):
        parser.error("the topology experiment requires two vLLM GPUs, router queueing off and default KV capacity")
    if sglang_capacity is not None and (any(cap is not None for cap in kv_caps)
            or sglang_capacity < max(args.base_budget, args.engine_budget)):
        parser.error("SGLang requires a fixed prefill capacity covering both chunks and no vLLM KV override")
    if any(cap is not None for cap in kv_caps):
        if (any(cap is None or cap <= 0 for cap in kv_caps) or args.base_budget != args.engine_budget
                or args.base_kv_blocks == args.engine_kv_blocks):
            parser.error("a KV capacity experiment needs two distinct positive capacities and one fixed engine budget")
        if any(cap * args.block_size < args.max_model_len for cap in kv_caps):
            parser.error("each KV capacity must have room for the configured maximum context")
    if (set(args.order) != ARMS.keys() or not 0 <= args.warmup <= len(plan["requests"])
            or not math.isfinite(args.queue_threshold) or args.queue_threshold < 0
            or args.queue_threshold_tokens is not None and not 0 <= args.queue_threshold_tokens < 2**53
            or not 0 < args.gpu_memory_utilization < 1
            or min(args.block_size, args.max_model_len, args.max_seqs) <= 0
            or min(args.base_budget, args.engine_budget) < max(args.block_size, args.max_seqs)
            or any(len(row["prompt"]) + row["outputTokens"] > args.max_model_len for row in plan["requests"])):
        parser.error("invalid arm order, warmup, budget, context length, or GPU settings")
    for arm in args.order:
        budget, kv_blocks = engine_settings(args, arm)
        topology = arm_topology(args, arm)
        advertised_budget = budget if sglang_capacity is None else sglang_capacity
        threshold, token_limit = queue_settings(args, arm, advertised_budget)
        if token_limit is not None and threshold * advertised_budget != token_limit:
            parser.error(f"the ratio for budget {advertised_budget} does not realize the requested token cutoff exactly")
        role_budgets = arm_role_budgets(args, arm)
        if conditional:
            require_factors(plan, arm, *conditional_factors(arm in ("routerOnly", "joint"), "conditionalControlPolicy" in plan, plan["conditionalRouteTrial"]))
        elif early_receive:
            require_factors(plan, arm, *early_receive_factors(arm, capacity_trial, fixed_decode_limit,
                priority_trial=priority_trial, graph_trial=graph_runner is not None, native_graph_attention=native_graph_attention,
                graph_context_cap=graph_context_cap, graph_without_early_receive=graph_without_early_receive,
                graph_capture_bound=graph_capture_bound, graph_length_batches=graph_length_batches,
                graph_ready_batches=graph_ready_batches))
        elif role_budgets is not None:
            probe_enabled = arm in PROBE_ON_ARMS if args.prefill_readiness_crossover else None
            require_factors(plan, arm, *split_budget_factors(role_budgets, probe_enabled))
        else:
            require_factors(plan, arm, f"topology:{topology}" if topology else router_factor(threshold, token_limit),
                            engine_factor(budget, kv_blocks, sglang_capacity))
    common = {key: value for key, value in os.environ.items() if not key.startswith("DYN_")}
    for key in ("DYNO_LEAN_KV_READY_FILE", "DYNO_LEAN_KV_READY_FLUSH_FIFO", "DYNO_LEAN_KV_READY_HANDOFF",
                "DYNO_LEAN_GB300_PROBE_RECEIPT", "DYNO_LEAN_GB300_NIXL_PROBE_RECEIPT",
                "DYNO_LEAN_NIXL_RECEIVE_FILE", "DYNO_LEAN_NIXL_RECEIVE_FLUSH_FIFO", "DYNO_LEAN_NIXL_CORE_TIMING",
                "DYNO_LEAN_EARLY_RECEIVE", "DYNO_LEAN_EARLY_RECEIVE_FIFO", "DYNO_LEAN_EARLY_RECEIVE_OUTPUT",
                FIRST_OUTPUT_ENV, DECODE_GRAPH_ENV, DECODE_GRAPH_BOUND_ENV, LENGTH_BATCH_MODE_ENV, LENGTH_BATCH_BOUND_ENV):
        common.pop(key, None)
    common.update(PYTHONPATH=str(overlay), DYN_DISCOVERY_BACKEND="file", DYN_REQUEST_PLANE="tcp",
                  DYN_EVENT_PLANE="zmq", DYN_HOST_IP=LOOPBACK, DYN_EVENT_PLANE_HOST=LOOPBACK,
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.gpu_devices:
        common["CUDA_VISIBLE_DEVICES"] = args.gpu_devices
    backend = "vllm" if sglang_capacity is None else "sglang"
    code = (f"import json, torch, {backend}, dynamo._core as core;"
            "print(json.dumps({'core':core.__file__, 'gpuNames':[torch.cuda.get_device_name(i) "
            f"for i in range(torch.cuda.device_count())], 'engineVersion':{backend}.__version__" "}))")
    probe = json.loads(subprocess.check_output([sys.executable, "-c", code], env=common, text=True).splitlines()[-1])
    core = Path(probe["core"]).resolve()
    gpu_count = plan["gpuCount"]
    allocated = plan.get("allocatedGpuCount", gpu_count)
    reserved = os.getenv("SLURM_GPUS_ON_NODE")
    if reserved is None and args.gpu_devices:
        allocated_names = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True,
        ).splitlines()
        if len(allocated_names) != allocated or any("GB300" not in name for name in allocated_names):
            raise RuntimeError("the whole-node GPU inventory differs from the allocation in the sealed plan")
    if (not core.is_relative_to(overlay) or len(probe["gpuNames"]) != gpu_count
            or reserved is not None and reserved != str(allocated)
            or any("GB300" not in name for name in probe["gpuNames"])):
        raise RuntimeError("Dynamo overlay or visible and reserved GB300 GPU count differed from the plan")
    core_digest = file_sha256(core)
    if "nativeCoreSha256" in plan and core_digest != plan["nativeCoreSha256"]:
        raise RuntimeError("imported Dynamo core differs from the build sealed in the plan")
    if args.base_kv_blocks is not None or sglang_capacity is not None or args.disaggregation:
        devices = common.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(gpu_count)))).split(",")
        if len(devices) != gpu_count or len(set(devices)) != gpu_count or not all(devices):
            raise RuntimeError("the experiment needs one visible device per worker")
        common["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    args.output.mkdir(parents=True)
    allocation = {
        "order": launch_order, "coreSha256": core_digest, "planSha256": digest, "gpuNames": probe["gpuNames"],
        "modelConfigSha256": file_sha256(args.model_dir / "config.json"), backend: probe["engineVersion"],
        "slurmJobId": os.getenv("SLURM_JOB_ID"), "slurmJobGpus": os.getenv("SLURM_JOB_GPUS"),
        "cudaVisibleDevices": common.get("CUDA_VISIBLE_DEVICES"),
        "usedGpuCount": gpu_count, "allocatedGpuCount": allocated,
    }
    if plan.get("bufferDecodeReadiness") or block_probe_enabled:
        allocation["decodeReadinessProbe"] = check_imported_readiness_probe(plan, common)
    if "nixlReceiveProbeSha256" in plan:
        allocation["nixlReceiveProbe"] = check_imported_nixl_probe(plan, common)
    if early_receive:
        path = subprocess.check_output([sys.executable, "-B", "-c",
            "from vllm.v1.engine import core; print(core.__file__)"], env=common, text=True).splitlines()[-1]
        loaded = file_sha256(Path(path))
        if loaded != plan["earlyReceiveCoreSha256"]:
            raise ValueError("the early-receive experiment did not load its sealed EngineCore overlay")
        allocation["earlyReceiveCoreSha256"] = loaded
    if worker_digest := plan.get("earlyReceiveHandoffWorkerSha256"):
        worker_path = subprocess.check_output([sys.executable, "-B", "-c",
            "from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker; print(base_worker.__file__)"],
            env=common, text=True).splitlines()[-1]
        loaded = file_sha256(Path(worker_path))
        if loaded != worker_digest:
            raise ValueError("the passive handoff experiment did not load the sealed NIXL worker")
        allocation["earlyReceiveHandoffWorkerSha256"] = loaded
    if runner_digest := plan.get("earlyReceiveForwardRunnerSha256"):
        runner_path = subprocess.check_output([sys.executable, "-B", "-c",
            "from vllm.v1.worker.gpu import model_runner; print(model_runner.__file__)"],
            env=common, text=True).splitlines()[-1]
        loaded = file_sha256(Path(runner_path))
        if loaded != runner_digest:
            raise ValueError("the forward timing experiment did not load its sealed GPU model runner")
        allocation["earlyReceiveForwardRunnerSha256"] = loaded
    if graph_runner:
        runner_path = subprocess.check_output([sys.executable, "-B", "-c",
            "from vllm.v1.worker.gpu import model_runner; print(model_runner.__file__)"],
            env=common, text=True).splitlines()[-1]
        loaded = file_sha256(Path(runner_path))
        if loaded != graph_runner:
            raise ValueError("the runtime did not load its sealed CUDA graph replay counter")
        allocation["earlyReceiveGraphRunnerSha256"] = loaded
    if state_digest := plan.get("decodeGraphModelStateSha256"):
        state_path = subprocess.check_output([sys.executable, "-B", "-c",
            "from vllm.v1.worker.gpu.model_states import default; print(default.__file__)"],
            env=common, text=True).splitlines()[-1]
        loaded = file_sha256(Path(state_path))
        if loaded != state_digest:
            raise ValueError("the runtime did not load its sealed CUDA graph model state")
        allocation["decodeGraphModelStateSha256"] = loaded
    if scheduler_digest := plan.get("decodeGraphCohortSchedulerSha256"):
        scheduler_path = subprocess.check_output([sys.executable, "-B", "-c",
            "from vllm.v1.core.sched import scheduler; print(scheduler.__file__)"],
            env=common, text=True).splitlines()[-1]
        loaded = file_sha256(Path(scheduler_path))
        if loaded != scheduler_digest:
            raise ValueError("the runtime did not load its sealed length-batching scheduler")
        allocation["decodeGraphCohortSchedulerSha256"] = loaded
    for key in ("earlyReceiveFirstOutputSha256", "decodeGraphTokenOutputSha256"):
        if key not in plan:
            continue
        output_path = subprocess.check_output([sys.executable, "-B", "-c",
            "from vllm.v1.worker.gpu import async_utils; print(async_utils.__file__)"],
            env=common, text=True).splitlines()[-1]
        loaded = file_sha256(Path(output_path))
        if loaded != plan[key]:
            raise ValueError("the output timing experiment did not load its sealed async output module")
        allocation[key] = loaded
    allocation_path = args.output / "allocation.json"
    allocation_path.write_bytes(json_bytes(allocation))
    calibration_seal = {}
    if "conditionalControlPolicy" in plan or early_receive and not reference_only:
        calibration = args.output / "calibration"
        calibration.mkdir()
        calibration_args = SimpleNamespace(**{**vars(args), "output": calibration})
        calibration_alloc = calibration / "allocation.json"
        calibration_alloc.write_bytes(json_bytes({**allocation, "order": plan["calibrationOrder"]}))
        calibration_start = time.monotonic_ns()
        pairs = {}
        for name in plan["calibrationOrder"]:
            print(f"launching same-policy calibration {name}", flush=True)
            pairs[name] = launch_arm(calibration_args, common, plan, digest, name)
        calibration_launch = calibration / "launch-receipt.json"
        calibration_launch.write_bytes(json_bytes({"schemaVersion": 1, "kind": "gb300-vllm-codesign-launch",
            "planSha256": digest, "allocationSha256": file_sha256(calibration_alloc), "arms": pairs}))
        calibration_seal = {"calibrationLaunchSha256": file_sha256(calibration_launch),
                            "calibrationStartNs": calibration_start, "calibrationEndNs": time.monotonic_ns(),
                            "comparisonStartNs": time.monotonic_ns()}
    results = {}
    capture_started = time.monotonic_ns() if receive_diagnostic else None
    for arm in launch_order:
        print(f"launching {arm}", flush=True)
        results[arm] = launch_arm(args, common, plan, digest, arm)
    if capture_started is not None:
        calibration_seal["diagnosticWindowNs"] = [capture_started, time.monotonic_ns()]
    (args.output / "launch-receipt.json").write_bytes(json_bytes({
        "schemaVersion": 1, "kind": f"gb300-{backend}-codesign-launch", "planSha256": digest,
        "allocationSha256": file_sha256(allocation_path), "arms": results, **calibration_seal,
    }))


if __name__ == "__main__":
    main()
