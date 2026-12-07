"""Replay a fixed workload across Dynamo queue thresholds and modeled engine token budgets."""

from __future__ import annotations

import argparse
import json
import subprocess
from decimal import Decimal
import math
from pathlib import Path

from dynosim.capture import (
    _source_provenance, json_bytes, load_spec, offered_requests, reconcile_rows, rows_bytes, sha256,
)

ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ("vllm", "sglang", "trtllm")
# The pinned replay worker reports Dynamo's fallback when the top-level budget is unset.
REPLAY_PREFILL_FALLBACK = 10_000_000
TOKEN_BUDGETS = (32, 96)
QUEUE_THRESHOLDS = (None, 0.35)
REPEATS = 5
TTFT_MS = 30
MEAN_ITL_MS = 3


def microseconds(milliseconds: float) -> int:
    value = Decimal(str(milliseconds)) * 1000
    if not value.is_finite() or value < 0 or value != value.to_integral_value():
        raise ValueError(f"expected a nonnegative integral microsecond timestamp: {milliseconds}")
    return int(value)


def replay(backend, engine_args, workload, router_config):
    from aisim.sweeper.provider import AdapterReplaySpec, RuntimeHookSpec
    from aisim.sweeper.replay import BackendDeploymentSpec, ReplayOutputRequirements, ReplaySpec
    from dynamo.replay.simulation import DynamoReplayRunnerFactory

    deployment = BackendDeploymentSpec(
        deployment_mode="agg", backend=backend, backend_version="current",
        num_workers=2, agg_engine_args=engine_args,
    )
    placement = RuntimeHookSpec(
        provider="dynamo.router", kind="placement_policy", api_version=1,
        config={"router_mode": "kv_router", "router_config": router_config},
    )
    spec = ReplaySpec(
        backend_deployment=deployment, workload=workload,
        goal={"target": "goodput", "sla": {"ttft_ms": TTFT_MS, "itl_ms": MEAN_ITL_MS}},
        adapters={"dynamo.router": AdapterReplaySpec(runtime_hooks=(placement,))},
    )
    runner = DynamoReplayRunnerFactory().create(0)
    try:
        report = runner.run(spec, output_requirements=ReplayOutputRequirements(capture_per_request=True))
        return report.metadata["native_report"]
    finally:
        runner.close()


def queue_interval(row):
    history = row["routing_history"]
    if len(history) != 1 or history[0]["pool"] != "agg":
        raise ValueError(f"{row['uuid']}: expected one initial router decision for aggregated serving")
    route = history[0]
    if route["outcome"] == "queued":
        return {"enteredUs": microseconds(route["queue_entered_at_ms"]),
                "releasedUs": microseconds(route["released_at_ms"]),
                "reportedWaitUs": microseconds(route["queue_wait_ms"])}
    if (route["outcome"] != "immediate" or route["queue_entered_at_ms"] is not None
            or route["released_at_ms"] is not None or route["queue_wait_ms"] != 0):
        raise ValueError(f"{row['uuid']}: invalid immediate router decision")
    return None


def engine_admissions(row):
    entries = row["admission_history"]
    if any(event["pool"] != "agg" or event["pool_admission_ordinal"] != event["admission_ordinal"]
           for event in entries):
        raise ValueError(f"{row['uuid']}: expected only aggregated engine admissions")
    return {
        "firstAdmittedUs": microseconds(row["first_admit_ms"]),
        "admissionCount": row["admission_count"], "readmissionCount": row["readmission_count"],
        "admissions": [{"ordinal": event["admission_ordinal"], "atUs": microseconds(event["at_ms"]),
                        "isReadmission": event["is_readmission"]} for event in entries],
    }


def check_run(report, workload, expected_path, directory, checker):
    native_rows = report["per_request"]
    ledger = reconcile_rows({"workload": workload}, native_rows)
    if not ledger["captureComplete"] or any(row["terminal_status"] != "completed" for row in native_rows):
        raise ValueError(f"replay did not produce one completion per offer: {ledger['anomalies']}")

    completions = [
        {"id": row["uuid"], "arrivalUs": microseconds(row["arrival_time_ms"]),
         "inputTokens": row["input_length"], "outputTokens": row["output_length"],
         "firstTokenUs": microseconds(row["first_token_ms"]), "lastTokenUs": microseconds(row["last_token_ms"]),
         "terminalUs": microseconds(row["terminal_time_ms"]), "queue": queue_interval(row),
         **engine_admissions(row)}
        for row in sorted(native_rows, key=lambda item: item["uuid"])
    ]
    observations = directory / "completions.json"
    observations.write_bytes(json_bytes({
        "schemaVersion": 1, "kind": "engine-replay-admission-completions", "requests": completions,
    }))
    result = subprocess.run([checker, "check-engine-replay", expected_path, observations],
                            capture_output=True, text=True, timeout=10)
    verdict = json.loads(result.stdout)
    summary = report["summary"]
    queued = [row["queue"] for row in completions if row["queue"] is not None]
    if result.returncode or verdict["status"] != "accepted" or verdict["details"] != {
        "offered": workload["request_count"], "completed": summary["completed_requests"],
        "qualifying": summary["goodput_completed_requests"],
        "queued": len(queued), "queueWaitUs": sum(queue["reportedWaitUs"] for queue in queued),
        "readmittedRequests": sum(row["readmissionCount"] > 0 for row in completions),
        "readmissions": sum(row["readmissionCount"] for row in completions),
    }:
        raise ValueError(f"native and Lean counts differ: {verdict}")

    raw = rows_bytes(native_rows)
    (directory / "native.jsonl").write_bytes(raw)
    return {
        "nativeRowsSha256": sha256(raw), "leanVerdict": verdict,
        "nativeCompleted": summary["completed_requests"], "nativeSloQualified": summary["goodput_completed_requests"],
        "routedViaQueue": len(queued),
    }


def run(output: Path, checker: Path, arrival_interval_ms: float,
        absolute_thresholds: tuple[Decimal, ...] = (), prompt_tokens: int = 64,
        backends: tuple[str, ...] = BACKENDS, kv_blocks: int = 128):
    base = load_spec()
    workload = dict(base["workload"], isl=prompt_tokens, osl=8, request_count=48,
                    arrival_interval_ms=arrival_interval_ms)
    base_engine_args = dict(base["backend_deployment"]["prefill_engine_args"],
                            worker_type="aggregated", num_gpu_blocks=kv_blocks, max_num_seqs=16,
                            enable_chunked_prefill=True)
    output.mkdir(parents=True)
    expected = output / "workload.json"
    expected.write_bytes(json_bytes({
        "schemaVersion": 1, "kind": "engine-replay-workload",
        "ttftUs": microseconds(TTFT_MS), "meanItlUs": microseconds(MEAN_ITL_MS),
        "requests": [
            {"id": offer["uuid"], "arrivalUs": microseconds(offer["arrivalMs"]),
             "inputTokens": offer["inputTokens"], "outputTokens": offer["requestedOutputTokens"]}
            for offer in offered_requests({"workload": workload})
        ],
    }))
    cases = []
    for backend in backends:
        for budget in TOKEN_BUDGETS:
            # The nested SGLang chunk cap never fills the top-level advertised router budget.
            router_budget = REPLAY_PREFILL_FALLBACK if backend == "sglang" else budget
            fractions = dict.fromkeys((*QUEUE_THRESHOLDS,
                                       *(float(limit / router_budget) for limit in absolute_thresholds)))
            for threshold in fractions:
                engine_args = dict(base_engine_args, engine_type=backend)
                if backend == "sglang":
                    token_knob = "sglang.chunked_prefill_size"
                    engine_args["sglang"] = {"chunked_prefill_size": budget}
                else:
                    token_knob = "max_num_batched_tokens"
                    engine_args[token_knob] = budget
                router_config = {"router_temperature": 0.0, "router_queue_threshold": threshold}
                samples = []
                for repeat in range(1, REPEATS + 1):
                    directory = output / f"{backend}-{budget}-{threshold}-{repeat}"
                    directory.mkdir()
                    native = replay(backend, engine_args, workload, router_config)
                    samples.append(check_run(native, workload, expected, directory, checker))
                cases.append({"backendModel": backend, "engineArgs": engine_args,
                              "tokenKnob": token_knob, "tokenBudget": budget,
                              "replayRouterPrefillBudget": router_budget,
                              "nominalQueueThresholdTokens": None if threshold is None else router_budget * threshold,
                              "routerConfig": router_config, "samples": samples})
                print(backend, budget, threshold, [sample["nativeSloQualified"] for sample in samples], flush=True)
    (output / "results.json").write_bytes(json_bytes({
        "schemaVersion": 1, "kind": "dynamo-native-cpu-engine-queue-replay",
        "producer": _source_provenance(), "checkerSha256": sha256(checker.read_bytes()),
        "runnerSha256": sha256(Path(__file__).read_bytes()), "workloadSha256": sha256(expected.read_bytes()),
        "workload": workload, "numAggregatedWorkers": 2, "maxTtftMs": TTFT_MS, "maxMeanItlMs": MEAN_ITL_MS,
        "absoluteQueueThresholdTokens": list(map(str, absolute_thresholds)),
        "cases": cases,
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    parser.add_argument("--arrival-interval-ms", type=float, default=1.0)
    parser.add_argument("--prompt-tokens", type=int, default=64)
    parser.add_argument("--kv-blocks", type=int, default=128, help="modeled KV-cache blocks per worker")
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=BACKENDS)
    parser.add_argument("--absolute-queue-threshold-tokens", nargs="+", type=Decimal, default=(),
                        help="add thresholds normalized to the router's advertised replay budget")
    args = parser.parse_args()
    try:
        interval_us = microseconds(args.arrival_interval_ms)
    except ValueError as error:
        parser.error(str(error))
    if not interval_us or min(args.prompt_tokens, args.kv_blocks) < 1:
        parser.error("arrival interval, prompt length and KV capacity must be positive")
    if any(not limit.is_finite() or limit < 0 or not math.isfinite(float(limit))
           for limit in args.absolute_queue_threshold_tokens):
        parser.error("queue thresholds must be nonnegative and finite")
    run(args.output, args.checker.resolve(strict=True), args.arrival_interval_ms,
        tuple(args.absolute_queue_threshold_tokens), args.prompt_tokens, tuple(dict.fromkeys(args.backends)),
        args.kv_blocks)


if __name__ == "__main__":
    main()
