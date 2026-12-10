"""Capture fixed open-loop Dynamo HTTP trials and compare four arms using Lean."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import re
import subprocess
import time

from dynosim.capture import json_bytes, sha256
from .gb300_handoff_metrics import (
    CONDITIONAL_ORDERS, CONDITIONAL_POLICY, SHORT_LOAD_BUILD_RECEIPT, SHORT_LOAD_DECISION_LOG,
    SHORT_LOAD_EXPERIMENT, SHORT_LOAD_POLICY, STATIC_SHORT_POLICY, checked_workers, conditional_factors,
    registered_split_budgets, split_budget_factors,
)
from .live_http_ab import LOOPBACK, percentile, request


ARMS = {
    "baseline": ("routerBaseline", "engineBaseline"),
    "routerOnly": ("routerCandidate", "engineBaseline"),
    "engineOnly": ("routerBaseline", "engineCandidate"),
    "joint": ("routerCandidate", "engineCandidate"),
}
FACTORS = ("routerBaseline", "routerCandidate", "engineBaseline", "engineCandidate")
PROBE_ON_ARMS = {"engineOnly", "joint"}
SHA256 = re.compile(r"[0-9a-f]{64}")
EARLY_RECEIVE_ORDERS = {"abba": ["baseline", "engineOnly", "joint", "routerOnly"],
                        "baab": ["engineOnly", "baseline", "routerOnly", "joint"]}
EARLY_RECEIVE_HOLDOUT_LOAD = 96
EARLY_RECEIVE_QWEN8B_LOAD = 24
DECODE_RUNNER_SLOTS = 32
FIXED_DECODE_LIMIT = 24
FIRST_OUTPUT_ENV = "DYNO_LEAN_READY_FIRST_TOKEN"
DECODE_GRAPH_ENV = "DYNO_LEAN_DECODE_GRAPH"
LENGTH_BATCH_MODE_ENV = "DYNO_LEAN_LENGTH_BATCH_MODE"
LENGTH_BATCH_BOUND_ENV = "DYNO_LEAN_LENGTH_BATCH_BOUND"


def decode_admission_limit(arm: str, capacity_trial: bool, fixed_limit: int | None = None) -> int | None:
    if capacity_trial:
        return FIXED_DECODE_LIMIT if arm in PROBE_ON_ARMS else 16
    return fixed_limit


def early_receive_enabled(arm: str, capacity_trial: bool = False, *, priority_trial: bool = False,
                          graph_trial: bool = False, graph_without_early_receive: bool = False) -> bool:
    return not graph_without_early_receive and (capacity_trial or priority_trial or graph_trial or arm in PROBE_ON_ARMS)


def graph_batch_policy(arm: str, ready: bool) -> str:
    if ready:
        return "ready" if arm in PROBE_ON_ARMS else "strict"
    return "strict" if arm in PROBE_ON_ARMS else "stock"


def early_receive_factors(arm: str, capacity_trial: bool = False, fixed_limit: int | None = None, *,
                          priority_trial: bool = False, graph_trial: bool = False,
                          native_graph_attention: bool = False, graph_context_cap: int | None = None,
                          graph_without_early_receive: bool = False, graph_capture_bound: int | None = None,
                          graph_length_batches: bool = False, graph_ready_batches: bool = False) -> tuple[str, str]:
    enabled = early_receive_enabled(arm, capacity_trial, priority_trial=priority_trial, graph_trial=graph_trial,
                                    graph_without_early_receive=graph_without_early_receive)
    mode = "on" if enabled else "off"
    engine = f"vllm-decode-token-budget:512/early-receive:{mode}"
    if (limit := decode_admission_limit(arm, capacity_trial, fixed_limit)) is not None:
        engine += f"/active:{limit}"
    if priority_trial:
        engine += "/first-output:on" if arm in PROBE_ON_ARMS else "/first-output:off"
    if graph_trial:
        engine += "/decode-cudagraph:full-decode-only" if graph_length_batches or arm in PROBE_ON_ARMS else "/decode-cudagraph:none"
    if native_graph_attention:
        engine += "/decode-attention:flashinfer-native"
    if graph_context_cap is not None:
        engine += f"/decode-context:{graph_context_cap}"
    if graph_capture_bound is not None:
        engine += f"/decode-graph-capture-bound:{graph_capture_bound}"
    if graph_length_batches:
        policy = graph_batch_policy(arm, graph_ready_batches)
        label = {"ready": "ready-lengths", "strict": "alternating-lengths", "stock": "stock"}[policy]
        engine += f"/decode-batching:{label}"
    return "vllm-prefill-token-budget:512", engine


def load_plan(path: Path, *, allow_fixed_factors: bool = False) -> tuple[dict, str]:
    raw = path.read_bytes()
    plan = json.loads(raw)
    if plan.get("schemaVersion") != 1 or plan.get("kind") != "codesign-http-plan":
        raise ValueError("expected a version 1 codesign-http-plan")
    for key in ("gpuCount", "windowUs", "ttftUs", "meanItlUs", "responseUs", "concurrency"):
        if type(plan[key]) is not int or plan[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    allocated = plan.get("allocatedGpuCount", plan["gpuCount"])
    if type(allocated) is not int or allocated < plan["gpuCount"]:
        raise ValueError("the allocated GPU count must cover every GPU used by the run")
    if plan["ttftUs"] > plan["responseUs"]:
        raise ValueError("TTFT budget exceeds response budget")
    if type(plan.get("captureTokenIds", False)) is not bool:
        raise ValueError("captureTokenIds must be a boolean")
    if type(plan.get("captureDecodeReadiness", False)) is not bool:
        raise ValueError("captureDecodeReadiness must be a boolean")
    buffered = plan.get("bufferDecodeReadiness", False)
    if type(buffered) is not bool or buffered and (
            not plan.get("captureDecodeReadiness") or not plan.get("captureTokenIds")
            or not isinstance(plan.get("probeReceiptSha256"), str)
            or not SHA256.fullmatch(plan["probeReceiptSha256"])):
        raise ValueError("buffered readiness requires token capture and a sealed probe")
    if "nixlReceiveProbeSha256" in plan and (not buffered or not plan.get("splitRoleBudgets")
            or not isinstance(plan["nixlReceiveProbeSha256"], str) or not SHA256.fullmatch(plan["nixlReceiveProbeSha256"])):
        raise ValueError("NIXL receive timing requires split workers and sealed buffered probes")
    core_receive = plan.get("nixlCoreReceive", False)
    if type(core_receive) is not bool or core_receive and "nixlReceiveProbeSha256" not in plan:
        raise ValueError("EngineCore receive timing requires the sealed NIXL probe")
    queue_phases = plan.get("nixlQueuePhases", False)
    if type(queue_phases) is not bool or queue_phases and not core_receive:
        raise ValueError("queue phases require the sealed EngineCore receive probe")
    if type(plan.get("splitRoleBudgets", False)) is not bool:
        raise ValueError("splitRoleBudgets must be a boolean")
    crossover = plan.get("prefillReadinessCrossover", False)
    receipt = plan.get("probeReceiptSha256")
    if type(crossover) is not bool or crossover and (
            not plan.get("splitRoleBudgets") or not plan.get("captureTokenIds")
            or plan.get("captureDecodeReadiness") or not isinstance(receipt, str)
            or not SHA256.fullmatch(receipt) or "armOrder" not in plan):
        raise ValueError("a prefill probe crossover requires split roles, sealed order, and exact tokens")
    native_digest = plan.get("nativeCoreSha256")
    if native_digest is not None and (not isinstance(native_digest, str) or not SHA256.fullmatch(native_digest)):
        raise ValueError("invalid expected native runtime digest")
    for key in ("model", *FACTORS):
        if not isinstance(plan[key], str) or not plan[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    static_control = "conditionalControlPolicy" in plan
    if static_control and (plan["conditionalControlPolicy"] != STATIC_SHORT_POLICY or "conditionalRouteTrial" not in plan
                           or plan.get("calibrationOrder") != ["baseline", "engineOnly"]):
        raise ValueError("unrecognized conditional control policy")
    guarded = plan.get("conditionalRouteTrial") == SHORT_LOAD_POLICY
    if ((guarded or "conditionalExperiment" in plan) and
            (not guarded or not static_control or plan.get("conditionalExperiment") != SHORT_LOAD_EXPERIMENT
             or plan.get("sourceBuildReceiptSha256") != SHORT_LOAD_BUILD_RECEIPT)):
        raise ValueError("guarded short-load requires its checked build, calibrated static control and distinct experiment")
    if "conditionalDecisionLog" in plan and (not guarded or plan["conditionalDecisionLog"] != SHORT_LOAD_DECISION_LOG):
        raise ValueError("unexpected frontend logging policy for this experiment")
    early = plan.get("earlyReceiveCoreSha256")
    holdout_load = plan.get("earlyReceiveLoadRps")
    model_ref = plan.get("earlyReceiveModelReferenceSha256")
    capacity_trial = plan.get("earlyReceiveDecodeCapacity", False)
    fixed_limit = plan.get("earlyReceiveFixedDecodeLimit")
    priority_trial = plan.get("earlyReceivePriorityTrial", False)
    graph_trial = "earlyReceiveGraphRunnerSha256" in plan
    native_graph_attention = plan.get("earlyReceiveGraphNativeAttention", False)
    graph_context_cap = plan.get("earlyReceiveGraphContextCap")
    graph_without_early_receive = plan.get("decodeGraphWithoutEarlyReceive", False)
    graph_capture_bound = plan.get("decodeGraphCaptureBound")
    graph_length_scheduler = plan.get("decodeGraphCohortSchedulerSha256")
    graph_ready_batches = plan.get("decodeGraphReadyLengthBatches", False)
    graph_mixed = plan.get("decodeGraphMixedWorkload", False)
    graph_attribution = plan.get("decodeGraphAttribution")
    graph_options = {"graph_trial": graph_trial, "native_graph_attention": native_graph_attention,
                     "graph_context_cap": graph_context_cap, "graph_without_early_receive": graph_without_early_receive,
                     "graph_capture_bound": graph_capture_bound, "graph_length_batches": graph_length_scheduler is not None,
                     "graph_ready_batches": graph_ready_batches}
    stream_details = plan.get("captureStreamDetails", False)
    if (type(stream_details) is not bool or stream_details
            and fixed_limit != FIXED_DECODE_LIMIT and graph_attribution is None):
        raise ValueError("chunk timing requires the fixed-capacity early-receive crossover")
    device_trace = plan.get("earlyReceiveDeviceTrace")
    if type(priority_trial) is not bool or priority_trial and (fixed_limit != FIXED_DECODE_LIMIT or stream_details
            or device_trace is not None or "earlyReceiveHandoffWorkerSha256" in plan):
        raise ValueError("the first-token priority trial requires the fixed decode limit with the timing probes off")
    if graph_trial and (not isinstance(plan["earlyReceiveGraphRunnerSha256"], str)
            or not SHA256.fullmatch(plan["earlyReceiveGraphRunnerSha256"]) or not early or not model_ref
            or device_trace is not None or (stream_details and graph_attribution is None)
            or "earlyReceiveHandoffWorkerSha256" in plan):
        raise ValueError("decode-only graph trial requires the qualified Qwen3-8B workload")
    if "decodeGraphAttribution" in plan or "decodeGraphTokenOutputSha256" in plan:
        token_output = plan.get("decodeGraphTokenOutputSha256")
        if (not graph_trial or graph_context_cap != 272 or graph_without_early_receive is not True
                or not stream_details or not isinstance(token_output, str) or not SHA256.fullmatch(token_output)
                or not isinstance(graph_attribution, dict)
                or graph_attribution.get("schemaVersion") != 1
                or graph_attribution.get("kind") != "short-graph-attribution-cohort"):
            raise ValueError("graph attribution requires sealed token production and the short held-out workload")
        offer_ids = [row["id"] for row in plan["requests"]]
        tail = graph_attribution["tailOffers"]
        if (graph_attribution["offers"] != 240 or len(offer_ids) != 240 or len(tail) != 12
                or len(set(tail)) != len(tail) or not set(tail) <= set(offer_ids)
                or graph_attribution["orderedOffersSha256"] != sha256(json_bytes(offer_ids))):
            raise ValueError("graph attribution tail cohort differs from the sealed ordered offers")
    if "decodeGraphNativeCheckpoints" in plan and (graph_attribution is None
            or plan["decodeGraphNativeCheckpoints"] is not True):
        raise ValueError("the native timing probe requires the sealed graph-attribution workload")
    if type(native_graph_attention) is not bool or native_graph_attention and not graph_trial:
        raise ValueError("native FlashInfer attention requires a sealed graph comparison")
    if graph_context_cap is not None and (not graph_trial or native_graph_attention or type(graph_context_cap) is not int
            or not 0 < graph_context_cap < 4096 or graph_context_cap % 16 != 0
            or any(len(row["prompt"]) + row["outputTokens"] > graph_context_cap for row in plan["requests"])):
        raise ValueError("the decode context cap must cover every frozen offer and align to KV blocks")
    if "decodeGraphWithoutEarlyReceive" in plan and (graph_without_early_receive is not True
            or (graph_context_cap is None and graph_capture_bound is None) or capacity_trial or priority_trial or fixed_limit is not None):
        raise ValueError("isolated decode graphs require a matched context bound with early receive disabled")
    if "decodeGraphMixedWorkload" in plan and (graph_mixed is not True
            or (graph_capture_bound is None and plan.get("earlyReceiveReference") is not True)):
        raise ValueError("the mixed-context workload requires its eager reference or the guarded graph comparison")
    if "decodeGraphCaptureBound" in plan or "decodeGraphModelStateSha256" in plan:
        state = plan.get("decodeGraphModelStateSha256")
        if (not graph_trial or not graph_mixed or not graph_without_early_receive or native_graph_attention
                or graph_context_cap is not None or type(graph_capture_bound) is not int
                or not 0 < graph_capture_bound < 4096 or graph_capture_bound % 16
                or not isinstance(state, str) or not SHA256.fullmatch(state)):
            raise ValueError("guarded decode graphs require the sealed mixed-context decoder and model state")
        lengths = [len(row["prompt"]) + row["outputTokens"] for row in plan["requests"]]
        if not min(lengths, default=4096) <= graph_capture_bound < max(lengths, default=0) <= 4096:
            raise ValueError("the guarded graph workload must exercise both sides of its context bound")
    if "decodeGraphCohortSchedulerSha256" in plan and (graph_capture_bound is None
            or not isinstance(graph_length_scheduler, str) or not SHA256.fullmatch(graph_length_scheduler)):
        raise ValueError("length batching requires the sealed guarded graph scheduler overlay")
    if "decodeGraphReadyLengthBatches" in plan and (graph_ready_batches is not True or graph_length_scheduler is None):
        raise ValueError("ready-aware batching requires the sealed length scheduler")
    if "decodeGraphShuffledLengthOffers" in plan:
        from .guarded_graph_workload import verify_shuffled_mixed_graph

        if not graph_ready_batches:
            raise ValueError("shuffled mixed lengths require the matched strict and ready scheduler experiment")
        verify_shuffled_mixed_graph(plan["requests"], plan["decodeGraphShuffledLengthOffers"])
    if device_trace is not None and (type(device_trace) is not int or not 1 <= device_trace <= EARLY_RECEIVE_HOLDOUT_LOAD
                                     or fixed_limit != FIXED_DECODE_LIMIT or stream_details):
        raise ValueError("device tracing requires its separate fixed-capacity diagnostic")
    if "earlyReceiveHandoffWorkerSha256" in plan and (not isinstance(plan["earlyReceiveHandoffWorkerSha256"], str)
            or not SHA256.fullmatch(plan["earlyReceiveHandoffWorkerSha256"])
            or fixed_limit != FIXED_DECODE_LIMIT or device_trace is not None or stream_details):
        raise ValueError("passive timing requires the sealed fixed-capacity crossover")
    if "earlyReceiveForwardRunnerSha256" in plan and (not isinstance(plan["earlyReceiveForwardRunnerSha256"], str)
            or not SHA256.fullmatch(plan["earlyReceiveForwardRunnerSha256"])
            or "earlyReceiveHandoffWorkerSha256" not in plan):
        raise ValueError("forward event timing requires the sealed passive handoff overlay")
    if "earlyReceiveFirstOutputSha256" in plan and (not isinstance(plan["earlyReceiveFirstOutputSha256"], str)
            or not SHA256.fullmatch(plan["earlyReceiveFirstOutputSha256"])
            or "earlyReceiveForwardRunnerSha256" not in plan):
        raise ValueError("first output timing requires the sealed forward event overlays")
    if type(capacity_trial) is not bool or capacity_trial and (not early or holdout_load != EARLY_RECEIVE_HOLDOUT_LOAD
                                                               or model_ref is not None):
        raise ValueError("the decode admission experiment requires the sealed 96-RPS workload")
    if "earlyReceiveFixedDecodeLimit" in plan and (type(fixed_limit) is not int or fixed_limit != FIXED_DECODE_LIMIT
            or capacity_trial or not early or holdout_load != EARLY_RECEIVE_HOLDOUT_LOAD or model_ref is not None):
        raise ValueError("the fixed-capacity crossover requires the sealed 96-RPS workload and a 24-request active limit")
    if "earlyReceiveModelReferenceSha256" in plan and (not isinstance(model_ref, str) or not SHA256.fullmatch(model_ref)
            or holdout_load != EARLY_RECEIVE_QWEN8B_LOAD or not early):
        raise ValueError("large-model serving comparison requires the sealed Qwen3-8B output reference")
    if "earlyReceiveLoadRps" in plan:
        expected_rate = EARLY_RECEIVE_QWEN8B_LOAD if model_ref is not None else EARLY_RECEIVE_HOLDOUT_LOAD
        if (not early or type(holdout_load) is not int or holdout_load != expected_rate
                or plan["windowUs"] != 10_500_000 or len(plan["requests"]) != 10 * holdout_load
                or any(row["arrivalUs"] != i * 1_000_000 // holdout_load or "expectedTokenSha256" not in row
                       for i, row in enumerate(plan["requests"]))):
            raise ValueError("early-receive holdout needs its sealed ten-second schedule and complete output references")
    if "earlyReceiveCoreSha256" in plan:
        if (not isinstance(early, str) or not SHA256.fullmatch(early) or plan.get("armOrder") not in EARLY_RECEIVE_ORDERS.values()
                or plan.get("calibrationOrder") != ["baseline", "routerOnly"]
                or not plan.get("splitRoleBudgets") or not plan.get("captureTokenIds") or plan["gpuCount"] != 2
                or crossover or plan.get("captureDecodeReadiness") or "conditionalRouteTrial" in plan
                or (plan["routerBaseline"], plan["engineBaseline"]) != early_receive_factors(
                    "baseline", capacity_trial, fixed_limit, priority_trial=priority_trial, **graph_options)
                or (plan["routerCandidate"], plan["engineCandidate"]) != early_receive_factors(
                    "engineOnly", capacity_trial, fixed_limit, priority_trial=priority_trial, **graph_options)):
            raise ValueError("early receive requires the sealed opposite-order P512/D512 experiment")
    elif "conditionalRouteTrial" in plan:
        if (plan["conditionalRouteTrial"] not in (CONDITIONAL_POLICY, SHORT_LOAD_POLICY) or plan.get("armOrder") not in CONDITIONAL_ORDERS
                or (plan["routerBaseline"], plan["engineBaseline"]) != conditional_factors(False, static_control)
                or (plan["routerCandidate"], plan["engineCandidate"]) != conditional_factors(True, candidate_policy=plan["conditionalRouteTrial"])
                or not plan.get("splitRoleBudgets") or not plan.get("captureTokenIds")
                or crossover or plan.get("captureDecodeReadiness") or plan["gpuCount"] != 2):
            raise ValueError("expected an opposed-order conditional route trial at fixed P512/D512")
    else:
        fixed_router = plan["routerBaseline"] == plan["routerCandidate"]
        fixed_engine = plan["engineBaseline"] == plan["engineCandidate"]
        if (fixed_router or fixed_engine) and not (allow_fixed_factors and fixed_router and fixed_engine):
            raise ValueError("both factors must change in their candidate conditions")
    if "earlyReceiveReference" in plan:
        if (plan["earlyReceiveReference"] is not True or not early or holdout_load is not None
                or plan["concurrency"] != 1 or len(plan["requests"]) != 48
                or any("expectedTokenSha256" in row for row in plan["requests"])):
            raise ValueError("stock reference generation requires 48 isolated prompts with no inherited output reference")
    if "armOrder" in plan:
        order = plan["armOrder"]
        if not isinstance(order, list) or len(order) != len(ARMS) or any(
                not isinstance(arm, str) or arm not in ARMS for arm in order) or len(set(order)) != len(ARMS):
            raise ValueError("armOrder must list each of the four conditions once")
    seen = set()
    last_arrival = 0
    for row in plan["requests"]:
        arrival, tokens, output_tokens, name = (row[key] for key in ("arrivalUs", "prompt", "outputTokens", "id"))
        if (not isinstance(name, str) or not name.strip() or name in seen
                or type(arrival) is not int or arrival < last_arrival
                or arrival + plan["responseUs"] > plan["windowUs"]
                or not isinstance(tokens, list) or not tokens
                or any(type(token) is not int or not 0 <= token < 2**32 for token in tokens)
                or type(output_tokens) is not int or output_tokens < 2):
            raise ValueError("invalid offer, ordering, or window coverage")
        if "expectedTokenSha256" in row:
            digest = row["expectedTokenSha256"]
            if not isinstance(digest, str) or not SHA256.fullmatch(digest):
                raise ValueError(f"invalid reference digest for {name}")
        seen.add(name)
        last_arrival = arrival
    if not seen:
        raise ValueError("empty workload")
    return plan, sha256(raw)


def offer_fields(row: dict) -> dict:
    return {"id": row["id"], "arrivalUs": row["arrivalUs"], "inputTokens": len(row["prompt"]),
            "outputTokens": row["outputTokens"]}


def require_factors(plan: dict, arm: str, router: str, engine: str) -> None:
    router_key, engine_key = ARMS[arm]
    if (router, engine) != (plan[router_key], plan[engine_key]):
        raise ValueError(f"runtime fingerprints do not match the sealed plan for {arm}")


def request_body(model: str, row: dict) -> bytes:
    return json_bytes({
        "model": model, "prompt": row["prompt"], "stream": True, "temperature": 0,
        "ignore_eos": True, "max_tokens": row["outputTokens"], "stream_options": {"include_usage": True},
        "nvext": {"extra_fields": ["completion_token_ids"]},
    })


def observe(port: int, row: dict, body: bytes, origin_ns: int, stop_ns: int,
            capture_token_ids: bool = False, *, capture_stream_details: bool = False) -> dict:
    first_ns = last_ns = None
    output = []
    chunks = []
    final_usage = None

    def received(at_ns, ids):
        nonlocal first_ns, last_ns
        if len(output) + len(ids) > row["outputTokens"] or any(
                type(token) is not int or not 0 <= token < 2**32 for token in ids):
            raise ValueError("invalid or excess completion token IDs")
        if first_ns is None:
            first_ns = at_ns
        last_ns = at_ns
        output.extend(ids)
        if capture_stream_details:
            chunks.append({"atUs": (at_ns - origin_ns) // 1000, "count": len(ids)})

    def usage(value):
        nonlocal final_usage
        detail = value.get("prompt_tokens_details")
        final_usage = {"promptTokens": value.get("prompt_tokens"),
                       "cachedPromptTokens": detail.get("cached_tokens") if isinstance(detail, dict) else None}

    dispatch_ns = time.perf_counter_ns()
    status = "timeout"
    if dispatch_ns < stop_ns:
        conn = http.client.HTTPConnection(LOOPBACK, port, timeout=(stop_ns - dispatch_ns) / 1e9)
        try:
            reply = request(conn, body, on_tokens=received, deadline_ns=stop_ns,
                            request_id=row["id"] if capture_token_ids else None,
                            **({"on_usage": usage} if capture_stream_details else {}))
            finished = (reply["finish"] in ("length", "stop")
                        and reply["completionTokens"] == len(output) == row["outputTokens"])
            status = "completed" if finished else "failed"
        except TimeoutError:
            pass
        except (OSError, http.client.HTTPException, RuntimeError, ValueError):
            status = "failed"
        finally:
            conn.close()
    terminal_ns = time.perf_counter_ns()
    if terminal_ns > stop_ns:
        status = "timeout"

    def relative_us(value):
        return None if value is None else (value - origin_ns) // 1000

    return {**offer_fields(row), "status": status, "emittedTokens": len(output),
            "firstTokenUs": relative_us(first_ns), "lastTokenUs": relative_us(last_ns),
            "terminalUs": relative_us(min(terminal_ns, stop_ns)),
            "dispatchDelayUs": relative_us(min(dispatch_ns, stop_ns)) - row["arrivalUs"],
            "tokenSha256": sha256(json_bytes(output)) if output else None,
            **({"requestBodySha256": sha256(body), "tokenChunks": chunks, "streamUsage": final_usage}
               if capture_stream_details else {}),
            **({"tokenIds": output} if capture_token_ids else {})}


def capture(args, plan: dict, plan_sha: str) -> dict:
    require_factors(plan, args.arm, args.router, args.engine)
    bodies = [request_body(plan["model"], row) for row in plan["requests"]]
    with ThreadPoolExecutor(max_workers=plan["concurrency"]) as pool:
        futures = []
        origin = time.perf_counter_ns()
        stop = origin + plan["windowUs"] * 1000
        for row, body in zip(plan["requests"], bodies, strict=True):
            remaining = origin + row["arrivalUs"] * 1000 - time.perf_counter_ns()
            if remaining > 0:
                time.sleep(remaining / 1e9)
            futures.append(pool.submit(observe, args.port, row, body, origin, stop,
                                       plan.get("captureTokenIds", False),
                                       capture_stream_details=plan.get("captureStreamDetails", False)))
        outcomes = [future.result() for future in futures]
        remaining = stop - time.perf_counter_ns()
        if remaining > 0:
            time.sleep(remaining / 1e9)
    clock = {}
    if plan.get("earlyReceiveHandoffWorkerSha256"):
        from .vllm_nixl_receive_probe import clock_domain

        if time.get_clock_info("perf_counter").implementation != time.get_clock_info("monotonic").implementation:
            raise ValueError("capture and handoff use different timing sources")
        clock = {"originMonotonicNs": origin, "clockDomain": clock_domain()}
    return {"schemaVersion": 1, "kind": "codesign-http-capture", "arm": args.arm, "planSha256": plan_sha,
            "router": args.router, "engine": args.engine, "outcomes": outcomes,
            "captureElapsedUs": (time.perf_counter_ns() - origin) // 1000, **clock}


def metrics(rows: list[dict]) -> dict:
    complete = [row for row in rows if row["status"] == "completed"]
    timing = {
        "dispatchDelayMs": [row["dispatchDelayUs"] * 1000 for row in rows],
        "ttftMs": [(row["firstTokenUs"] - row["arrivalUs"]) * 1000 for row in complete],
        "responseMs": [(row["terminalUs"] - row["arrivalUs"]) * 1000 for row in complete],
        "meanItlMs": [(row["lastTokenUs"] - row["firstTokenUs"]) * 1000 / (row["emittedTokens"] - 1)
                      for row in complete],
    }
    return {
        "completed": len(complete),
        **{name: {key: percentile(values, fraction) if values else None
                  for key, fraction in (("p95", .95), ("p99", .99))}
           for name, values in timing.items()},
    }


def gb300_receipt(path: Path, plan_sha: str, capture_digests: dict, arm_order: list[str] | None = None,
                  *, conditional_trial: bool = False, static_control: bool = False, candidate_policy: dict | None = None,
                  early_receive_core: str | None = None, decode_capacity_trial: bool = False,
                  fixed_decode_limit: int | None = None, priority_trial: bool = False,
                  graph_runner: str | None = None, native_graph_attention: bool = False,
                  graph_context_cap: int | None = None, graph_without_early_receive: bool = False,
                  graph_capture_bound: int | None = None, graph_model_state: str | None = None,
                  graph_length_scheduler: str | None = None,
                  graph_ready_batches: bool = False, graph_token_output: str | None = None,
                  backend_log_readback: dict[str, str] | None = None) -> dict:
    launch_raw = path.read_bytes()
    launch = json.loads(launch_raw)
    backends = {"gb300-vllm-codesign-launch": "vllm", "gb300-sglang-codesign-launch": "sglang"}
    backend = backends.get(launch.get("kind"))
    expected = set(arm_order) if arm_order else set(ARMS)
    if (launch.get("schemaVersion") != 1 or backend is None
            or launch.get("planSha256") != plan_sha
            or launch["arms"].keys() != expected or capture_digests.keys() != expected):
        raise ValueError("GB300 launch receipt does not cover the sealed settings")
    allocation_raw = (path.parent / "allocation.json").read_bytes()
    allocation = json.loads(allocation_raw)
    if sha256(allocation_raw) != launch["allocationSha256"] or allocation["planSha256"] != plan_sha:
        raise ValueError("allocation receipt changed or used a different plan")
    if arm_order is not None and allocation.get("order") != arm_order:
        raise ValueError("GB300 launch order differs from the sealed plan")
    if backend == "sglang" and not allocation.get(backend):
        raise ValueError("SGLang launch receipt is missing its runtime version")
    if early_receive_core and (backend != "vllm" or allocation.get("earlyReceiveCoreSha256") != early_receive_core):
        raise ValueError("early-receive EngineCore did not match the loaded overlay")
    if allocation.get("earlyReceiveGraphRunnerSha256") != graph_runner:
        raise ValueError("the CUDA graph replay counter differs from the sealed model runner")
    if allocation.get("decodeGraphModelStateSha256") != graph_model_state:
        raise ValueError("CUDA graph capture used a different model state")
    if allocation.get("decodeGraphCohortSchedulerSha256") != graph_length_scheduler:
        raise ValueError("decode batching used a different scheduler overlay")
    if allocation.get("decodeGraphTokenOutputSha256") != graph_token_output:
        raise ValueError("graph attribution used a different native token ledger overlay")
    engagement = {}
    for arm, item in launch["arms"].items():
        digests = item["files"]
        telemetry = "engine-telemetry.json"
        files = ("runtime.json", "queue-samples.json")
        if conditional_trial:
            files += ("frontend.log", "frontend-config.json")
        if telemetry in digests:
            files = (*files, telemetry)
        if "frontend-request" in digests:
            files += ("frontend-request",)
        if early_receive_core:
            from .vllm_early_receive import AFTER, BEFORE, observed_delta

            files += (BEFORE, AFTER)
        check_backend = native_graph_attention or graph_context_cap is not None or graph_capture_bound is not None
        sealed_backend = "worker-1.log" in digests
        if check_backend and sealed_backend:
            files += ("worker-1.log",)
        for name in ("decode-kv-ready.jsonl", "decode-kv-ready-receipt.json"):
            if name in digests:
                files += (name,)
        directory = path.parent / arm
        topology = any(name.endswith(".prom") for name in digests)
        if topology:
            files += tuple(f"worker-{rank}-{sample}.prom" for rank in range(2) for sample in ("before", "after"))
        if digests["capture.json"] != capture_digests[arm] or any(
                sha256((directory / name).read_bytes()) != digests.get(name)
                for name in files):
            raise ValueError(f"{arm} capture or runtime telemetry changed after launch")
        if check_backend and not sealed_backend:
            expected_log = (backend_log_readback or {}).get(arm)
            if not expected_log or sha256((directory / "worker-1.log").read_bytes()) != expected_log:
                raise ValueError(f"{arm} decode backend log lacks a matching sealed digest or Slurm readback")
        engagement[arm] = {key: item[key] for key in (
            "advertisedBatchTokens", "busyAboveTokens", "queueSamples", "queueSamplesMissing", "peakSampledPending",
        )}
        if "decode-kv-ready.jsonl" in digests:
            engagement[arm]["decodeReadinessSha256"] = digests["decode-kv-ready.jsonl"]
        if "decode-kv-ready-receipt.json" in digests:
            engagement[arm]["decodeReadinessReceiptSha256"] = digests["decode-kv-ready-receipt.json"]
        if telemetry in digests:
            engagement[arm].update({key: item[key] for key in ("reportedKvBlocks", "ranksPerWorker", "preemptions")})
        if topology:
            runtime = json.loads((directory / "runtime.json").read_bytes())
            engagement[arm]["topology"] = runtime.get("topology", runtime["router"])
            engagement[arm]["handoffCounters"] = checked_workers(directory, runtime, require_transfer=not conditional_trial)
            if "roleBudgets" in runtime:
                budgets = registered_split_budgets(runtime["modelDeploymentCards"])
                probe = runtime.get("readinessProbeEnabled")
                factors = split_budget_factors(budgets, probe)
                if conditional_trial:
                    enabled = arm in ("routerOnly", "joint")
                    if budgets != {"prefill": 512, "decode": 512} or probe is not False:
                        raise ValueError("conditional comparison requires stock fixed-budget workers")
                    factors = conditional_factors(enabled, static_control, candidate_policy)
                if early_receive_core:
                    enabled = early_receive_enabled(arm, decode_capacity_trial, priority_trial=priority_trial,
                                                    graph_trial=graph_runner is not None,
                                                    graph_without_early_receive=graph_without_early_receive)
                    if budgets != {"prefill": 512, "decode": 512} or runtime.get("earlyReceiveEnabled") is not enabled:
                        raise ValueError("early-receive comparison requires matched split budgets and explicit modes")
                    if runtime.get("decodeGraphCaptureBound") != graph_capture_bound:
                        raise ValueError("runtime graph capture bound differs from its sealed arm")
                    policy = graph_batch_policy(arm, graph_ready_batches) if graph_length_scheduler is not None else None
                    length_batches = (policy != "stock") if policy is not None else None
                    if runtime.get("decodeGraphLengthBatching") is not length_batches:
                        raise ValueError("runtime decode batching differs from its sealed arm")
                    if runtime.get("decodeGraphBatchPolicy") != (policy if graph_ready_batches else None):
                        raise ValueError("runtime ready-aware policy differs from its sealed arm")
                    factors = early_receive_factors(arm, decode_capacity_trial, fixed_decode_limit,
                                                    priority_trial=priority_trial, graph_trial=graph_runner is not None,
                                                    native_graph_attention=native_graph_attention, graph_context_cap=graph_context_cap,
                                                    graph_without_early_receive=graph_without_early_receive,
                                                    graph_capture_bound=graph_capture_bound,
                                                    graph_length_batches=graph_length_scheduler is not None,
                                                    graph_ready_batches=graph_ready_batches)
                    capacity = (16, 16) if graph_token_output is not None else None
                    if (limit := decode_admission_limit(arm, decode_capacity_trial, fixed_decode_limit)) is not None:
                        capacity = (DECODE_RUNNER_SLOTS, limit)
                        decode = runtime["workerArgvByRole"]["decode"]
                        if (decode[decode.index("--max-num-seqs") + 1], decode[decode.index("--max-num-active-seqs") + 1]) != tuple(map(str, capacity)):
                            raise ValueError("decode capacity differs from the sealed worker arguments")
                    priority = arm in PROBE_ON_ARMS if priority_trial else None
                    if runtime.get("priorityFirstTokenEnabled") is not priority:
                        raise ValueError("runtime priority policy differs from its sealed arm")
                    graph = (graph_length_scheduler is not None or arm in PROBE_ON_ARMS) if graph_runner is not None else None
                    if graph is not None:
                        from .vllm_decode_graph import SERVICE_CONTEXT_TOKENS, check_arguments, check_decode_backend

                        check_arguments(runtime["workerArgvByRole"], graph, item["reportedKvBlocks"],
                                        native_attention=native_graph_attention,
                                        context_cap=SERVICE_CONTEXT_TOKENS if graph_capture_bound is not None else graph_context_cap)
                    engagement[arm]["earlyReceive"] = observed_delta(directory, enabled, capacity=capacity,
                                                                      priority=priority, graph=graph)
                    if check_backend:
                        expected_backend = "flashinfer-native" if native_graph_attention else "trtllm-gen"
                        engagement[arm]["earlyReceive"]["decodeAttention"] = check_decode_backend(
                            directory / "worker-1.log", expected_backend,
                            SERVICE_CONTEXT_TOKENS if graph_capture_bound is not None else graph_context_cap)
                        engagement[arm]["earlyReceive"]["backendLogSealed"] = sealed_backend
                if (budgets != runtime["roleBudgets"]
                        or probe is not None and type(probe) is not bool
                        or factors != (runtime["router"], runtime["engine"])):
                    raise ValueError(f"{arm} recorded different budgets than the workers advertised")
                engagement[arm]["roleBudgets"] = budgets
                if probe is not None:
                    engagement[arm]["readinessProbeEnabled"] = probe
    return {"launchSha256": sha256(launch_raw), "slurmJobId": allocation["slurmJobId"],
            "coreSha256": allocation.get("coreSha256"),
            "order": allocation.get("order"), "backend": backend, "engineVersion": allocation.get(backend),
            "arms": engagement,
            **({"decodeReadinessProbe": allocation["decodeReadinessProbe"]}
               if "decodeReadinessProbe" in allocation else {})}


def crossover_receipt(blocks: list[tuple[Path, list[str]]], plan: dict, plan_sha: str, digests: dict) -> dict:
    if (len(blocks) != 2 or any(len(order) != 2 for _, order in blocks)
            or [arm for _, order in blocks for arm in order] != plan["armOrder"]):
        raise ValueError("the two crossover blocks must realize the whole sealed phase order")
    receipts = []
    for path, order in blocks:
        probe_enabled = set(order) == PROBE_ON_ARMS
        if not probe_enabled and set(order) != ARMS.keys() - PROBE_ON_ARMS:
            raise ValueError("a crossover block may use only one probe mode")
        receipt = gb300_receipt(path, plan_sha, {arm: digests[arm] for arm in order}, order)
        probe = receipt.get("decodeReadinessProbe")
        modes_match = (probe and probe.get("receiptSha256") == plan["probeReceiptSha256"]
                       if probe_enabled else probe is None)
        if not modes_match or any(
                runtime.get("readinessProbeEnabled") is not probe_enabled
                or ("decodeReadinessSha256" in runtime) != probe_enabled
                or ("decodeReadinessReceiptSha256" in runtime) != probe_enabled
                for runtime in receipt["arms"].values()):
            raise ValueError("crossover source or readiness artifacts do not match the sealed probe mode")
        receipts.append(receipt)
    identity = ("slurmJobId", "coreSha256", "backend", "engineVersion")
    first, second = receipts
    if any(first[key] != second[key] for key in identity) or first["backend"] != "vllm":
        raise ValueError("crossover blocks did not share one vLLM allocation and runtime")
    return {**{key: first[key] for key in identity}, "order": plan["armOrder"],
            "blockLaunchSha256": [receipt["launchSha256"] for receipt in receipts],
            "arms": first["arms"] | second["arms"]}


def compare(args, plan: dict, plan_sha: str, launch_receipt: Path | None = None, *,
            crossover_blocks: list[tuple[Path, list[str]]] | None = None, calibration_only: bool = False,
            backend_log_readback: dict[str, str] | None = None) -> dict:
    workload = {key: plan[key] for key in ("gpuCount", "windowUs", "ttftUs", "meanItlUs", "responseUs", *FACTORS)}
    workload["gpuCount"] = plan.get("allocatedGpuCount", plan["gpuCount"])
    workload.update(schemaVersion=1, kind="codesign-workload", requests=[
        {**offer_fields(row), "expectedTokenSha256": row.get("expectedTokenSha256")} for row in plan["requests"]
    ])
    if plan.get("captureStreamDetails"):
        workload["captureStreamDetails"] = True
    conditional = "conditionalRouteTrial" in plan
    early_receive = plan.get("earlyReceiveCoreSha256")
    decode_capacity_trial = plan.get("earlyReceiveDecodeCapacity", False)
    fixed_decode_limit = plan.get("earlyReceiveFixedDecodeLimit")
    priority_trial = plan.get("earlyReceivePriorityTrial", False)
    graph_runner = plan.get("earlyReceiveGraphRunnerSha256")
    native_graph_attention = plan.get("earlyReceiveGraphNativeAttention", False)
    graph_context_cap = plan.get("earlyReceiveGraphContextCap")
    graph_without_early_receive = plan.get("decodeGraphWithoutEarlyReceive", False)
    graph_capture_bound = plan.get("decodeGraphCaptureBound")
    graph_length_scheduler = plan.get("decodeGraphCohortSchedulerSha256")
    graph_ready_batches = plan.get("decodeGraphReadyLengthBatches", False)
    if calibration_only and not (early_receive or conditional and "conditionalControlPolicy" in plan):
        raise ValueError("same-policy calibration requires the predeclared matched static comparator")
    if conditional:
        workload["kind"] = "router-calibration-workload" if calibration_only else "router-replication-workload"
    if early_receive:
        workload["kind"] = "engine-calibration-workload" if calibration_only else "engine-replication-workload"
    captures = {}
    digests = {}
    capture_times = {}
    for path in args.captures:
        raw = path.read_bytes()
        item = json.loads(raw)
        arm = item["arm"]
        if (arm not in ARMS or arm in captures or item["planSha256"] != plan_sha
                or item.get("kind") != "codesign-http-capture" or item.get("schemaVersion") != 1):
            raise ValueError("capture does not belong to a unique arm in the sealed plan")
        require_factors(plan, arm, item["router"], item["engine"])
        capture_times[arm] = item["captureElapsedUs"]
        if type(capture_times[arm]) is not int or capture_times[arm] < plan["windowUs"]:
            raise ValueError(f"{arm} did not observe the full measurement window")
        digests[arm] = sha256(raw)
        captures[arm] = {key: item[key] for key in ("router", "engine", "outcomes")}
    if plan.get("prefillReadinessCrossover"):
        if launch_receipt is not None or crossover_blocks is None:
            raise ValueError("a prefill probe crossover requires both physical block receipts")
        hardware = crossover_receipt(crossover_blocks, plan, plan_sha, digests)
    else:
        if crossover_blocks is not None or "armOrder" in plan and launch_receipt is None:
            raise ValueError("a plan that seals arm order requires the GB300 launch receipt")
        order = plan["calibrationOrder"] if calibration_only else plan.get("armOrder")
        hardware = gb300_receipt(launch_receipt, plan_sha, digests, order,
                                 conditional_trial=conditional, static_control="conditionalControlPolicy" in plan,
                                 candidate_policy=plan.get("conditionalRouteTrial"),
                                 early_receive_core=early_receive, decode_capacity_trial=decode_capacity_trial,
                                 fixed_decode_limit=fixed_decode_limit, priority_trial=priority_trial,
                                 graph_runner=graph_runner, native_graph_attention=native_graph_attention,
                                 graph_context_cap=graph_context_cap, graph_without_early_receive=graph_without_early_receive,
                                 graph_capture_bound=graph_capture_bound, graph_model_state=plan.get("decodeGraphModelStateSha256"),
                                 graph_length_scheduler=graph_length_scheduler, graph_ready_batches=graph_ready_batches,
                                 graph_token_output=plan.get("decodeGraphTokenOutputSha256"),
                                 backend_log_readback=backend_log_readback) if launch_receipt else None
    if "nativeCoreSha256" in plan and (hardware is None or hardware["coreSha256"] != plan["nativeCoreSha256"]):
        raise ValueError("the loaded runtime differs from the native build sealed in the plan")
    if plan["routerBaseline"] == "topology:aggregated" and (
            hardware is None or any(hardware["arms"][arm].get("topology") != item["router"]
                                    for arm, item in captures.items())):
        raise ValueError("the topology comparison must verify worker roles and metrics for every arm")
    if plan.get("captureDecodeReadiness"):
        if hardware is None or any(
                ("decodeReadinessSha256" in runtime) != (runtime.get("topology") == "topology:disaggregated")
                for runtime in hardware["arms"].values()):
            raise ValueError("decode readiness files must be sealed for the split arms only")
    if plan.get("bufferDecodeReadiness"):
        if (hardware.get("decodeReadinessProbe", {}).get("receiptSha256") != plan["probeReceiptSha256"]
                or any(("decodeReadinessReceiptSha256" in runtime) != ("decodeReadinessSha256" in runtime)
                       for runtime in hardware["arms"].values())):
            raise ValueError("buffered readiness requires an imported probe and explicit per-arm flush receipts")
    if plan.get("splitRoleBudgets"):
        for arm, item in captures.items():
            runtime = hardware["arms"][arm] if hardware else {}
            probe_enabled = arm in PROBE_ON_ARMS if plan.get("prefillReadinessCrossover") else None
            if runtime.get("topology") != "topology:disaggregated" or "roleBudgets" not in runtime:
                raise ValueError(f"{arm} lacks its registered split workers")
            factors = (conditional_factors(arm in ("routerOnly", "joint"), "conditionalControlPolicy" in plan, plan["conditionalRouteTrial"]) if conditional
                       else split_budget_factors(runtime["roleBudgets"], probe_enabled))
            if early_receive:
                factors = early_receive_factors(arm, decode_capacity_trial, fixed_decode_limit,
                                                priority_trial=priority_trial, graph_trial=graph_runner is not None,
                                                native_graph_attention=native_graph_attention, graph_context_cap=graph_context_cap,
                                                graph_without_early_receive=graph_without_early_receive,
                                                graph_capture_bound=graph_capture_bound,
                                                graph_length_batches=graph_length_scheduler is not None,
                                                graph_ready_batches=graph_ready_batches)
            if factors != (item["router"], item["engine"]):
                raise ValueError(f"{arm} must verify the realized prefill and decode budgets")
    args.output.mkdir(parents=True)
    expected = args.output / "workload.json"
    expected.write_bytes(json_bytes(workload))
    artifacts = args.output / "observations.json"
    artifacts.write_bytes(json_bytes({"schemaVersion": 1, "kind": "codesign-observations", **captures}))
    result = subprocess.run([args.checker, "check-codesign", expected, artifacts], capture_output=True, timeout=30)
    (args.output / "lean-verdict.json").write_bytes(result.stdout)
    verdict = json.loads(result.stdout)
    if result.returncode or verdict.get("status") != "accepted":
        raise ValueError(f"Lean rejected the live comparison: {verdict.get('reason')}")
    evidence = verdict["details"]
    if "qualityReferenceComplete" not in evidence:
        raise ValueError("the Lean checker predates output verification; rebuild it with lake build")
    normalization = 1e6 / evidence["gpuMicrosecondsPerArm"]
    arms = {}
    for arm, item in captures.items():
        measurement = metrics(item["outcomes"])
        counts = evidence["arms"][arm]
        if plan.get("captureStreamDetails") and counts.get("streamObservationsChecked") != len(plan["requests"]):
            raise ValueError("the Lean checker did not validate every client stream")
        quality_count = counts.get("qualityQualified")
        arms[arm] = {"qualityCompared": 0, "qualityMismatches": 0, **measurement, **counts,
                     "captureElapsedUs": capture_times[arm],
                     "latencyQualifiedPerGpuSecond": counts["qualified"] * normalization,
                     "qualityValidatedGoodputPerGpuSecond":
                         quality_count * normalization if quality_count is not None else None}
    return {"schemaVersion": 1, "kind": "codesign-live-http", "planSha256": plan_sha,
            "checkerSha256": sha256(args.checker.read_bytes()), "captureSha256": digests,
            "usedGpuCount": plan["gpuCount"], "allocatedGpuCount": workload["gpuCount"],
            "measurement": {"offers": len(plan["requests"]), **{key: plan[key] for key in (
                "windowUs", "ttftUs", "meanItlUs", "responseUs",
            )}},
            "qualityReferenceComplete": evidence["qualityReferenceComplete"],
            "arms": arms, "leanVerdict": verdict,
            **({"captureTokenIds": True} if plan.get("captureTokenIds") else {}),
            **({"gb300": hardware} if hardware else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    record = commands.add_parser("capture")
    record.add_argument("--arm", choices=ARMS, required=True)
    record.add_argument("--router", required=True, help="fingerprint of the launched router configuration")
    record.add_argument("--engine", required=True, help="fingerprint of the launched engine configuration")
    record.add_argument("--port", required=True, type=int)
    check = commands.add_parser("compare")
    check.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    check.add_argument("--gb300-receipt", type=Path, help="link and check the runtime and queue telemetry bundle")
    check.add_argument("captures", nargs=4, type=Path)
    for command in (record, check):
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan, digest = load_plan(args.plan)
    if args.command == "capture":
        if not 0 < args.port < 65536:
            parser.error("port must be in 1–65535")
        if args.output.exists():
            parser.error("capture output already exists")
        receipt = capture(args, plan, digest)
        with args.output.open("xb") as file:
            file.write(json_bytes(receipt))
    else:
        receipt = compare(args, plan, digest, args.gb300_receipt)
        (args.output / "results.json").write_bytes(json_bytes(receipt))


if __name__ == "__main__":
    main()
