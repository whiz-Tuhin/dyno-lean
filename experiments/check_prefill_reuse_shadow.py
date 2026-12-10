"""Join Dynamo prefill estimates to native Kimi reuse with fixed offer and worker identity."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from dynosim.capture import sha256
from .check_handoff_isolation import frontend_trace
from .kimi_store_load_join import add_causal_witnesses, capture_join, worker_registry
from .live_engine_codesign import load_plan
from .prepare_ranked_first_decode import nonnegative
from .vllm_prefill_reuse_shadow import MARKER as NATIVE_MARKER, PREFILL_RESULT_MARKER


ROUTER_MARKER = "DYNO_LEAN_PREFILL_SHADOW "


def events(raw, marker, expected):
    for line in raw.decode("utf-8").splitlines():
        if marker not in line:
            continue
        if line.lstrip().startswith("{"):
            block = json.loads(line)
            line = block.get("fields", {}).get("message", block.get("message", ""))
        _, sep, body = line.partition(marker)
        if not sep:
            continue
        event, _ = json.JSONDecoder().raw_decode(body)
        if event["requestId"] in expected:
            if event["schemaVersion"] != 1:
                raise ValueError("unexpected prefill shadow record version")
            yield event


def registry(layout):
    if layout["schemaVersion"] != 1 or layout["kind"] != "prefill-reuse-shadow-topology":
        raise ValueError("expected a version 1 prefill-reuse-shadow-topology")
    source, destinations = {}, set()
    for rank in layout["ranks"]:
        scope = rank["scope"]
        key = scope, rank["engineDpRank"]
        worker = rank["workerId"], rank["dpRank"]
        if (not isinstance(scope, str) or not scope or not nonnegative(key[1]) or not all(map(nonnegative, worker))
                or key in source or worker in destinations):
            raise ValueError("prefill engine ranks must map to distinct Dynamo ranks")
        source[key] = worker
        destinations.add(worker)
    return source


def join(frontend, routes, native, layout, store_capture=None, prefill_arrivals=None, prefix_forwards=None,
         *, prompt_end_forwards=None, decode_handoffs=None):
    expected = {}
    rows = {}
    for offer, trace in frontend.items():
        request = trace["request_id"]
        placement = trace.get("worker") or {}
        worker = placement.get("prefill_worker_id"), placement.get("prefill_dp_rank")
        tokens = trace["input_tokens"]
        if (not isinstance(request, str) or not request or request in expected or worker not in layout.values()
                or not all(map(nonnegative, (*worker, tokens))) or not tokens):
            raise ValueError(f"{offer} lacks a unique frontend context and registered prefill rank")
        expected[request] = (*worker, tokens)
        rows[request] = {"offerId": offer, "promptTokens": tokens, "routerSelectedTokens": None,
                         "routerBestTokens": None, "workerReportedTokens": None, "native": None}
    seen = set()
    for event in events(routes, ROUTER_MARKER, expected):
        request = event["requestId"]
        evidence = event["evidence"]
        stage = evidence["stage"]
        if stage not in {"route", "worker"} or (request, stage) in seen:
            raise ValueError("duplicate or unexpected router shadow stage")
        placement = event["workerId"], event["dpRank"], event["promptTokens"]
        if not all(map(nonnegative, placement)) or placement != expected[request]:
            raise ValueError("router shadow stage disagrees with frontend prefill dispatch")
        seen.add((request, stage))
        if stage == "route":
            rows[request].update({key: evidence[key] for key in ("routerSelectedTokens", "routerBestTokens")})
        else:
            if (request, "route") not in seen:
                raise ValueError("worker report preceded the captured router decision")
            rows[request]["workerReportedTokens"] = evidence["workerReportedTokens"]
    attempts = set()
    lifecycle = {}
    for raw in native:
        for event in events(raw, NATIVE_MARKER, expected):
            request = event["requestId"]
            key = event["scope"], event["engineDpRank"]
            worker = layout.get(key)
            attempt = key, event["attemptId"]
            if (not isinstance(event["attemptId"], str) or not event["attemptId"] or attempt in attempts
                    or rows[request]["native"] is not None or worker is None or not nonnegative(key[1])
                    or not nonnegative(event["promptTokens"]) or (*worker, event["promptTokens"]) != expected[request]):
                raise ValueError("prefill engine shadow does not join to the expected unique native attempt")
            attempts.add(attempt)
            rows[request]["native"] = {"localTokens": event["localCachedTokens"],
                                       "externalTokens": event["externalCachedTokens"],
                                       "storeLookup": event.get("storeLookup"), "timing": event.get("timing")}
            if decode_handoffs is not None:
                prefill_attempt = sha256(event["attemptId"].encode())
                handoff = decode_handoffs.get(request)
                rows[request]["native"].update(prefillAttempt=prefill_attempt,
                    decodeHandoff=handoff if handoff and handoff["prefillAttempt"] == prefill_attempt else None)
            if "prefixReplay" in event:
                rows[request]["native"]["prefixReplay"] = event["prefixReplay"]
                if prefix_forwards is not None:
                    rows[request]["native"]["prefixForward"] = prefix_forwards.get((*key, event["attemptId"]), [])
            if store_capture is not None:
                rows[request]["native"]["storeTransfers"] = store_capture(event)
            if prefill_arrivals is not None:
                lifecycle[request] = (event["scope"], event["engineDpRank"], event["attemptId"])
    if prefill_arrivals is not None:
        seen_results = set()
        for row in rows.values():
            row["prefillArrivalUs"] = prefill_arrivals[row["offerId"]]
        for raw in native:
            for event in events(raw, PREFILL_RESULT_MARKER, expected):
                name = event["requestId"]
                identity = (event["scope"], event["engineDpRank"], event["attemptId"])
                timing = (rows[name]["native"] or {}).get("timing")
                if (name in seen_results or lifecycle.get(name) != identity or timing is None
                        or not event["clock"] or timing.get("schedulerClock") != event["clock"]
                        or not nonnegative(event["completedNs"])):
                    raise ValueError("the native prefill result does not join to its first schedule and clock")
                seen_results.add(name)
                timing["completedNs"] = event["completedNs"]
                if "destinationAtResult" in event:
                    timing["destinationAtResult"] = event["destinationAtResult"]
        if prompt_end_forwards is not None:
            for name, (scope, rank, attempt) in lifecycle.items():
                # A retry/preemption can overwrite or repeat terminal worker rows. Only
                # the independently joined, non-preempted first result makes these eligible.
                rows[name]["native"]["promptEndForward"] = (
                    prompt_end_forwards.get((scope, rank, attempt), []) if name in seen_results else [])
    result = list(rows.values())
    if store_capture is not None:
        add_causal_witnesses(result)
    return result, sum(stage == "route" for _, stage in seen)


def check(plan_path, frontend_path, router_path, native_paths, topology_path, count, checker,
          require_stage_timing=False, store_worker_topology=None, store_worker_logs=(), screen_stock_prefill=False):
    plan, plan_digest = load_plan(plan_path, allow_fixed_factors=screen_stock_prefill)
    if not 0 < count <= len(plan["requests"]):
        raise ValueError("capture requires a nonempty fixed prefix of the sealed plan")
    offers = {row["id"]: row for row in plan["requests"][:count]}
    arrivals = None
    if screen_stock_prefill:
        start = plan.get("prefillScreenBurstStartUs")
        if (not nonnegative(start) or count != len(plan["requests"])
                or start + 120_000_000 > plan["windowUs"]):
            raise ValueError("screening needs the full sealed workload and a 120-second predeclared burst window")
        offers = {key: value for key, value in offers.items()
                  if start <= value["arrivalUs"] < start + 120_000_000}
        arrivals = {key: value["arrivalUs"] - start for key, value in offers.items()}
        if not any(us < 20_000_000 for us in arrivals.values()) or not any(us >= 20_000_000 for us in arrivals.values()):
            raise ValueError("both sealed prefill arrival windows need offers")
    frontend, trace_digest = frontend_trace(frontend_path, offers)
    if frontend.keys() != offers.keys():
        raise ValueError("frontend trace does not cover every selected offer")
    raw_topology = topology_path.read_bytes()
    if router_path is None and not screen_stock_prefill:
        raise ValueError("router evidence is required outside the stock prefill screen")
    raw_router = router_path.read_bytes() if router_path else b""
    raw_native = [path.read_bytes() for path in native_paths]
    worker_digest = {}
    store_capture = None
    if store_worker_topology is not None:
        raw_workers = store_worker_topology.read_bytes()
        raw_loads = [path.read_bytes() for path in store_worker_logs]
        store_capture = capture_join(worker_registry(json.loads(raw_workers)), raw_loads, raw_native)
        worker_digest = {"storeTopologySha256": sha256(raw_workers),
                         "storeLoadLogSha256": [sha256(raw) for raw in raw_loads]}
    ordered_frontend = {offer: frontend[offer] for offer in offers}
    joined, route_rows = join(ordered_frontend, raw_router, raw_native,
                              registry(json.loads(raw_topology)), store_capture, arrivals)
    with TemporaryDirectory(prefix="dyno-prefill-shadow-") as folder:
        inputs = Path(folder) / "evidence.json"
        inputs.write_text(json.dumps({"schemaVersion": 1, "kind": "prefill-reuse-shadow", "offers": joined,
                                      "requireStageTiming": require_stage_timing}))
        result = subprocess.run([str(checker), "check-prefill-reuse-shadow", str(inputs)],
                                capture_output=True, text=True, timeout=60)
    verdict = json.loads(result.stdout)
    return {"kind": "prefill-reuse-shadow-check", "schemaVersion": 1, "matchedRouterRows": route_rows,
            "sources": {"planSha256": plan_digest, "frontendTraceSha256": trace_digest["sha256"],
                        "topologySha256": sha256(raw_topology), "routerLogSha256": sha256(raw_router) if router_path else None,
                        "engineLogSha256": [sha256(raw) for raw in raw_native], **worker_digest}, "leanVerdict": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--require-stage-timing", action="store_true")
    parser.add_argument("--screen-stock-prefill", action="store_true")
    parser.add_argument("--frontend-trace", type=Path, required=True)
    parser.add_argument("--router-log", type=Path, help="required except for a stock prefill screen")
    parser.add_argument("--native-log", type=Path, action="append", default=[])
    parser.add_argument("--store-worker-topology", type=Path)
    parser.add_argument("--store-worker-log", type=Path, action="append", default=[])
    parser.add_argument("--topology", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    if args.store_worker_log and args.store_worker_topology is None:
        parser.error("--store-worker-log requires --store-worker-topology")
    if args.router_log is None and not args.screen_stock_prefill:
        parser.error("--router-log is required unless --screen-stock-prefill is set")
    result = check(args.plan, args.frontend_trace, args.router_log, args.native_log, args.topology, args.count,
                   args.checker.resolve(), args.require_stage_timing, args.store_worker_topology,
                   args.store_worker_log, args.screen_stock_prefill)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(0 if result["leanVerdict"]["status"] == "accepted" else 1)


if __name__ == "__main__":
    main()
