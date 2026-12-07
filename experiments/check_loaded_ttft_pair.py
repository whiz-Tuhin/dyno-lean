"""Verify matched GB300 response timing corrections under offered load."""

import argparse
from collections import defaultdict
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from dynosim.capture import json_bytes, sha256
from .check_handoff_isolation import frontend_trace
from .live_engine_codesign import ARMS, SHA256, compare, load_plan


def route_class(trace: dict, cards: dict) -> str:
    route = trace.get("worker") or {}
    prefill, decode = route.get("prefill_worker_id"), route.get("decode_worker_id")
    if cards.get(prefill) == "prefill" and cards.get(decode) == "decode":
        return "remotePrefill"
    if prefill == decode and cards.get(decode) == "aggregated":
        return "aggregate"
    if prefill in (None, decode) and cards.get(decode) == "decode":
        return "decodeOnlyObserved"
    return "unattributed"


def measure_arm(directory: Path, offers: dict, score: dict, trace_digest: str) -> tuple[dict, dict]:
    outcomes = json.loads((directory / "capture.json").read_bytes())["outcomes"]
    complete = {row["id"]: row for row in outcomes if row["status"] == "completed"}
    traces, trace_summary = frontend_trace(directory / "frontend-request", {name: offers[name] for name in complete})
    if trace_summary.get("sha256") != trace_digest:
        raise ValueError(f"frontend request trace changed or was not captured in {directory.name}")
    runtime = json.loads((directory / "runtime.json").read_bytes())
    cards = {card["instance_id"]: card["card_json"]["worker_type"] for card in runtime["modelDeploymentCards"]}
    timing, itl_gaps, tokens = defaultdict(list), defaultdict(list), {}
    for name, row in complete.items():
        tokens[name] = row["tokenIds"]
        if len(tokens[name]) != offers[name]["outputTokens"] or sha256(json_bytes(tokens[name])) != row["tokenSha256"]:
            raise ValueError(f"completed output does not match its sealed digest for {name}")
        trace = traces.get(name, {})
        reported = trace.get("ttft_ms")
        if type(reported) not in (int, float) or not isfinite(reported) or reported < 0 or not trace.get("request_id"):
            continue
        observed = (row["firstTokenUs"] - row["arrivalUs"] - row["dispatchDelayUs"]) / 1000
        if observed < 0:
            raise ValueError(f"first token preceded dispatch for {name}")
        route = route_class(trace, cards)
        timing[route].append((observed, reported))
        reported_itl = trace.get("avg_itl_ms")
        if type(reported_itl) in (int, float) and isfinite(reported_itl) and reported_itl >= 0:
            observed_itl = (row["lastTokenUs"] - row["firstTokenUs"]) / (1000 * (row["emittedTokens"] - 1))
            itl_gaps[route].append(observed_itl - reported_itl)

    by_route = {}
    for route, samples in sorted(timing.items()):
        differences = [observed - reported for observed, reported in samples]
        errors = sorted(map(abs, differences))
        itl_errors = sorted(map(abs, itl_gaps[route]))
        by_route[route] = {"joinedRequests": len(samples), "medianClientMinusTraceMs": median(differences),
                           "clientMedianMs": median(observed for observed, _ in samples),
                           "p95AbsoluteErrorMs": errors[ceil(0.95 * len(errors)) - 1],
                           "itlJoinedRequests": len(itl_gaps[route]),
                           "medianClientMinusTraceItlMs": median(itl_gaps[route]) if itl_gaps[route] else None,
                           "p95AbsoluteItlErrorMs": itl_errors[ceil(0.95 * len(itl_errors)) - 1] if itl_errors else None}
    counts = {key: score[key] for key in ("completed", "qualified", "qualityMismatches", "ttftMs",
                                          "dispatchDelayMs", "latencyQualifiedPerGpuSecond",
                                          "qualityValidatedGoodputPerGpuSecond")}
    return ({**counts, "offered": len(offers), "noFirstToken": sum(row["firstTokenUs"] is None for row in outcomes),
             "unfinishedAfterFirstToken": sum(row["status"] != "completed" and row["firstTokenUs"] is not None
                                             for row in outcomes),
             "completedWithoutTiming": len(complete) - sum(len(samples) for samples in timing.values()),
             "routes": by_route}, tokens)


def check_loaded_pair(root: Path, output: Path, checker: Path) -> dict:
    plan, plan_digest = load_plan(root / "plan.json")
    gate = plan["loadedTtftGate"]
    itl_gate = plan.get("loadedItlGate")
    order = plan["buildOrder"]
    if (plan["concurrency"] < 2 or not plan.get("captureTokenIds")
            or order not in (["candidate", "baseline"], ["baseline", "candidate"])
            or (root / "build-order.txt").read_text().splitlines() != order):
        raise ValueError("expected the sealed loaded experiment and its recorded build order")
    expected_factors = ("topology:aggregated", "topology:disaggregated", "vllm-token-budget:512",
                        "vllm-token-budget:1024")
    if tuple(plan[key] for key in ("routerBaseline", "routerCandidate", "engineBaseline", "engineCandidate")) != expected_factors:
        raise ValueError("expected the sealed two-layout, two-budget comparison")
    if (gate["primaryBudget"] != 512 or not 0 < gate["minimumJoinedFraction"] <= 1
            or gate["candidateP95AbsoluteErrorMs"] <= 0 or gate["minimumIncumbentRemoteMedianGapMs"] <= 0):
        raise ValueError("invalid loaded timing gates")
    if itl_gate is not None and any(not isfinite(itl_gate[key]) or itl_gate[key] <= 0 for key in (
            "p95AbsoluteErrorMs", "minimumIncumbentRemoteMedianExcessMs")):
        raise ValueError("invalid loaded ITL gates")
    builds_raw = (root / "native-core-sha256.json").read_bytes()
    builds = json.loads(builds_raw)
    if (set(builds) != set(order) or any(not SHA256.fullmatch(value) for value in builds.values())
            or builds["baseline"] == builds["candidate"]):
        raise ValueError("expected two distinct sealed native builds")
    offers = {row["id"]: row for row in plan["requests"]}
    allocations, measurements, token_ids, lean = {}, {}, {}, {}
    for build in order:
        scope = root / build
        launch_path = scope / "launch-receipt.json"
        launch = json.loads(launch_path.read_bytes())
        allocations[build] = json.loads((scope / "allocation.json").read_bytes())
        if allocations[build]["coreSha256"] != builds[build]:
            raise ValueError(f"{build} did not load the sealed native runtime")
        paths = [scope / arm / "capture.json" for arm in ARMS]
        result = compare(SimpleNamespace(captures=paths, output=output / build, checker=checker),
                         plan, plan_digest, launch_path)
        if not result["qualityReferenceComplete"]:
            raise ValueError("each offer requires a reference output digest")
        lean[build] = {"checkerSha256": result["checkerSha256"], "captureSha256": result["captureSha256"],
                       "launchSha256": result["gb300"]["launchSha256"], "verdict": result["leanVerdict"]["status"]}
        for arm in ARMS:
            key = build, arm
            trace_digest = launch["arms"][arm]["files"]["frontend-request"]
            measurements[key], token_ids[key] = measure_arm(scope / arm, offers, result["arms"][arm], trace_digest)

    before, after = (allocations[build] for build in ("baseline", "candidate"))
    if (not str(before.get("slurmJobId")).isdigit()
            or before.keys() != after.keys()
            or any(before[key] != after[key] for key in before if key != "coreSha256")):
        raise ValueError("hardware or runtime settings changed between builds")

    arms = {}
    for arm in ARMS:
        incumbent, candidate = (token_ids[build, arm] for build in ("baseline", "candidate"))
        matched = incumbent.keys() & candidate.keys()
        arms[arm] = {build: measurements[build, arm] for build in ("baseline", "candidate")}
        arms[arm].update(matchedCompleted=len(matched), tokenDifferences=sum(incumbent[name] != candidate[name] for name in matched),
                         differentCompletionStatus=len(incumbent.keys() ^ candidate.keys()))

    limits = gate["candidateP95AbsoluteErrorMs"]
    full_join = gate["minimumJoinedFraction"] * len(offers)

    def passes(arm: str, route: str) -> bool:
        pair = arms[arm]
        baseline = pair["baseline"]["routes"].get(route, {})
        candidate = pair["candidate"]["routes"].get(route, {})
        if (min(baseline.get("joinedRequests", 0), candidate.get("joinedRequests", 0)) < full_join
                or pair["tokenDifferences"] or pair["differentCompletionStatus"]):
            return False
        if itl_gate is None:
            reproduced = (baseline["medianClientMinusTraceMs"] > gate["minimumIncumbentRemoteMedianGapMs"]
                          if route == "remotePrefill" else baseline["p95AbsoluteErrorMs"] <= limits)
            return reproduced and candidate["p95AbsoluteErrorMs"] <= limits
        if (max(baseline["p95AbsoluteErrorMs"], candidate["p95AbsoluteErrorMs"]) > limits
                or min(baseline["itlJoinedRequests"], candidate["itlJoinedRequests"]) < full_join):
            return False
        itl_limit = itl_gate["p95AbsoluteErrorMs"]
        reproduced = (-baseline["medianClientMinusTraceItlMs"] >= itl_gate["minimumIncumbentRemoteMedianExcessMs"]
                      if route == "remotePrefill" else baseline["p95AbsoluteItlErrorMs"] <= itl_limit)
        return reproduced and candidate["p95AbsoluteItlErrorMs"] <= itl_limit

    primary = passes("baseline", "aggregate") and passes("routerOnly", "remotePrefill")
    secondary = passes("engineOnly", "aggregate") and passes("joint", "remotePrefill")
    receipt = {"schemaVersion": 1, "kind": "gb300-loaded-itl-pair" if itl_gate else "gb300-loaded-ttft-pair",
               "slurmJobId": before["slurmJobId"], **({"itlGate": itl_gate} if itl_gate else {}),
               "planSha256": plan_digest, "nativeCoreSha256": builds, "buildOrder": order,
               "nativeReceiptSha256": sha256(builds_raw), "gate": gate, "primaryPassed": primary,
               "secondaryPassed": secondary, "offersPerArm": len(offers), "arms": arms, "lean": lean}
    (output / "results.json").write_bytes(json_bytes(receipt))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    receipt = check_loaded_pair(args.directory, args.output, args.checker.resolve(strict=True))
    print(json.dumps({key: receipt[key] for key in ("slurmJobId", "primaryPassed", "secondaryPassed")}))


if __name__ == "__main__":
    main()
