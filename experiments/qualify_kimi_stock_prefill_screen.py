"""Exercise the sealed stock-prefill screen through its native result hook and collector."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes
from .check_glm_pair_witness import LEAN
from .check_prefill_reuse_shadow import ROUTER_MARKER, check
from .qualify_kimi_store_destination import exercise, pool_methods
from .qualify_kimi_store_load_timing import SCOPE
from .stage_kimi_prefill_reuse import BLOCK_POOL, stage
from . import vllm_prefill_reuse_shadow as shadow


KIND = "kimi-stock-prefill-screen-fixture"
CASES = (("retained", 0, 210), ("warm_burst", 1_000_000, 150),
         ("one_reference_released", 20_000_000, 610), ("held_fast", 21_000_000, 180))


def qualify(source, checker):
    with TemporaryDirectory(prefix="kimi-stock-prefill-") as work:
        root = Path(work)
        observed = root / "overlay"
        manifest = stage(source, observed, destination=True, prefill_window=True)
        stock, pinned = (pool_methods(path / BLOCK_POOL) for path in (source, observed))
        captures, workers, routes, frontend = [], [], [], []
        for name, _, completed in CASES:
            _, baseline = exercise(stock, source, name, False, completion_ns=completed)
            logs, candidate = exercise(pinned, observed, name, True, completion_ns=completed)
            if candidate != baseline:
                raise ValueError(f"native result publication changed for {name}")
            captures.extend(event for event in logs if event.startswith((shadow.MARKER, shadow.PREFILL_RESULT_MARKER)))
            workers.extend(event for event in logs if event.startswith(shadow.STORE_LOAD_MARKER))
            routes.append(ROUTER_MARKER + json.dumps({"schemaVersion": 1, "requestId": name, "workerId": 1,
                "dpRank": 0, "promptTokens": 32, "evidence": {"stage": "route", "routerSelectedTokens": 0,
                                                            "routerBestTokens": 0}}))
            frontend.append(json.dumps({"event_type": "request_end", "request": {"request_id": name,
                "x_request_id": name, "input_tokens": 32, "output_tokens": 2, "prefill_time_ms": 99999,
                "worker": {"prefill_worker_id": 1, "prefill_dp_rank": 0}}}))
        _, old_result = exercise(stock, source, "stale", False, completion_ns=210, stale_result=True)
        stale, stale_outcome = exercise(pinned, observed, "stale", True, completion_ns=210, stale_result=True)
        if stale_outcome != old_result or any(line.startswith(shadow.PREFILL_RESULT_MARKER) for line in stale):
            raise ValueError("a stale native output supplied a prefill completion")

        def put(name, content):
            path = root / name
            path.write_bytes(("\n".join(content) + "\n").encode() if isinstance(content, list) else json_bytes(content))
            return path

        plan = put("plan.json", {"schemaVersion": 1, "kind": "codesign-http-plan", "gpuCount": 1,
            "windowUs": 120_000_000, "prefillScreenBurstStartUs": 0, "ttftUs": 10, "meanItlUs": 10,
            "responseUs": 100, "concurrency": 1, "model": "scripted-kimi", "routerBaseline": "r0",
            "routerCandidate": "r1", "engineBaseline": "e0", "engineCandidate": "e1",
            "requests": [{"id": name, "arrivalUs": us, "prompt": [1] * 32, "outputTokens": 2} for name, us, _ in CASES]})
        trace = put("frontend.jsonl", frontend)
        router = put("router.log", routes)
        placement = put("placement.json", {"schemaVersion": 1, "kind": "prefill-reuse-shadow-topology",
            "ranks": [{"scope": SCOPE, "engineDpRank": 0, "workerId": 1, "dpRank": 0}]})
        topology = put("store-ranks.json", {"schemaVersion": 1, "kind": "kimi-store-load-topology", "groups": [{
            "scope": SCOPE, "engineDpRank": 0, "workers": [{"ppRank": 0, "pcpRank": 0, "tpRank": 0}]}]})
        worker_log = put("worker.log", workers)

        def collect(engine, logs=(worker_log,)):
            return check(plan, trace, router, [engine], placement, len(CASES), checker,
                         require_stage_timing=True, store_worker_topology=topology,
                         store_worker_logs=logs, screen_stock_prefill=True)

        engine = put("native.log", captures)
        receipt = collect(engine)
        verdict = receipt["leanVerdict"]
        if verdict["reason"] != "prefill_stock_screen_checked":
            raise ValueError("the sealed stock screen did not complete")
        screen = verdict["details"]["stockPrefillScreen"]
        burst, held = screen["discovery"], screen["heldOut"]
        expected = {"discovery": (200, 180, 190, 150), "heldOut": (600, 540, 590, 550)}
        for label, observed_window in screen.items():
            if (observed_window["offers"], observed_window["completeOffers"], observed_window["qualifiedReadOffers"],
                    observed_window["crossingsNeeded"]) != (2, 2, 2, 1):
                raise ValueError(f"{label} lost an offer or the qualified read census")
            actual = (observed_window["observedP90Ns"], observed_window["targetP90Ns"],
                      observed_window["readService"]["optimisticP90Ns"],
                      observed_window["wholePendingInterval"]["optimisticP90Ns"])
            if actual != expected[label] or observed_window["readService"]["decision"] != "even_optimistic_ceiling_misses_target":
                raise ValueError(f"{label} did not reproduce the direct time budget")
        if (burst["wholePendingInterval"]["decision"], held["wholePendingInterval"]["decision"]) != (
                "headroom_unresolved", "even_optimistic_ceiling_misses_target"):
            raise ValueError("the holdout decision does not agree with the fixed offers")

        first_end = next(i for i, entry in enumerate(captures) if entry.startswith(shadow.PREFILL_RESULT_MARKER))
        missing = put("incomplete.log", captures[:first_end] + captures[first_end + 1:])
        incomplete = collect(missing)["leanVerdict"]
        missing_endpoint = incomplete["details"]["stockPrefillScreen"]["discovery"]
        fallback = collect(engine, logs=())["leanVerdict"]["details"]["stockPrefillScreen"]["discovery"]
        if (incomplete["status"] != "inconclusive"
                or missing_endpoint != {"offers": 2, "completeOffers": 1, "decision": "inconclusive_missing_native_endpoints"}
                or fallback["qualifiedReadOffers"] != 0 or fallback["readService"] != fallback["wholePendingInterval"]):
            raise ValueError("incomplete evidence incorrectly ruled out the mechanism")
        altered = list(captures)
        event = json.loads(altered[first_end].removeprefix(shadow.PREFILL_RESULT_MARKER))
        event["attemptId"] = "wrong-attempt"
        altered[first_end] = shadow.PREFILL_RESULT_MARKER + json.dumps(event)
        try:
            collect(put("wrong-attempt.log", altered))
        except ValueError as error:
            if "does not join" not in str(error):
                raise
        else:
            raise ValueError("a different native attempt supplied the prefill endpoint")

    return {"schemaVersion": 1, "kind": KIND, "manifest": manifest, "matchedNativeOutcomes": True,
            "scope": "Pinned native completion hook and sealed synthetic stock offers with scripted clocks",
            "receipt": receipt, "missingEndpoint": missing_endpoint, "missingRankUsesPendingCeiling": True,
            "wrongAttemptRejected": True, "staleResultWithheld": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))


if __name__ == "__main__":
    main()
