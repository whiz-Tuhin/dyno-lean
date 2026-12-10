"""Screen a decode-only handoff optimization against both archived Kimi AgentX runs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256 as digest_bytes
from .audit_glm_c640 import check, sha256
from .audit_kimi_agentx_frontend import frontend_rows, nearest_p90, paired_offers, profile_rows
from .audit_kimi_agentx_worker_otel import REFERENCE, one, read_trace, worker_spans
from .check_glm_pair_witness import LEAN


OTEL_REFERENCE = REFERENCE.with_name("kimi-agentx-worker-prefill-otel.json")


def decode_dispatch_floors(otel, profiles, frontend):
    floors = {}
    for group in worker_spans(otel, "decode").values():
        http = one(group, "http")
        request = http.get("x_request_id")
        if request not in frontend or request in floors:
            raise ValueError("decode trace did not name one original frontend offer")
        received, _, prefill_done, selected, _, completed = frontend[request]
        worker = completed.fields["decode_worker_id"]
        _, spans = read_trace(group, profiles, worker, "decode")
        route, = [span for span in group["route"] if str(span.get("worker_id")) == worker]
        handler, admission, operation, dispatch, response = (
            spans[key] for key in ("handler", "admission", "operation", "dispatch", "response"))
        if (http.get("request_id") != received.fields["dynamo.request.id"]
                or not http.start <= received.ns <= prefill_done.ns <= route.start <= selected.ns <= route.end <= http.end
                or not handler["startNs"] <= admission["startNs"] <= admission["endNs"] <= operation["startNs"]
                <= dispatch["startNs"] <= dispatch["endNs"] <= response["startNs"] <= response["endNs"]
                <= operation["endNs"] <= handler["endNs"]):
            raise ValueError("frontend route or decode worker dispatch is out of causal order")
        # The decode handler is a child of the frontend route, so these
        # two durations cannot overlap. The route starts before selection.
        # Measure each duration entirely on its owning host's clock.
        elapsed_before_route = route.start - received.ns
        worker_before_dispatch = dispatch["endNs"] - handler["startNs"]
        floors[request] = elapsed_before_route, worker_before_dispatch
    if floors.keys() != profiles.keys():
        raise ValueError("decode trace did not cover the archived warmup and measured offers")
    return floors


def replay(offers, budgets, target, lean):
    artifact = {"schemaVersion": 1, "kind": "serving-stage-advance", "targetNs": target,
                "prefillCapsNs": [1], "decodeCapsNs": [max(1, max(budgets))],
                "offers": [{"offerId": row["offerId"], "clientTtftNs": row["frontendTtftNs"],
                            "prefillBudgetNs": 0, "decodeBudgetNs": budget}
                           for row, budget in zip(offers, budgets, strict=True)]}
    verdict = check(lean, artifact, "accepted", command="check-serving-stage-advance")["details"]["screen"]
    case, = verdict["decodeCases"]
    baseline = [row["frontendTtftNs"] for row in offers]
    updated = [ttft - budget for ttft, budget in zip(baseline, budgets, strict=True)]
    at_target = sum(ttft <= target for ttft in baseline)
    if (verdict["baselineP90Ns"] != nearest_p90(baseline) or verdict["offers"] != len(offers)
            or case["decodeOnlyP90Ns"] != nearest_p90(updated)
            or case["additionalDecodeOnlyCrossings"] != sum(ttft <= target for ttft in updated) - at_target):
        raise ValueError("Lean and the per-offer p90 replay disagree")
    return {"optimisticP90Ns": case["decodeOnlyP90Ns"], "additionalCrossings": case["additionalDecodeOnlyCrossings"],
            "leanInputSha256": digest_bytes(json_bytes(artifact))}


def cohort_screen(offers, floors, decode_workers, target, required, lean, *, reuse_only):
    def budget(row, tail_ns):
        if reuse_only and not row["clientCacheReadTokens"]:
            return 0
        before_route, dispatch = floors[row["offerId"]]
        return max(0, row["frontendTtftNs"] - before_route - dispatch - tail_ns)

    ceiling = replay(offers, [budget(row, 0) for row in offers], target, lean)
    result = {"eraseEverythingAfterDecodeDispatch": ceiling,
              "additionalCrossingsThatCanBeLost": max(0, ceiling["additionalCrossings"] - required)}
    if ceiling["additionalCrossings"] >= required:
        possible = [row for row in offers
                    if row["frontendTtftNs"] > target and row["frontendTtftNs"] - budget(row, 0) <= target]
        if len(possible) != ceiling["additionalCrossings"]:
            raise ValueError("retained work thresholds disagree with the number of crossings")
        slack = sorted((target - sum(floors[row["offerId"]]) for row in possible), reverse=True)
        cutoff_ns = slack[required - 1]
        last = replay(offers, [budget(row, cutoff_ns) for row in offers], target, lean)
        first_miss = replay(offers, [budget(row, cutoff_ns + 1) for row in offers], target, lean)
        if not last["optimisticP90Ns"] <= target < first_miss["optimisticP90Ns"]:
            raise ValueError("uniform retained-work threshold does not bracket the target")
        result["firstUniformTailThatMissesNs"] = cutoff_ns + 1
        result["lastPassingUniformTail"] = last
        result["firstMissingUniformTail"] = first_miss
        required_advances = sorted(row["frontendTtftNs"] - target for row in possible)
        cap = required_advances[required - 1]
        at_cap = replay(offers, [min(budget(row, 0), cap) for row in offers], target, lean)
        below = replay(offers, [min(budget(row, 0), cap - 1) for row in offers], target, lean)
        if not at_cap["optimisticP90Ns"] <= target < below["optimisticP90Ns"]:
            raise ValueError("minimum per-offer savings cap does not bracket the target")
        result["minimumSavingsCapNs"] = cap
        result["atMinimumSavingsCap"] = at_cap
        result["belowMinimumSavingsCap"] = below
        ranked_workers = Counter(decode_workers[row["offerId"]] for row in possible).most_common()
        selected_workers, crossings = set(), 0
        for worker, count in ranked_workers:
            if crossings + count >= required:
                break
            selected_workers.add(worker)
            crossings += count
        restricted = replay(offers, [budget(row, 0) if decode_workers[row["offerId"]] in selected_workers else 0
                                     for row in offers], target, lean)
        if restricted["additionalCrossings"] != crossings or restricted["optimisticP90Ns"] <= target:
            raise ValueError("the best placement on one fewer worker did not reproduce its expected ceiling")
        result["decodeWorkersNeededWithZeroTail"] = len(selected_workers) + 1
        result["bestOneFewerWorker"] = restricted
    return result


def audit(archive, lean):
    reference = json.loads(REFERENCE.read_bytes())
    otel_points = json.loads(OTEL_REFERENCE.read_bytes())["points"]
    points = []
    for decode, ref, otel_ref in zip((3, 5), reference["points"], otel_points, strict=True):
        client, = archive.glob(f"agentic*_d{decode}x8_conc56_*/conc_56/aiperf_artifacts")
        run, = archive.glob(f"multinode*_d{decode}x8_conc56_*/x")
        log, = run.glob("*frontend*.out")
        profile, summary, otel = client / "profile_export.jsonl", client / "profile_export_aiperf.json", run / "otel/traces.jsonl"
        sources = {"clientRecordsSha256": sha256(profile), "clientSummarySha256": sha256(summary),
                   "frontendLogSha256": sha256(log), "otelSha256": sha256(otel)}
        if (any(sources[key] != ref["sources"][key] for key in ("clientRecordsSha256", "clientSummarySha256", "frontendLogSha256"))
                or sources["otelSha256"] != otel_ref["otelSha256"] or ref["slurmJobId"] != otel_ref["slurmJobId"]):
            raise ValueError("expected the sealed archive for this c56 point")
        profiles, counts = profile_rows(profile, json.loads(summary.read_bytes()))
        frontend = frontend_rows(log)
        offers = paired_offers(profiles, frontend)
        workers = {request: events[-1].fields["decode_worker_id"] for request, events in frontend.items()}
        if len(set(workers.values())) != decode:
            raise ValueError("archive did not use the expected number of decode workers")
        floors = decode_dispatch_floors(otel, profiles, frontend)
        baseline = nearest_p90(row["frontendTtftNs"] for row in offers)
        target = baseline * 9 // 10
        full = ref["windows"]["fullRun"]
        required = full["fixedOfferStageCeilings"]["afterPrefillResultNs"]["targetCrossingsRequired"]
        if ((baseline, target, len(offers)) != (full["frontendTtftP90Ns"], full["target10PctNs"], full["offers"])
                or any(sum(floors[row["offerId"]]) > row["frontendTtftNs"] for row in offers)):
            raise ValueError("the two clocks' nonoverlapping durations do not fit the original frontend boundary")
        # Check that the new causal cut cannot grant more credit than the old cut.
        cohorts = {name: cohort_screen(offers, floors, workers, target, required, lean, reuse_only=reuse)
                   for name, reuse in (("allOffers", False), ("reportedReuse", True))}
        for row in offers:
            prefill_result = row["frontendTtftNs"] - row["afterPrefillResultNs"]
            if sum(floors[row["offerId"]]) < prefill_result:
                raise ValueError("decode dispatch cannot precede prefill result")
        points.append({"slurmJobId": ref["slurmJobId"], "layout": ref["layout"], "timedOffers": len(offers),
                       "warmupOffers": counts["warmup"], "sources": sources,
                       "frontendTtftP90Ns": baseline, "targetNs": target, "crossingsNeeded": required,
                       "decodeHandlerToDispatchP90Ns": nearest_p90(floors[row["offerId"]][1] for row in offers),
                       "cohorts": cohorts})
    return {"schemaVersion": 1, "kind": "kimi-agentx-archived-decode-ceiling", "sourceWorkflowRun": reference["sourceWorkflowRun"],
            "scope": "Fixed-arrival upper bounds using archived frontend route start and decode worker dispatch",
            "points": points}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(audit(args.archive, args.lean)))
