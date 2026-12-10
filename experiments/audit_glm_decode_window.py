"""Size a complete decode trace for the archived GLM c640 first-output target."""

import argparse
from bisect import bisect_left
from decimal import Decimal
import json
from pathlib import Path
from zipfile import ZipFile

from dynosim.capture import json_bytes, sha256
from . import audit_glm_c640 as audit
from .check_glm_pair_witness import LEAN
from .glm_c640_profile_window import NS
from .glm_c640_tail_coverage import P90_TARGET_NS, crossing_window


REFERENCE = Path(__file__).with_name("results") / "glm-c640-first-token-provenance.json"
DURATIONS = (60, 180, 240, 600, 900, 1200, 1800, 2700, 3600)


def decision_windows(candidates, measured, counts, durations):
    def best(seconds):
        return crossing_window(candidates, seconds * NS, measured, contain=True)

    def minimum(count):
        if count <= 0:
            return {"seconds": 0, "offers": 0, "startRelativeToMeasuredNs": None}
        possible = range(1, (measured[1] - measured[0]) // NS + 1)
        index = bisect_left(possible, count, key=lambda seconds: best(seconds)["offers"])
        if index == len(possible):
            return None
        seconds = possible[index]
        return {"seconds": seconds, **best(seconds), "previousSecondOffers": best(seconds - 1)["offers"]}

    return {"fixedDurations": [{"seconds": seconds, **best(seconds)} for seconds in durations
                               if seconds * NS <= measured[1] - measured[0]],
            "shortestWholeSecondWindows": {name: minimum(count) for name, count in counts.items()}}


def check_window(outcomes, candidates, measured_start, window, required, max_crossings, lean, lean_input=None):
    start = measured_start + window["startRelativeToMeasuredNs"]
    end = start + window["seconds"] * NS
    rows = []
    for key, row in outcomes.items():
        ttfo, spans = row["clientTtfoNs"], row["stages"]
        budget = spans["decodeGenerateNs"] if spans is not None else ttfo
        full = key in candidates and start <= candidates[key][0] and candidates[key][1] <= end
        rows.append({"clientTtftNs": ttfo, "joinedCohortBudgetNs": budget, "captureWindowBudgetNs": budget if full else 0})
    payload = {"schemaVersion": 1, "kind": "serving-advance-screen", "offers": rows, "targetNs": P90_TARGET_NS,
               "capsNs": [2 * NS, max(row["clientTtftNs"] for row in rows)]}
    verdict = audit.check(lean, payload, "accepted", command="check-serving-advance-screen")
    screen = verdict["details"]["screen"]
    if (screen["additionalCrossingsRequired"] != required
            or screen["joinedLongCacheRichCohort"]["maximumAdditionalCrossings"] != max_crossings
            or screen["selectedCommonCaptureWindow"]["maximumAdditionalCrossings"] != window["offers"]):
        raise ValueError("Lean and the archive disagree on the crossing counts")
    raw = json_bytes(payload)
    if lean_input is not None:
        lean_input.write_bytes(raw)
    return {**window, "leanInputSha256": sha256(raw), "leanVerdict": verdict}


def audit_window(archive, lean, lean_input=None):
    reference = json.loads(REFERENCE.read_bytes())["archive"]
    client = archive / "client.zip"
    trace = archive / "extracted" / "otel" / "traces.jsonl"
    digests = {key: audit.sha256(path) for key, path in (("client", client), ("trace", trace))}
    if any(reference["archiveInputSha256"][key] != digest for key, digest in digests.items()):
        raise ValueError("expected the pinned GLM c640 client and OTel archive")
    outcomes, phases = audit.clients(client, include_first_output=True)
    if (phases != reference["clientRecordsByPhase"] or any(
            row["clientTtfoNs"] != row["clientTtftNs"] for row in outcomes.values())):
        raise ValueError("expected the archived first-output and first-content time coincidence")
    with ZipFile(client) as stored:
        window = json.loads(stored.read(audit.PROFILE_WINDOW), parse_float=Decimal)
    measured = tuple(round(window[f"benchmark_{key}_time_unix"] * NS) for key in ("start", "end"))
    groups, _ = audit.traces(trace, outcomes)
    bindings = {}
    counts, _ = audit.correlate(groups, outcomes, {}, first_token_attempts=bindings)
    if len(bindings) != counts.get("joined") or len(bindings) != reference["independentlyBoundBackendAttempts"]:
        raise ValueError("the archived winning attempt ledger does not reconcile")
    candidates = {}
    for (trace_id, _), binding in bindings.items():
        offer = binding["offerId"]
        row = outcomes[offer]
        gap = row["clientTtfoNs"] - P90_TARGET_NS
        if 0 < gap <= row["stages"]["decodeGenerateNs"]:
            span, = groups[trace_id][("engine.generate", "decode")]
            if offer in candidates or span.span_id != binding["decodeSpanId"]:
                raise ValueError("more than one decode span can claim a crossing offer")
            candidates[offer] = (span.start, span.end, gap)
    del groups, bindings
    below = sum(row["clientTtfoNs"] <= P90_TARGET_NS for row in outcomes.values())
    required = (90 * len(outcomes) + 99) // 100 - below
    missing = sum(row["stages"] is None and row["clientTtfoNs"] > P90_TARGET_NS for row in outcomes.values())
    max_crossings = len(candidates) + missing
    # To exclude the change, enough eligible joined requests must independently fail to cross.
    # Unjoined misses retain their entire client interval in this optimistic bound.
    exclusions = max(0, max_crossings - required + 1)
    windows = decision_windows(list(candidates.values()), measured,
                               {"observeEnoughCandidatesToReach": required, "observeEnoughCandidatesToExclude": exclusions},
                               DURATIONS)
    selected = next(row for row in windows["fixedDurations"] if row["seconds"] == 240)
    checked = {"fourMinutes": check_window(outcomes, candidates, measured[0], selected, required, max_crossings, lean, lean_input)}
    for name, window in windows["shortestWholeSecondWindows"].items():
        if window and window["seconds"] > 0:
            checked[name] = check_window(outcomes, candidates, measured[0], window, required, max_crossings, lean)
    return {"schemaVersion": 1, "kind": "glm-c640-decode-window-audit", "archivedJobId": audit.JOB,
            "measurementScope": "Archived GB300 AgentX offers and complete decode spans, with fixed arrivals and other work",
            "targetFirstOutputNs": P90_TARGET_NS, "profiledOffers": len(outcomes), "warmupOffersExcluded": phases["warmup"],
            "requiredAdditionalCrossings": required, "joinedPotentialCrossings": len(candidates),
            "unjoinedDeadlineMissesGrantedToCeiling": missing, "joinedCandidatesToDisprove": exclusions,
            "joinedCohortBudgetScope": "Entire joined decode interval, or full first-output latency for unmatched offers",
            **windows, "checkedWindows": checked, "rawInputSha256": digests}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lean", default=LEAN, type=Path)
    parser.add_argument("--lean-input", type=Path)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(audit_window(args.archive, args.lean, args.lean_input)))
