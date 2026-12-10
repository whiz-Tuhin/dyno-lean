"""Check what capped direct Mooncake savings could change in the Kimi prefill archive."""

import argparse
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import check
from .audit_kimi_cold_prefill import BURST_START_MS
from .audit_kimi_prefill_stage_budget import MS_IN_NS, REFERENCE, observed_rows
from .check_glm_pair_witness import LEAN


WINDOWS_SECONDS = ((0, 20), (20, 120), (120, 240), (240, 360), (360, 480), (480, 600))
FIXED_CAPS_MS = (2700, 3000, 5000)


def window(rows, start, end, lean):
    start_offset, end_offset = (BURST_START_MS + value * 1000 for value in (start, end))
    cohort = [row for row in rows if start_offset <= row["arrivalMs"] < end_offset]
    if not cohort:
        raise ValueError(f"no requests in archive window {start}–{end} s")
    rank = (90 * len(cohort) + 99) // 100
    baseline = sorted(row["prefillMs"] for row in cohort)[rank - 1]
    target = baseline * 90 // 100
    needed = rank - sum(row["prefillMs"] <= target for row in cohort)
    if needed <= 0:
        raise ValueError("expected a target below the observed p90")

    budgets = [row["beforeFirstSchedule"] if row["storeReuse"] else 0 for row in cohort]
    gaps = sorted(row["prefillMs"] - target for row, budget in zip(cohort, budgets, strict=True)
                  if 0 < row["prefillMs"] - target <= budget)
    minimum = gaps[needed - 1] if len(gaps) >= needed else None
    cap_set = {*FIXED_CAPS_MS, max(budgets)}
    if minimum is not None:
        cap_set.update((minimum - 1, minimum))
    cap_set.discard(0)  # The check already reports the baseline at a zero cap.
    caps = sorted(cap_set)
    payload = {
        "schemaVersion": 1, "kind": "serving-stage-advance", "targetNs": target * MS_IN_NS,
        "prefillCapsNs": [cap * MS_IN_NS for cap in caps], "decodeCapsNs": [0],
        "offers": [{"offerId": row["id"], "clientTtftNs": row["prefillMs"] * MS_IN_NS,
                    "prefillBudgetNs": budget * MS_IN_NS, "decodeBudgetNs": 0}
                   for row, budget in zip(cohort, budgets, strict=True)],
    }
    verdict = check(lean, payload, "accepted", command="check-serving-stage-advance")
    screen = verdict["details"]["screen"]
    stage, = screen["decodeCases"]
    cap_screen = stage["prefillAfterDecode"]
    if (screen["offers"] != len(cohort) or screen["baselineP90Ns"] != baseline * MS_IN_NS
            or screen["additionalCrossingsRequired"] != needed or cap_screen["maximumAdditionalCrossings"] != len(gaps)
            or cap_screen["minimumCapForTargetNs"] != (minimum * MS_IN_NS if minimum is not None else None)):
        raise ValueError("Lean and the independent Kimi target arithmetic disagree")

    sensitivities = []
    for cap, checked in zip(caps, cap_screen["caps"], strict=True):
        projected = [row["prefillMs"] - min(cap, budget) for row, budget in zip(cohort, budgets, strict=True)]
        p90 = sorted(projected)[rank - 1]
        crossings = sum(revised <= target < row["prefillMs"]
                        for row, revised in zip(cohort, projected, strict=True))
        if checked != {"capNs": cap * MS_IN_NS, "additionalCrossings": crossings, "optimisticP90Ns": p90 * MS_IN_NS}:
            raise ValueError(f"Lean and the independent replay disagree at {cap} ms")
        sensitivities.append({"capMs": cap, "additionalCrossings": crossings, "replayedP90Ms": p90})

    tiers = {"storeReuse": sum(row["storeReuse"] for row in cohort), "zeroReuse": sum(row["cold"] for row in cohort)}
    tiers["localReuseOnly"] = len(cohort) - sum(tiers.values())
    return {"windowSeconds": [start, end], "observedRequests": len(cohort), "cacheTiers": tiers,
            "observedPrefillP90Ms": baseline, "targetPrefillP90Ms": target, "crossingsNeeded": needed,
            "maximumStoreCrossings": len(gaps), "minimumUniformCapMs": minimum,
            "sensitivities": sensitivities, "leanVerdict": verdict}


def audit(trace, lean):
    raw = trace.read_bytes()
    digest = sha256(raw)
    expected = json.loads(REFERENCE.read_bytes())
    if digest != expected["sourceSha256"]:
        raise ValueError("expected the pinned GB300 Kimi prefill archive")
    rows = observed_rows(raw, end_ms=BURST_START_MS + WINDOWS_SECONDS[-1][1] * 1000)
    windows = [window(rows, start, end, lean) for start, end in WINDOWS_SECONDS]
    burst = windows[0]
    anchor = expected["prefillReplaySummary"]
    if (sum(row["observedRequests"] for row in windows) != len(rows)
            or burst["observedRequests"] != anchor["offers"]
            or burst["observedPrefillP90Ms"] * MS_IN_NS != anchor["observedPrefillP90Ns"]):
        raise ValueError("window partition or archived burst anchor differs")
    return {"schemaVersion": 1, "kind": "kimi-mooncake-stage-ceiling", "sourceSha256": digest,
            "scope": "Fixed-arrival direct pre-schedule reductions on external-cache reuse records from archived GB300 Kimi AgentX",
            "targetReductionPct": 10, "fixedCapsMs": FIXED_CAPS_MS, "windows": windows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(audit(args.trace, args.lean)))


if __name__ == "__main__":
    main()
