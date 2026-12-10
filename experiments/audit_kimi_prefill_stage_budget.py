"""Bound direct reductions in observed Kimi prefill intervals at the archived burst."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import check
from .audit_kimi_cold_prefill import BURST_END_MS, BURST_START_MS, milliseconds
from .check_glm_pair_witness import LEAN


REFERENCE = Path(__file__).with_name("results") / "kimi-k31-gb300-cold-prefill-replay.json"
BASIS_POINTS = 10_000
MS_IN_NS = 1_000_000


def observed_rows(raw, start_ms=BURST_START_MS, end_ms=BURST_END_MS):
    rows = []
    for index, row in enumerate(csv.DictReader(StringIO(raw.decode("utf-8")))):
        arrival, scheduled, finished = (milliseconds(row[name]) for name in ("a", "s", "f"))
        if not start_ms <= arrival < end_ms:
            continue
        prompt, local, external, uncached = (int(row[name]) for name in ("np", "local", "ext", "unc"))
        if not arrival <= scheduled <= finished or finished == arrival:
            raise ValueError("the Kimi trace contains invalid prefill stage ordering")
        if min(local, external, uncached) < 0 or prompt <= 0 or local + external + uncached != prompt:
            raise ValueError("the Kimi trace does not partition prompt tokens into cache tiers")
        rows.append({"id": str(index), "recordedRank": int(row["dp"]), "arrivalMs": arrival, "prefillMs": finished - arrival,
                     "beforeFirstSchedule": scheduled - arrival, "afterFirstSchedule": finished - scheduled,
                     "cold": uncached == prompt, "storeReuse": external > 0})
    return rows


def qualified_fraction(rows, budgets, percentile_rank, target_ms):
    needed = percentile_rank - sum(row["prefillMs"] <= target_ms for row in rows)
    # Compute the exact share each otherwise-late offer would need, then take the
    # corresponding order statistic. Lean replays the boundary and its predecessor.
    shares = []
    for row, budget in zip(rows, budgets, strict=True):
        gap = row["prefillMs"] - target_ms
        if 0 < gap <= budget:
            shares.append((gap * BASIS_POINTS + budget - 1) // budget)
    return sorted(shares)[needed - 1] if len(shares) >= needed else None


def replay(rows, budgets, fraction, target_ms, percentile_rank, lean):
    savings = [budget * fraction // BASIS_POINTS for budget in budgets]
    values = [row["prefillMs"] - delta for row, delta in zip(rows, savings, strict=True)]
    independent = sorted(values)[percentile_rank - 1]
    # The first slot in the existing two-stage checker represents the Kimi
    # interval under test. There is no second adjustment in these scenarios.
    payload = {"schemaVersion": 1, "kind": "serving-stage-advance", "targetNs": target_ms * MS_IN_NS,
               "prefillCapsNs": [max(1, max(savings) * MS_IN_NS)], "decodeCapsNs": [0], "offers": [
                   {"offerId": row["id"], "clientTtftNs": row["prefillMs"] * MS_IN_NS,
                    "prefillBudgetNs": delta * MS_IN_NS, "decodeBudgetNs": 0}
                   for row, delta in zip(rows, savings, strict=True)]}
    verdict = check(lean, payload, "accepted", command="check-serving-stage-advance")
    case, = verdict["details"]["screen"]["decodeCases"]
    result, = case["prefillAfterDecode"]["caps"]
    if result["optimisticP90Ns"] != independent * MS_IN_NS or result["additionalCrossings"] != sum(
        revised <= target_ms < row["prefillMs"] for row, revised in zip(rows, values, strict=True)
    ):
        raise ValueError("Lean and independent per-request Kimi latency arithmetic differ")
    return {"fractionBasisPoints": fraction, "projectedP90Ms": independent,
            "additionalCrossings": result["additionalCrossings"]}


def audit(path, lean):
    reference = json.loads(REFERENCE.read_bytes())
    raw = path.read_bytes()
    digest = sha256(raw)
    if digest != reference["sourceSha256"]:
        raise ValueError("expected the pinned Kimi prefill CSV")
    rows = observed_rows(raw)
    percentile_rank = (90 * len(rows) + 99) // 100
    baseline = sorted(row["prefillMs"] for row in rows)[percentile_rank - 1]
    if (len(rows), baseline * MS_IN_NS) != (reference["prefillReplaySummary"]["offers"],
                                                 reference["prefillReplaySummary"]["observedPrefillP90Ns"]):
        raise ValueError("the stage replay must preserve the archived burst and its p90")
    scenarios = []
    for cohort in ("all", "cold", "warm"):
        for interval in ("beforeFirstSchedule", "afterFirstSchedule"):
            budgets = [row[interval] if cohort == "all" or row["cold"] == (cohort == "cold") else 0 for row in rows]
            targets = []
            for reduction in (10, 20):
                target_ms = baseline * (100 - reduction) // 100
                minimum = qualified_fraction(rows, budgets, percentile_rank, target_ms)
                percentages = {2500, 5000, 10000}
                if minimum is not None:
                    percentages.update((minimum, minimum - 1))
                cells = [replay(rows, budgets, part, target_ms, percentile_rank, lean) for part in sorted(percentages)]
                attainable = [cell["fractionBasisPoints"] for cell in cells if cell["projectedP90Ms"] <= target_ms]
                if min(attainable, default=None) != minimum:
                    raise ValueError("the threshold is outside the Lean-checked Kimi replay boundary")
                targets.append({"requestedP90ReductionPct": reduction, "targetMs": target_ms,
                                "minimumFractionBasisPoints": minimum, "checkedFractions": cells})
            scenarios.append({"cohort": cohort, "interval": interval, "targets": targets})
    return {"schemaVersion": 1, "kind": "kimi-prefill-stage-budget-replay", "sourceSha256": digest,
            "scope": "Observed Kimi burst, with one prefill interval shortened at a time and arrivals and other work held fixed",
            "burstOffers": len(rows), "baselineP90Ms": baseline, "scenarios": scenarios}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(audit(args.input, args.lean)))


if __name__ == "__main__":
    main()
