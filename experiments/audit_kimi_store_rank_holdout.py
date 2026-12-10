"""Check which Kimi prefill ranks can move the archived p90 in both windows."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from dynosim.capture import json_bytes
from .audit_glm_c640 import check
from .audit_kimi_prefill_stage_budget import BURST_START_MS, REFERENCE, observed_rows
from .check_glm_pair_witness import LEAN


COMMAND = "check-kimi-store-rank-holdout"
CAPS_MS = [5000, 8940, None]
REFERENCE_CEILING = REFERENCE.with_name("kimi-mooncake-stage-ceiling.json")


def credit(row, cap):
    if not row["storeReuse"]:
        return 0
    budget = row["beforeFirstScheduleMs"]
    return budget if cap is None else min(budget, cap)


def ordered_ranks(counts):
    return sorted(counts, key=lambda rank: (-counts[rank], rank))


def minimum_ranks(counts, needed):
    if needed == 0:
        return []
    ranks = []
    total = 0
    for rank in ordered_ranks(counts):
        ranks.append(rank)
        total += counts[rank]
        if total >= needed:
            return ranks
    return None


@dataclass(frozen=True)
class Window:
    rows: list
    index: int
    observed: int
    target: int
    required: int

    @classmethod
    def from_offers(cls, rows):
        if not rows:
            raise ValueError("the archive must populate both windows")
        index = (90 * len(rows) + 99) // 100 - 1
        observed = sorted(row["prefillMs"] for row in rows)[index]
        target = observed * 90 // 100
        required = index + 1 - sum(row["prefillMs"] <= target for row in rows)
        return cls(rows, index, observed, target, required)

    def crossings(self, cap):
        return Counter(row["rank"] for row in self.rows if
                       0 < row["prefillMs"] - self.target <= credit(row, cap))

    def replay(self, ranks, cap):
        return sorted(row["prefillMs"] - (credit(row, cap) if row["rank"] in ranks else 0)
                      for row in self.rows)[self.index]


def screen(discovery, held_out, cap):
    train_hits, held_hits = discovery.crossings(cap), held_out.crossings(cap)
    selected = minimum_ranks(train_hits, discovery.required)
    held_optimal = minimum_ranks(held_hits, held_out.required)
    return {"capMs": cap, "discoveryOffers": len(discovery.rows), "heldOutOffers": len(held_out.rows),
            "discoveryBaselineP90Ms": discovery.observed, "heldOutBaselineP90Ms": held_out.observed,
            "discoveryTargetMs": discovery.target, "heldOutTargetMs": held_out.target,
            "discoveryCrossingsNeeded": discovery.required, "heldOutCrossingsNeeded": held_out.required,
            "discoveryAllRankCrossings": sum(train_hits.values()), "heldOutAllRankCrossings": sum(held_hits.values()),
            "selectedRanks": selected,
            "discoverySelectedCrossings": None if selected is None else sum(train_hits[rank] for rank in selected),
            "heldOutSelectedCrossings": None if selected is None else sum(held_hits[rank] for rank in selected),
            "heldOutBestSameCountCrossings": None if selected is None else sum(
                held_hits[rank] for rank in ordered_ranks(held_hits)[:len(selected)]),
            "heldOutMinimumRanksWithHindsight": None if held_optimal is None else len(held_optimal),
            "discoverySelectedP90Ms": None if selected is None else discovery.replay(set(selected), cap),
            "heldOutSelectedP90Ms": None if selected is None else held_out.replay(set(selected), cap)}


def archived_rank_offers(trace):
    raw = trace.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != json.loads(REFERENCE.read_bytes())["sourceSha256"]:
        raise ValueError("expected the pinned GB300 Kimi prefill archive")
    records = observed_rows(raw, end_ms=BURST_START_MS + 120000)
    offers = [{"offerId": int(row["id"]), "arrivalMs": row["arrivalMs"] - BURST_START_MS,
               "rank": row["recordedRank"], "beforeFirstScheduleMs": row["beforeFirstSchedule"],
               "prefillMs": row["prefillMs"], "storeReuse": row["storeReuse"]} for row in records]
    return digest, offers


def audit(trace, lean):
    digest, offers = archived_rank_offers(trace)
    discovery, held_out = (Window.from_offers([row for row in offers if start <= row["arrivalMs"] < end])
                           for start, end in ((0, 20000), (20000, 120000)))
    previous = json.loads(REFERENCE_CEILING.read_bytes())
    for window, expected in zip((discovery, held_out), previous["windows"][:2], strict=True):
        if (len(window.rows), window.observed, window.target, window.required) != (
                expected["observedRequests"], expected["observedPrefillP90Ms"],
                expected["targetPrefillP90Ms"], expected["crossingsNeeded"]):
            raise ValueError("rank selection changed the archived offer population or cutoff")
    expected = [screen(discovery, held_out, cap) for cap in CAPS_MS]
    witness = {"schemaVersion": 1, "kind": "kimi-store-rank-holdout", "sourceSha256": digest,
               "offers": offers, "capsMs": CAPS_MS}
    verdict = check(lean, witness, "accepted", command=COMMAND)
    if verdict["details"]["scenarios"] != expected:
        raise ValueError("Lean and the independent rank selection or held-out replay disagree")
    controls = {}
    for name, altered in (
        ("rank_outside_archive", [dict(offers[0], rank=32), *offers[1:]]),
        ("duplicate_offer", [*offers, offers[0]]),
        ("pre_schedule_wait_exceeds_observed", [dict(offers[0], beforeFirstScheduleMs=offers[0]["prefillMs"] + 1), *offers[1:]]),
    ):
        controls[name] = check(lean, {**witness, "offers": altered}, "rejected", command=COMMAND)["reason"]
    return {"schemaVersion": 1, "kind": "kimi-store-rank-holdout", "sourceSha256": digest,
            "scope": "Archived GB300 Kimi prefill. Rank selection uses only 0–20 s. The next 100 s retain those ranks. Credits are capped pre-schedule waits for store-reuse requests at fixed placement.",
            "targetReductionPct": 10, "discoveryWindowSeconds": [0, 20], "heldOutWindowSeconds": [20, 120],
            "leanVerdict": verdict, "negativeControls": controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(audit(args.trace, args.lean)))


if __name__ == "__main__":
    main()
