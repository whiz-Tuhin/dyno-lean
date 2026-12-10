"""Check direct KV wait in the frozen Kimi cohort and in scripted clock cases."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from dynosim.capture import json_bytes
from .audit_glm_c640 import check
from .audit_kimi_store_rank_holdout import Window, archived_rank_offers
from .check_glm_pair_witness import LEAN


KIND = "kimi-store-exposed-wait"
COMMAND = "check-" + KIND
NS_PER_MS = 1_000_000
WINDOWS = {"discovery": (0, 20_000), "heldOut": (20_000, 120_000)}
ARCHIVED_CONTROL = Path(__file__).parent / "results/kimi-store-rank-holdout.json"


def payload(digest, rows):
    return {"schemaVersion": 1, "kind": KIND, "sourceSha256": digest, "offers": rows}


def check_archive(digest, offers, lean):
    # This CSV has neither native attempt identifiers nor independently timed gates.
    data = payload(digest, [{"offer": offer, "attempt": None, "witness": None} for offer in offers])
    verdict = check(lean, data, "accepted", command=COMMAND)
    prior = json.loads(ARCHIVED_CONTROL.read_bytes())
    if prior["sourceSha256"] != digest:
        raise ValueError("the store wait and rank analyses must use the same source")
    all_wait = next(s for s in prior["leanVerdict"]["details"]["scenarios"] if s["capMs"] is None)
    for name, (start, end) in WINDOWS.items():
        window = Window.from_offers([row for row in offers if start <= row["arrivalMs"] < end])
        ceiling_crossings = sum(window.crossings(None).values())
        if ceiling_crossings != all_wait[name + "AllRankCrossings"]:
            raise ValueError("full optimistic credit changed the earlier cohort")
        expected = {
            "offers": len(window.rows), "storeReuseOffers": sum(row["storeReuse"] for row in window.rows),
            "witnessedOffers": 0, "baselineP90Ms": window.observed, "targetP90Ms": window.target,
            "conservativeP90Ms": window.observed, "optimisticP90Ms": window.replay(set(range(32)), None),
            "crossingsNeeded": window.required, "conservativeCrossings": 0,
            "optimisticCrossings": ceiling_crossings, "decision": "unresolved",
        }
        if verdict["details"][name] != expected:
            raise ValueError(f"Lean and the independent archive replay disagree in {name}")
    return verdict


def marker(low_ns, high_ns=None):
    return {"clock": "fixture-host-boot-time-namespace-monotonic", "lowNs": low_ns,
            "highNs": low_ns if high_ns is None else high_ns}


def fixture_row(index, arrival_ms):
    attempt = {"requestId": f"request-{index}", "attemptId": "winner", "workerId": "prefill-1", "rank": 1}
    lease = {"lookupId": f"lookup-{index}", "leaseId": f"slot-{index}", "cacheVersion": "epoch-7"}
    return {
        "offer": {"offerId": index, "arrivalMs": arrival_ms, "rank": 1, "storeReuse": True,
                  "beforeFirstScheduleMs": 40, "prefillMs": 100},
        "attempt": attempt,
        "witness": {
            "enqueue": marker(0), "firstSchedule": marker(40 * NS_PER_MS),
            "store": {"attempt": dict(attempt), "lease": dict(lease), "acquired": marker(0),
                      "submitted": marker(4 * NS_PER_MS), "ready": marker(30 * NS_PER_MS),
                      "knownValidThrough": marker(60 * NS_PER_MS)},
            "withoutKV": {"attempt": dict(attempt), "eligibility": marker(9 * NS_PER_MS),
                          "workerAvailable": marker(10 * NS_PER_MS)},
            "firstDependentIssue": {"attempt": dict(attempt), "lease": dict(lease), "issue": marker(50 * NS_PER_MS)},
        },
    }


def fixture_input(rows):
    return payload(sha256(json_bytes(rows)).hexdigest(), rows)


def check_fixtures(lean):
    base = [fixture_row(0, 0), fixture_row(1, 20_000)]
    cases = {}
    for name, unchanged_ready, fetch_ready, conservative_p90, optimistic_p90, decision in (
        ("exposed", marker(10 * NS_PER_MS), marker(30 * NS_PER_MS),
         80, 80, "observed_bound_clears_target"),
        ("hidden_by_worker", marker(35 * NS_PER_MS), marker(30 * NS_PER_MS),
         100, 100, "even_optimistic_ceiling_misses_target"),
        ("uncertain_order", marker(13 * NS_PER_MS, 16 * NS_PER_MS), marker(20 * NS_PER_MS, 27 * NS_PER_MS),
         96, 86, "unresolved"),
        ("outward_rounding", marker(10 * NS_PER_MS), marker(19_600_000, 20_100_000),
         91, 89, "unresolved"),
        ("missing_capture", None, None, 100, 60, "unresolved"),
    ):
        rows = deepcopy(base)
        for row in rows:
            if unchanged_ready is None:
                row["witness"] = None
            else:
                row["witness"]["withoutKV"]["workerAvailable"] = unchanged_ready
                row["witness"]["store"]["ready"] = fetch_ready
        data = fixture_input(rows)
        verdict = check(lean, data, "accepted", command=COMMAND)
        for window in verdict["details"].values():
            if (window["conservativeP90Ms"], window["optimisticP90Ms"], window["decision"]) != (
                    conservative_p90, optimistic_p90, decision):
                raise ValueError(f"Lean exposed wait does not match fixture {name}")
        cases[name] = {"input": data, "leanVerdict": verdict}
    controls = {}
    for name, path, value in (
        ("unrelated_clock", ("witness", "store", "ready", "clock"), "other-host"),
        ("stale_lease_version", ("witness", "firstDependentIssue", "lease", "cacheVersion"), "epoch-6"),
        ("lease_expires_before_gpu", ("witness", "store", "knownValidThrough"), marker(48 * NS_PER_MS)),
        ("different_scheduler_attempt", ("witness", "withoutKV", "attempt", "attemptId"), "retry"),
        ("wrong_gpu_rank", ("witness", "firstDependentIssue", "attempt", "rank"), 0),
        ("ready_after_schedule", ("witness", "store", "ready"), marker(41 * NS_PER_MS)),
        ("native_interval_outside_offer", ("offer", "beforeFirstScheduleMs"), 20),
        ("witness_without_store_reuse", ("offer", "storeReuse"), False),
    ):
        rows = deepcopy(base)
        target = rows[0]
        for field in path[:-1]:
            target = target[field]
        target[path[-1]] = value
        data = fixture_input(rows)
        verdict = check(lean, data, "rejected", command=COMMAND)
        controls[name] = verdict["reason"]
    return cases, controls


def audit(trace, lean):
    digest, offers = archived_rank_offers(trace)
    archive = check_archive(digest, offers, lean)
    fixtures, controls = check_fixtures(lean)
    return {"schemaVersion": 1, "kind": KIND, "sourceSha256": digest,
            "scope": "Counterfactual direct wait at fixed placement. The GB300 archive lacks native dependency timestamps.",
            "windowsMs": WINDOWS, "archiveLeanVerdict": archive, "scriptedClockFixtures": fixtures,
            "negativeControls": controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(audit(args.trace, args.lean)))


if __name__ == "__main__":
    main()
