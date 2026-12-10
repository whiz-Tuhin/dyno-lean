"""Rehearse the stock GLM transfer replay with one simulated offer in the measured client ledger."""

import argparse
import json
from pathlib import Path

from dynosim.capture import json_bytes
from . import audit_glm_c640 as audit
from .check_glm_pair_witness import LEAN
from .glm_c640_tail_coverage import P90_TARGET_NS

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "results/glm-c640-prefill-attribution-qualification.json"
MILLISECOND = 1_000_000


def simulated_ranks(schedule_ms, *, single_descriptor=False):
    # Each peer has 8 ms of distinct observed outstanding time. Two handles overlap on peer one.
    def transfer(before, after, done, size):
        return {"bytes": size, "submitBeforeNs": before * MILLISECOND, "submitAfterNs": after * MILLISECOND,
                "terminalObservedNs": done * MILLISECOND}

    first_peer = ([transfer(12, 13, 20, 4096)] if single_descriptor else
                  [transfer(12, 13, 19, 2048), transfer(14, 15, 20, 2048)])
    return [{"rank": rank, "monotonicClock": "fixture-host/fixture-boot/time:[42]",
             "queuedNs": 5 * MILLISECOND, "dequeuedNs": 7 * MILLISECOND,
             "slotReadyNs": 12 * MILLISECOND, "readFinishedNs": 32 * MILLISECOND, "publishedNs": 33 * MILLISECOND,
             "leaseDeadlineNs": 100 * MILLISECOND,
             "polledNs": 35 * MILLISECOND, "scheduledNs": schedule_ms * MILLISECOND, "forwardNs": 42 * MILLISECOND,
             "peerReads": {"localPeer": 0, "bytes": 8192, "groups": [
                 {"peer": 1, "tier": "gpu", "bytes": 4096, "startNs": 12 * MILLISECOND, "endNs": 20 * MILLISECOND,
                  "observedTransfers": [window.copy() for window in first_peer], "nextPairEligible": single_descriptor},
                 {"peer": 2, "tier": "gpu", "bytes": 4096, "startNs": 20 * MILLISECOND, "endNs": 32 * MILLISECOND,
                  "observedTransfers": [transfer(22, 23, 30, 4096)], "nextPairEligible": False}]},
             "gpuIssue": {"markerPushedNs": 44 * MILLISECOND, "profiler": {
                 "markerStartNs": 1000 * MILLISECOND, "markerEndNs": 1010 * MILLISECOND,
                 "apiStartNs": 1001 * MILLISECOND, "apiEndNs": 1004 * MILLISECOND,
                 "kernelStartNs": 1005 * MILLISECOND, "kernelEndNs": 1012 * MILLISECOND,
                 "graphLaunch": False, "kvReader": {"symbol": "fixture_reader"}, "sameStreamPredecessor": {
                     "startNs": 900 * MILLISECOND, "endNs": 978 * MILLISECOND}}}} for rank in range(4)]


def clock_controls(payload, selected, lean):
    def score():
        details = audit.check(lean, payload, "accepted")["details"]
        native = details["nativePrefill"]
        decision = details["peerOverlapP90Decision"]
        return {"sharedClockOffers": native["offersWithOneSharedRankClock"],
                "unboundClockOffers": native["offersWithUnboundRankClocks"],
                "offersWithReaderReplay": decision["coveredEligibleOffers"],
                "coveredP90Ns": decision["coveredConservativeP90Ns"],
                "hostPairEvidenceOffers": details["hostPeerOverlapCeiling"]["offersWithCompleteHostPairEvidence"]}

    ranks = simulated_ranks(20, single_descriptor=True)
    ranks[-1]["peerReads"]["groups"][0]["nextPairEligible"] = False
    ranks[-1]["peerReads"]["groups"][1].update(peer=1, tier="host")
    selected["prefillNative"] = ranks
    common_clock = score()
    shifted_rank = ranks[0]
    offset = 20 * MILLISECOND
    for key in shifted_rank:
        if key.endswith("Ns"):
            shifted_rank[key] += offset
    shifted_rank["gpuIssue"]["markerPushedNs"] += offset
    for group in shifted_rank["peerReads"]["groups"]:
        group["startNs"] += offset
        group["endNs"] += offset
        for window in group["observedTransfers"]:
            for key in window:
                if key.endswith("Ns"):
                    window[key] += offset
    aliased_clock = score()
    shifted_rank["monotonicClock"] = "fixture-host/fixture-boot/time:[43]"
    mixed_clock = score()
    del shifted_rank["monotonicClock"]
    missing_clock = score()
    cases = {"sameClockWithUnchangedLimitingRank": common_clock, "shiftMislabeledAsSameClock": aliased_clock,
             "shiftWithDifferentClock": mixed_clock, "shiftWithMissingClock": missing_clock}
    if (common_clock["coveredP90Ns"] != selected["clientTtftNs"]
            or aliased_clock["coveredP90Ns"] >= common_clock["coveredP90Ns"]
            or any(case["offersWithReaderReplay"] != 0 or case["unboundClockOffers"] != 1
                   or case["coveredP90Ns"] != common_clock["coveredP90Ns"]
                   for case in (mixed_clock, missing_clock))
            or any(case["hostPairEvidenceOffers"] != 1 for case in cases.values())):
        raise ValueError("the four-rank replay scored an unbound clock or lost a local transfer duration")
    return {"rankOffsetNs": offset, "cases": cases}


def qualify(archive, lean):
    reference = json.loads(REFERENCE.read_bytes())
    client, trace = archive / "client.zip", archive / "extracted/otel/traces.jsonl"
    digests = {"client": audit.sha256(client), "trace": audit.sha256(trace)}
    if any(value != reference["archivedInputSha256"][key] for key, value in digests.items()):
        raise ValueError("expected the pinned c640 client and OTel archive")
    outcomes, phases = audit.clients(client)
    worker_logs = sorted((archive / "extracted").glob("*_prefill_w*.out"))
    worker_zero, = (path for path in worker_logs if path.name.endswith("_prefill_w0.out"))
    workers = audit.prefill_logs(worker_zero, [path for path in worker_logs if path != worker_zero])
    endpoints = audit.prefill_endpoints(workers)
    traces, _ = audit.traces(trace, outcomes)
    coverage, _ = audit.correlate(traces, outcomes, endpoints)
    del traces
    if (len(outcomes), phases["warmup"], coverage.get("joined"), len(workers)) != (
            reference["archivedProfiledRequests"], 7085, reference["archiveAttemptBindings"], 4):
        raise ValueError("archived workload, placement or request counts drifted")

    baseline = reference["archiveFirstTokenP90Ns"]
    at_boundary = [row for row in outcomes.values() if row["clientTtftNs"] == baseline and row["stages"]
                   and (prompt := row["reportedPrompt"]) and prompt["tokens"] >= 65536
                   and prompt["cacheReadTokens"] * 2 >= prompt["tokens"]]
    selected, = at_boundary
    payload = {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": list(outcomes.values()),
               "p90TargetNs": P90_TARGET_NS, "hostPeerOverlapTargetNs": P90_TARGET_NS}
    cases = {}
    for key, schedule_ms, expected_ms, single_descriptor, with_lease in (
        ("kvLimited", 20, 8, True, True), ("fixedScheduleHolds", 38, 0, True, True),
        ("splitDescriptorRejectsPair", 20, 8, False, True), ("missingRankLease", 20, 8, True, False),
    ):
        ranks = simulated_ranks(schedule_ms, single_descriptor=single_descriptor)
        if not with_lease:
            del ranks[-1]["leaseDeadlineNs"]
        selected["prefillNative"] = ranks
        verdict = audit.check(lean, payload, "accepted")["details"]
        native = verdict["nativePrefill"]
        replay = native["nativeTransferDependencyReplay"]
        decision = verdict["peerOverlapP90Decision"]
        host = verdict["hostPeerOverlapCeiling"]
        advance, p90 = replay["advanceWithObservedScheduleFixedNs"]["p90Ns"], replay["p90WithObservedScheduleFixedNs"]
        if ((verdict["clientP90Ns"], verdict["profiledRequests"], native["offersWithoutAllFourRanks"],
             replay["offersWithCompleteFourRankTransferCoverage"], replay["offersWithAllFourStreamPredecessors"],
             replay["advanceOfLatestPollNs"]["p90Ns"], advance) !=
                (baseline, len(outcomes), len(outcomes) - 1, 1, 1, 8 * MILLISECOND, expected_ms * MILLISECOND)
                or p90 > baseline or (p90 == baseline) != (expected_ms == 0)
                or (replay["p90LowerWithFixedScheduleAndStreamNs"], replay["p90UpperWithFixedScheduleAndStreamNs"])
                != (p90, p90)
                or decision["classification"] != "unresolved_by_capture"
                or decision["coveredEligibleOffers"] != 1
                or decision["coveredOffersWithLeaseAndEligibility"] != int(with_lease)
                or (decision["coveredConservativeP90Ns"] == baseline) != (
                    expected_ms == 0 or not single_descriptor or not with_lease)
                or (decision["coveredOptimisticP90Ns"] == baseline) != (expected_ms == 0 or not single_descriptor)
                or host["offersWithCompleteHostPairEvidence"] != 1
                or host["additionalCrossingsWithObservedHostPairs"] != 0
                or host["classification"] != "target_remains_possible_under_host_ceiling"
                or decision["additionalCrossingsRequired"] != reference["profileTailCoverageAudit"]["additionalOffersRequired"]):
            raise ValueError(f"conditional replay misattributed {key}")
        cases[key] = {"scheduleNs": schedule_ms * MILLISECOND, "latestPollAdvanceNs": 8 * MILLISECOND,
                      "advanceWithFixedScheduleAndStreamNs": advance, "wholeWorkloadP90Ns": p90,
                      "firstPeerDescriptors": 1 if single_descriptor else 2,
                      "completeRankLeases": with_lease,
                      "candidateWholeWorkloadP90Ns": decision["coveredConservativeP90Ns"],
                      "peerOverlapP90Decision": decision, "hostPeerOverlapCeiling": host}
    return {"scope": "measured archived client and OTel timings with synthetic transfer, schedule, and stream events on one offer",
            "archivedJobId": reference["archivedJobId"], "archivedProfiledRequests": len(outcomes),
            "archivedWarmups": phases["warmup"], "archiveAttemptBindings": coverage["joined"],
            "selectedPrompt": selected["reportedPrompt"], "archivedFirstTokenP90Ns": baseline,
            "archivedInputSha256": digests, "checkedNativeGlmGpuCaptures": 0, "controls": cases,
            "clockControls": clock_controls(payload, selected, lean)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.archive, args.lean)))
