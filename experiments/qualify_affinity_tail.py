"""Exercise the DeepSeek stock-tail screening gate with controlled counterexamples."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256


MS = 1_000_000
HOME = {"worker": 7, "rank": 0, "generation": 11}
PEER = {"worker": 11, "rank": 0, "generation": 23}
BUSY = {"activeRequests": 18, "prefillTokens": 4096, "decodeBlocks": 2048}
IDLE = {"activeRequests": 0, "prefillTokens": 0, "decodeBlocks": 0}


def observed(offer_id, exposed_ms):
    request_key = 31 + int(offer_id.rsplit("-", 1)[-1])

    def cost(target, lower_ms, upper_ms):
        return {"target": target, "requestKey": request_key, "sampledNs": 25, "lowerNs": lower_ms * MS,
                "upperNs": upper_ms * MS, "residencyVerified": True}

    return {"offerId": offer_id, "returning": True, "promptTokens": 172_001,
            "homeCachedTokens": 171_008, "peerCachedTokens": 171_008,
            "decision": {"requestKey": request_key, "nowNs": 36, "maxAgeNs": 100, "minSavingsNs": 5 * MS,
                         "explicitlyPinned": False, "preferred": HOME, "alternative": PEER},
            "homeCost": cost(HOME, 73, 99), "peerCost": cost(PEER, 12, 25), "lookupStartedNs": 22,
            "homeLoad": BUSY, "peerLoad": IDLE, "homeCacheVersion": 38, "peerCacheVersion": 42,
            "fence": {"checkedNs": 59, "sameRouter": True, "bookingRequestKey": request_key, "bookingWorker": 11,
                      "bookingRank": 0, "bookingPresent": True, "homeLoad": BUSY, "peerActiveRequests": 1,
                      "homeCacheVersion": 38, "peerCacheVersion": 42},
            "exposedQueueNs": exposed_ms * MS}


def stock():
    offers = [{"offerId": f"turn-{i:02d}", "scheduledNs": 5 * i * MS} for i in range(1, 21)]
    first = [{**offer, "firstTokenNs": offer["scheduledNs"] + 10 * i * MS}
             for i, offer in enumerate(offers, 1)]
    repeat = [{**row, "firstTokenNs": row["firstTokenNs"] + 6 * MS} for row in first]
    return {"schemaVersion": 1, "kind": "affinity-tail-screen", "offers": offers,
            "stock": first, "repeatStock": repeat, "observations": []}


def check(checker, data, expected="accepted"):
    with TemporaryDirectory(prefix="dyno-affinity-tail-") as directory:
        path = Path(directory) / "cohort.json"
        raw = json_bytes(data)
        path.write_bytes(raw)
        result = subprocess.run([checker, "check-affinity-tail", path], capture_output=True, text=True, timeout=20)
    verdict = json.loads(result.stdout)
    if (result.returncode, verdict.get("status")) != ({"accepted": 0, "rejected": 1}[expected], expected):
        raise ValueError(f"expected {expected} from Lean: {verdict}")
    return {"inputSha256": sha256(raw), "verdict": verdict}


def qualify(checker):
    base = stock()
    sparse = check(checker, {**base, "observations": [observed("turn-20", 25), observed("turn-18", 130)]})
    dense = check(checker, {**base, "observations": [observed("turn-20", 60), observed("turn-19", 60)]})
    for cell, optimistic_ms, approved, eligible in [(sparse, 175, False, 1), (dense, 160, True, 2)]:
        details = cell["verdict"]["details"]
        if (details["stockP90Ns"], details["repeatStockP90Ns"], details["optimisticP90Ns"],
                details["optimisticHeadroomExceedsAa"], details["reasonCounts"]["eligible"],
                details["frozenTailOfferIds"]) != (180 * MS, 186 * MS, optimistic_ms * MS, approved, eligible,
                                                   ["turn-20", "turn-19"]):
            raise ValueError(f"incorrect whole-cohort headroom: {details!r}")
    censored = deepcopy(base)
    for row in censored["stock"][-3:]:
        row["firstTokenNs"] = None
    censored["observations"] = [observed("turn-20", 60), observed("turn-19", 60)]
    missing = check(checker, censored)
    missing_details = missing["verdict"]["details"]
    if missing_details["offered"] != 20 or missing_details["stockP90Ns"] is not None:
        raise ValueError("requests without first tokens were removed from the percentile")

    good = observed("turn-20", 60)
    controls = {
        "busyPeer": ({**good, "peerLoad": {**IDLE, "activeRequests": 1}}, "peer_busy"),
        "coldPeer": ({**good, "peerCachedTokens": 0}, "unequal_or_unverified_warm_cache"),
        "missingCost": ({**good, "peerCost": None}, "cost_guard_declined"),
        "unobservedFence": ({**good, "fence": None}, "missing_send_observation"),
        "latePeerBooking": ({**good, "fence": {**good["fence"], "peerActiveRequests": 2}}, "send_fence_declined"),
        "changedCache": ({**good, "fence": {**good["fence"], "peerCacheVersion": 43}}, "send_fence_declined"),
        "oldLookup": ({**good, "fence": {**good["fence"], "checkedNs": 123}}, "send_fence_declined"),
        "queueLargerThanTtft": ({**good, "exposedQueueNs": 201 * MS}, "unmeasured_or_zero_queue"),
    }
    checked_controls = {}
    for name, (record, reason) in controls.items():
        verdict = check(checker, {**base, "observations": [record]})["verdict"]["details"]
        if verdict["reasonCounts"].get(reason) != 1 or verdict["optimisticHeadroomNs"] != 0:
            raise ValueError(f"incorrect refusal for {name}: {verdict!r}")
        checked_controls[name] = reason
    for name, data in {"missingStockOffer": {**base, "repeatStock": base["repeatStock"][:-1]},
                       "duplicateObservation": {**base, "observations": [good, good]},
                       "reusedRequestAcrossOffers": {**base, "observations": [good, {**good, "offerId": "turn-19"}]}}.items():
        checked_controls[name] = check(checker, data, "rejected")["verdict"]["reason"]
    return {"singleEligibleMove": sparse, "twoEligibleMoves": dense, "missingFirstTokens": missing,
            "checkedControls": checked_controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifact = {"schemaVersion": 1, "kind": "deepseek-affinity-tail-qualification",
                "scope": "Controlled counterexamples. No c128 serving or candidate timings.",
                **qualify(args.checker.resolve())}
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")


if __name__ == "__main__":
    main()
