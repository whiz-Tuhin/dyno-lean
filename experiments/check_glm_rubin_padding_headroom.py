"""Separate direct pad removal from downstream timing in the verified Rubin crossover."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from dynosim.capture import json_bytes
from .audit_glm_c640 import check
from .check_glm_first_token_tap import percentiles
from .check_glm_pair_witness import LEAN
from .check_glm_prefill_trace import read_events
from .glm_rubin_model_token_smoke import TRACE_FILES
from .glm_rubin_padding_trace import checked_intake_windows, forward_witness, verify_padding_elision


def release_windows(events, capture, arm, lean):
    intervals, start, last_import = checked_intake_windows(events, capture, arm["blocks"])
    stages = {row["offerId"]: row for block in arm["blocks"]
              for row in block["leanVerdict"]["details"]["beforePostIntervalsNs"]}
    posts, windows = {}, []
    for interval in intervals:
        offer = interval["offerId"]
        row = stages[offer]
        admitted = interval["activatedNs"] + row["activationToAdmission"]
        released = admitted + row["admissionToRelease"]
        posts[offer] = released + row["releaseToPeerOpen"] + row["peerOpenToPost"]
        windows.append({**interval, "receivedNs": admitted, "activatedNs": released})
    witness = forward_witness(events, windows, start, last_import)
    result = check(lean, witness, ("accepted", "rejected"), command="check-glm-adp-padding")
    if result["status"] != "accepted":
        raise ValueError("the admission-to-release forward join did not verify")
    by_offer = {row["offerId"]: {"admissionToReleaseNs": row["receiveToActivationNs"],
                               "overlapWithRealWorkForwardNs": row["anyForwardOverlapNs"] - row["paddingOnlyOverlapNs"]}
                for row in result["details"]["offers"]}
    return by_offer, posts


def pad_budget(arm):
    return sum(max(rank["forward"]["passEndedNs"] for rank in vote["ranks"])
               - min(rank["timeNs"] for rank in vote["ranks"]) for vote in arm["votes"])


def analyze(directory, archived_receipt, lean):
    raw = archived_receipt.read_bytes()
    receipt = json.loads(raw)
    native = json.loads((directory / "capture.json").read_bytes())
    replayed = verify_padding_elision(directory, native["sidecarBinarySha256"], lean)
    if receipt.get("status") != "qualified_diagnostic_gain" or any(receipt[key] != value for key, value in replayed.items()):
        raise ValueError("the raw capture does not reproduce the verified padding crossover")
    capture = native["arms"]["paddingElisionArms"]
    events = list(read_events((directory / TRACE_FILES[1],)))
    stock_windows, stock_posts = release_windows(events, capture["stock"], receipt["arms"]["stock"], lean)
    skip_windows, _ = release_windows(events, capture["skip"], receipt["arms"]["skip"], lean)
    result = []
    for index, pair in enumerate(receipt["pairs"]):
        if pair["load"] != "burst":
            continue
        stock_offers, skip_offers = (capture[arm]["blocks"][index]["offers"] for arm in ("stock", "skip"))
        first_post = min(stock_offers, key=lambda row: stock_posts[row["requestId"]])["requestId"]
        offers = []
        for baseline, candidate in zip(stock_offers, skip_offers, strict=True):
            if baseline["bodySha256"] != candidate["bodySha256"]:
                raise ValueError("a matched burst offer changed its serialized request")
            base_id, candidate_id = baseline["requestId"], candidate["requestId"]
            offers.append({"stockOfferId": base_id, "skipOfferId": candidate_id, "stockFirstPost": base_id == first_post,
                           "stockTtftNs": baseline["firstContentNs"] - baseline["sendNs"],
                           "skipTtftNs": candidate["firstContentNs"] - candidate["sendNs"],
                           "stock": stock_windows[base_id], "skip": skip_windows[candidate_id]})
        budget = pad_budget(pair["stock"])
        observed = pair["skip"]["firstTokenP90Ns"]
        witness = {"schemaVersion": 1, "kind": "serving-advance-screen", "targetNs": observed, "capsNs": [budget],
                   "offers": [{"clientTtftNs": row["stockTtftNs"], "joinedCohortBudgetNs": budget,
                               "captureWindowBudgetNs": budget} for row in offers]}
        screen = check(lean, witness, "accepted", command="check-serving-advance-screen")["details"]["screen"]
        if screen["baselineP90Ns"] != pair["stock"]["firstTokenP90Ns"] or percentiles(
                [row["skipTtftNs"] for row in offers])["p90Ns"] != observed:
            raise ValueError("request data and paired p90s disagree")
        direct = screen["selectedCommonCaptureWindow"]["caps"][0]["optimisticP90Ns"]
        result.append({"block": index, "removedAllPaddingVoteToEndNs": budget, "stockP90Ns": screen["baselineP90Ns"],
                       "observedSkipP90Ns": observed, "directDeletionP90Ns": direct,
                       "remainingGapToObservedNs": direct - observed, "offers": offers, "leanScreen": screen})
    return {"schemaVersion": 1, "kind": "glm-rubin-padding-headroom", "status": "checked_archive",
            "slurmJobId": receipt["slurmJobId"], "sourceReceiptSha256": sha256(raw).hexdigest(),
            "scope": "Paired burst timing on two decode ranks, with only observed padding vote-to-end intervals removed in the replay",
            "bursts": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--archived-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(analyze(args.capture, args.archived_receipt, args.lean)))
