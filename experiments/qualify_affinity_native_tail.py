"""Check native vLLM queue events in a controlled all-offer tail replay."""

import argparse
import gzip
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256

from .check_affinity_stock import ROOT, STOCK_MARKER, lean_check, screen_native
from .qualify_affinity_engine import check_engine
from .qualify_affinity_tail import observed


def queue_evidence(run, offer, request_key, *, cold_control=False):
    verdict = run["leanVerdict"]
    expected = (("rejected", "affinity_engine_peer_cache_cleared_while_router_still_matched") if cold_control
                else ("accepted", "affinity_engine_equivalent_prefix_reaches_selected_worker"))
    if (verdict["status"], verdict["reason"]) != expected:
        raise ValueError("Native routing and engine ancestry did not qualify")
    worker = run["handoff"]["worker"]
    parents = run["router"]["bookingAncestry"]["attempts"]
    parent = parents[-1]
    if (parent["offer"], parent["attempt"], parent["instanceId"], parent["rank"]) != (
            worker["offer"], worker["parentAttempt"], worker["instanceId"], worker["rank"]):
        raise ValueError("Native queue did not receive its last routing booking")
    enqueue, first_issue = run["engineEvents"]
    [reuse] = run["prefixLookups"]
    if reuse["cachedTokens"] != run["cachedOutputTokens"]:
        raise ValueError("Native prefix lookup and completion report different reuse")
    return {"booking": {"offerId": offer, "serverRequestId": parent["offer"], "requestKey": request_key,
                        "worker": parent["instanceId"], "rank": parent["rank"], "parentAttempt": parent["attempt"]},
            "enqueue": {**enqueue, "worker": parent["instanceId"]},
            "firstIssue": {**first_issue, "worker": parent["instanceId"]},
            "reuse": {**reuse, "worker": parent["instanceId"]}}


def cohort(gap, observation):
    offers = [{"offerId": f"turn-{i:02d}", "scheduledNs": 5_000_000 * i} for i in range(1, 21)]
    stock = [{**offer, "firstTokenNs": offer["scheduledNs"] + i * gap} for i, offer in enumerate(offers, 1)]
    repeat = [{**row, "firstTokenNs": row["firstTokenNs"] + gap // 2} for row in stock]
    return {"kind": "affinity-native-tail-screen", "schemaVersion": 1, "offers": offers,
            "stock": stock, "repeatStock": repeat, "observations": [observation]}


def wrapped(run, *, cold_control=False):
    row = observed("turn-20", 0)
    native = queue_evidence(run, row["offerId"], row["decision"]["requestKey"], cold_control=cold_control)
    home = native["booking"]["worker"]
    peer = home + 1
    preferred = {"worker": home, "rank": native["booking"]["rank"], "generation": 11}
    alternative = {**preferred, "worker": peer}
    # Keep the route eligibility and client cohort synthetic. The measured
    # local vLLM interval and its booking, cache lookup and issue are native.
    row.update(nativeQueue=native, promptTokens=len(run["handoff"]["prompt"]),
               homeCachedTokens=32, peerCachedTokens=32)
    row["decision"].update(preferred=preferred, alternative=alternative)
    row["homeCost"]["target"] = preferred
    row["peerCost"]["target"] = alternative
    row["fence"].update(bookingWorker=peer, bookingRank=alternative["rank"])
    return row


def stock_join(checker, packet, verdict):
    row, = packet["observations"]
    booking = row["nativeQueue"]["booking"]
    stock = {**packet, "kind": "affinity-tail-screen", "observations": []}
    client = {"kind": "affinity-stock-client-ledger", "schemaVersion": 1, "offers": [
        {"offerId": offer["offerId"], "serverRequestId": booking["serverRequestId"] if offer["offerId"] == row["offerId"]
         else f"fixture-{offer['offerId']}"} for offer in stock["offers"]]}
    sample = {"kind": "retained-stock-observation", "schemaVersion": 1, "requestId": booking["serverRequestId"],
              "routeAttempt": 0, "status": "cache_pair_sampled", "promptTokens": row["promptTokens"],
              "blockSize": 16, "equalWarmPrefix": True, "observationNs": row["lookupStartedNs"]}
    for role, target in (("home", "preferred"), ("peer", "alternative")):
        rank = row["decision"][target]
        load = row[f"{role}Load"]
        sample[role] = {"worker_id": rank["worker"], "dp_rank": rank["rank"]}
        sample[f"{role}Load"] = {"activeRequests": load["activeRequests"], "activePrefillTokens": load["prefillTokens"],
                                 "activeDecodeBlocks": load["decodeBlocks"]}
        sample[f"{role}Cache"] = {"load": sample[f"{role}Load"], "deviceBlocks": 2,
                                  "rankCacheVersion": row[f"{role}CacheVersion"], "workerCacheVersion": 1}
    log = (STOCK_MARKER + json.dumps(sample, separators=(",", ":")) + "\n").encode()
    replay = {"kind": "affinity-native-route-replays", "schemaVersion": 1, "observations": [row]}
    args = (checker, json_bytes(stock), json_bytes(client), log)
    joined = screen_native(*args, json_bytes(replay))
    if joined["tailVerdict"] != verdict:
        raise ValueError("The stock capture join changed the native tail verdict")
    for name, altered in (("wrongClientRequest", ("booking", "serverRequestId")),
                          ("changedOpeningCacheVersion", None)):
        wrong = deepcopy(replay)
        if altered:
            stage, field = altered
            wrong["observations"][0]["nativeQueue"][stage][field] = "another-http-request"
        else:
            wrong["observations"][0]["homeCacheVersion"] += 1
        try:
            screen_native(*args, json_bytes(wrong))
        except ValueError:
            continue
        raise ValueError(f"The collector accepted {name}")
    return {"qualified": True, "rejectedControls": ["wrongClientRequest", "changedOpeningCacheVersion"]}


def qualify(checker, native):
    if native.get("kind") != "affinity-engine-cache-clear-qualification":
        raise ValueError("Expected the pinned CPU cache-clear fixture result")
    warm = [run for run in native["runs"] if run["case"] == "applied-peer-clear"]
    cold = [run for run in native["runs"] if run["case"] == "withheld-peer-clear"]
    if len(warm) != 2 or len(cold) != 2:
        raise ValueError("Expected two independent warm and cold source cases")
    with TemporaryDirectory(prefix="dyno-affinity-native-tail-source-") as directory:
        path = Path(directory) / "engine.json"
        for run in native["runs"]:
            if check_engine(checker, path, run, kind="affinity-engine-cache-clear-delivery") != run["leanVerdict"]:
                raise ValueError("The upstream native cache-clear verdict changed")

    def check(value, verdict="accepted"):
        return lean_check(checker, "check-affinity-native-tail", value, verdict)

    good = []
    for run in warm:
        row = wrapped(run)
        events = row["nativeQueue"]
        duration = events["firstIssue"]["atNs"] - events["enqueue"]["atNs"]
        gap = duration // 4
        if gap < 2:
            raise ValueError("Native timestamps are too coarse for the controlled percentile test")
        packet = cohort(gap, row)
        verdict = check(packet)
        details = verdict["details"]
        if (details["reasonCounts"].get("eligible"), details["optimisticHeadroomNs"],
                details["optimisticHeadroomExceedsAa"]) != (1, gap, True):
            raise ValueError(f"Native interval did not produce the expected bounded adjustment: {details}")
        good.append({"nativeQueueNs": duration, "cohort": packet, "leanVerdict": verdict})

    control = good[0]["cohort"]
    changes = {
        "differentClockSamePid": ("firstIssue", "clockDomain", "other-clock"),
        "wrongParent": ("firstIssue", "parentAttempt", "another-booking"),
        "wrongEngineRequest": ("reuse", "engineRequestId", "another-engine-request"),
        "invalidReuse": ("reuse", "cachedTokens", 16),
        "wrongStockPlacement": ("booking", "worker", 1),
        "reuseAfterIssue": ("reuse", "atNs", control["observations"][0]["nativeQueue"]["firstIssue"]["atNs"] + 1),
    }
    negatives = {}
    for label, (stage, field, value) in changes.items():
        altered = deepcopy(control)
        altered["observations"][0]["nativeQueue"][stage][field] = value
        result = check(altered)["details"]
        if result["reasonCounts"].get("native_queue_evidence_does_not_join") != 1 or result["optimisticHeadroomNs"] != 0:
            raise ValueError(f"The {label} mismatch gained artificial p90 headroom")
        negatives[label] = "native_queue_evidence_does_not_join"

    no_events = deepcopy(control)
    no_events["observations"][0].update(nativeQueue=None, exposedQueueNs=good[0]["nativeQueueNs"])
    result = check(no_events)["details"]
    if result["reasonCounts"].get("missing_native_queue_evidence") != 1 or result["optimisticHeadroomNs"] != 0:
        raise ValueError("The native checker trusted a scalar duration without events")
    negatives["standaloneDuration"] = "missing_native_queue_evidence"

    oversized = deepcopy(control)
    issue = oversized["observations"][0]["nativeQueue"]["firstIssue"]
    issue["atNs"] += good[0]["nativeQueueNs"] * 20
    result = check(oversized)["details"]
    if result["reasonCounts"].get("unmeasured_or_zero_queue") != 1 or result["optimisticHeadroomNs"] != 0:
        raise ValueError("An engine interval longer than client TTFT was subtracted")
    negatives["longerThanClientTtft"] = "unmeasured_or_zero_queue"

    duplicated = deepcopy(control)
    another = deepcopy(duplicated["observations"][0])
    another.update(offerId="turn-19")
    another["decision"]["requestKey"] += 1
    duplicated["observations"].append(another)
    negatives["reusedEngineRequest"] = check(duplicated, "rejected")["reason"]
    cold_rows = []
    for run in cold:
        row = wrapped(run, cold_control=True)
        result = check(cohort(1000, row))["details"]
        if result["reasonCounts"].get("native_queue_evidence_does_not_join") != 1 or result["optimisticHeadroomNs"] != 0:
            raise ValueError("A cold native lookup was counted as the requested warm match")
        cold_rows.append({"engineCachedTokens": row["nativeQueue"]["reuse"]["cachedTokens"],
                          "reason": "native_queue_evidence_does_not_join"})
    return {"warmCases": good, "coldCases": cold_rows, "negativeControls": negatives,
            "stockJoin": stock_join(checker, control, good[0]["leanVerdict"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path, required=True)
    args = parser.parse_args()
    raw = args.native.read_bytes()
    archive = gzip.compress(raw, mtime=0)
    result = qualify(args.lean, json.loads(raw))
    summary = {"schemaVersion": 1, "kind": "deepseek-affinity-native-tail-qualification",
               "scope": "Native Dynamo TCP booking and vLLM CPU enqueue, reuse and first issue in a synthetic client cohort.",
               "sourceSha256": sha256(raw), "sourceArchiveSha256": sha256(archive), **result}
    args.source_archive.write_bytes(archive)
    args.output.write_bytes(json_bytes(summary))


if __name__ == "__main__":
    main()
