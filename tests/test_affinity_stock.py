import json
import unittest
from copy import deepcopy

from dynosim.capture import json_bytes
from experiments.check_affinity_stock import (
    ROOT,
    STOCK_MARKER,
    marked_rows,
    screen_native,
)


def rank18_replay_inputs(case, *, one_ns_cost=False, wrong_http_id=False):
    cohort = deepcopy(case["cohort"])
    row = cohort["observations"][0]
    if row["offerId"] != "turn-20":
        raise ValueError("the archived native fixture changed")
    row["offerId"] = "turn-18"
    row["nativeQueue"]["booking"]["offerId"] = "turn-18"
    cohort["observations"] = [row]
    cohort["kind"] = "affinity-tail-screen"
    if one_ns_cost:
        row["decision"]["minSavingsNs"] = 0
        row["homeCost"].update(lowerNs=613_080, upperNs=613_080)
        row["peerCost"].update(lowerNs=613_079, upperNs=613_079)

    request_id = row["nativeQueue"]["booking"]["serverRequestId"]
    ledger = {"kind": "affinity-stock-client-ledger", "schemaVersion": 1, "offers": [
        {"offerId": offer["offerId"], "serverRequestId":
         request_id if offer["offerId"] == "turn-18" else f"fixture-{offer['offerId']}"}
        for offer in cohort["offers"]
    ]}

    def stock_sample(server_request_id):
        sample = {"kind": "retained-stock-observation", "schemaVersion": 1,
                  "requestId": server_request_id, "routeAttempt": 0,
                  "promptTokens": row["promptTokens"], "status": "cache_pair_sampled",
                  "blockSize": 16, "equalWarmPrefix": True, "observationNs": row["lookupStartedNs"]}
        for role, target in (("home", "preferred"), ("peer", "alternative")):
            placement = row["decision"][target]
            load = row[f"{role}Load"]
            sample[role] = {"worker_id": placement["worker"], "dp_rank": placement["rank"]}
            sample[f"{role}Load"] = {"activeRequests": load["activeRequests"],
                                      "activePrefillTokens": load["prefillTokens"],
                                      "activeDecodeBlocks": load["decodeBlocks"]}
            sample[f"{role}Cache"] = {"load": sample[f"{role}Load"], "deviceBlocks": 2,
                                       "rankCacheVersion": row[f"{role}CacheVersion"],
                                       "workerCacheVersion": 1}
        return sample

    rows = []
    for offer_id in ("turn-18", "turn-19", "turn-20"):
        mapped_id = next(item["serverRequestId"] for item in ledger["offers"]
                         if item["offerId"] == offer_id)
        rows.append(stock_sample(mapped_id))
    router_log = "".join(STOCK_MARKER + json.dumps(item, separators=(",", ":")) + "\n"
                         for item in rows).encode()
    if wrong_http_id:
        row["nativeQueue"]["booking"]["serverRequestId"] = "wrong-http-request-id"
    replay = {"kind": "affinity-native-route-replays", "schemaVersion": 1,
              "observations": [row]}
    return json_bytes(cohort), json_bytes(ledger), router_log, json_bytes(replay)


class StockObserverLogTest(unittest.TestCase):
    def test_reads_dynamo_flat_json_and_readable_log_messages(self):
        row = {"requestId": "test", "status": "home_idle"}
        message = STOCK_MARKER + json.dumps(row)
        flat = json.dumps({"target": "dyno_lean::affinity_stock", "message": message})
        readable = "\x1b[34mDEBUG\x1b[0m dyno_lean::affinity_stock: " + message
        unrelated = json.dumps({"message": {"example": message}})
        log = "\n".join((flat, readable, unrelated)).encode()
        self.assertEqual(list(marked_rows(log, STOCK_MARKER)), [row, row])

    def test_native_tail_cli_keeps_rank_18_and_joins_its_http_id(self):
        source = json.loads((ROOT / "experiments/results/deepseek-affinity-native-tail-qualification.json").read_text())
        checker = ROOT / ".lake/build/bin/dyno-lean"

        def run(case, **kwargs):
            return screen_native(checker, *rank18_replay_inputs(case, **kwargs))

        for case, expected_headroom, expected_aa in zip(source["warmCases"], (34_060, 33_313), (17_030, 16_656), strict=True):
            with self.subTest(expected_headroom=expected_headroom):
                ranked = sorted(case["cohort"]["stock"], key=lambda item: (
                    item["firstTokenNs"] - item["scheduledNs"], item["offerId"]))
                self.assertEqual(len(ranked), 20)
                self.assertEqual(ranked[17]["offerId"], "turn-18")
                result = run(case)
                details = result["tailVerdict"]["details"]
                self.assertEqual(result["kind"], "deepseek-affinity-native-stock-tail-screen")
                self.assertEqual(result["missingRouteObservations"], 0)
                self.assertEqual(details["offered"], 20)
                self.assertEqual(details["frozenTailOfferIds"], ["turn-20", "turn-19"])
                self.assertEqual(details["reasonCounts"].get("eligible"), 1)
                self.assertIsNone(details["reasonCounts"].get("outside_frozen_tail"))
                self.assertEqual(details["stockP90Ns"] - details["optimisticP90Ns"], expected_headroom)
                self.assertEqual(details["stockAaMovementNs"], expected_aa)
                self.assertTrue(details["optimisticHeadroomExceedsAa"])
                with self.assertRaisesRegex(ValueError, "does not join a client offer"):
                    run(case, wrong_http_id=True)

    def test_rank_18_one_ns_net_savings_control_fails_aa_threshold(self):
        source = json.loads((ROOT / "experiments/results/deepseek-affinity-native-tail-qualification.json").read_text())
        checker = ROOT / ".lake/build/bin/dyno-lean"
        measured = screen_native(checker, *rank18_replay_inputs(source["warmCases"][0], one_ns_cost=True))
        details = measured["tailVerdict"]["details"]
        self.assertEqual(details["reasonCounts"].get("eligible"), 1)
        self.assertEqual(details["stockP90Ns"] - details["optimisticP90Ns"], 1)
        self.assertEqual(details["stockAaMovementNs"], 17_030)
        self.assertFalse(details["optimisticHeadroomExceedsAa"])
