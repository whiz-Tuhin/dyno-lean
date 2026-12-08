import unittest
from collections import Counter

from experiments.prepare_conditional_length_holdout import shuffled_offers


class ConditionalHoldoutTest(unittest.TestCase):
    def test_blocked_shuffle_keeps_slots_and_references_and_breaks_alternation(self):
        offers = [{"id": f"offer-{i}", "arrivalUs": i * 14_000, "prompt": [i] * (64 if i % 2 else 256),
                   "expectedTokenSha256": f"{i:064x}", "outputTokens": 8} for i in range(720)]
        shuffled = shuffled_offers(offers)
        self.assertEqual(shuffled_offers(offers), shuffled)
        self.assertEqual([row["arrivalUs"] for row in shuffled], [row["arrivalUs"] for row in offers])
        by_id = {row["id"]: row for row in offers}
        for row in shuffled:
            self.assertEqual({**row, "arrivalUs": by_id[row["id"]]["arrivalUs"]}, by_id[row["id"]])
        for start in range(0, 720, 8):
            self.assertEqual(Counter(len(r["prompt"]) for r in shuffled[start:start+8]), {64: 4, 256: 4})
        transitions = Counter((len(a["prompt"]), len(b["prompt"])) for a, b in zip(shuffled, shuffled[1:]))
        self.assertEqual(len(transitions), 4)
        self.assertGreater(min(transitions.values()), 100)

    def test_both_orders_must_strictly_exceed_observed_same_policy_drift(self):
        from experiments.check_conditional_length_holdout import combined
        from experiments.gb300_handoff_metrics import CONDITIONAL_ORDERS
        cells = [[{"static": "remote", "load": "local"}], [{"static": "local", "load": "remote"}]]
        first = {"order": CONDITIONAL_ORDERS[0], "slurmJobId": "1", "sourceBuildReceiptSha256": "same",
                 "qualityClear": True, "routeQualificationErrors": {}, "signedAa": -6, "signedContrasts": [8, 9], "routeCells": cells}
        second = {**first, "order": CONDITIONAL_ORDERS[1], "slurmJobId": "2", "signedAa": 7}
        self.assertTrue(combined(first, second)["loadAboveAaInBothOrders"])
        self.assertFalse(combined(first, {**second, "signedContrasts": [7, 22]})["loadAboveAaInBothOrders"])
        self.assertFalse(combined({**first, "qualityClear": False}, second)["loadAboveAaInBothOrders"])
