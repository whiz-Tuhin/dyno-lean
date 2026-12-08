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

    def test_short_load_physical_route_and_observed_vetoes(self):
        from experiments.check_conditional_routes import guarded_branch
        from itertools import product

        for length, candidate, prefill, decode in product(
            (64, 127, 128, 256), (False, True), ("None", "Some(false)", "Some(true)"),
            ("None", "Some(false)", "Some(true)"),
        ):
            local = length < 128 and (not candidate or prefill == "Some(true)") and decode == "Some(false)"
            snapshot = {"prompt_tokens": str(length), "prefill_chosen_worker_busy": prefill,
                        "decode_chosen_worker_busy": decode, "decode_busy_threshold": "Some(0.25)",
                        "bypass": str(local).lower()}
            guarded_branch(length, "bypass" if local else "remote", candidate, snapshot)
            with self.assertRaises(ValueError):
                guarded_branch(length, "remote" if local else "bypass", candidate, snapshot)
        guarded_branch(64, "remote", False, None)
        with self.assertRaises(ValueError):
            guarded_branch(128, "bypass", True, None)

    def test_guarded_holdout_requires_short_specific_separation_and_an_independent_tray(self):
        from experiments.check_conditional_length_holdout import combined, routes_diverged
        from experiments.gb300_handoff_metrics import CONDITIONAL_ORDERS, SHORT_LOAD_DECISION_LOG, SHORT_LOAD_EXPERIMENT
        cells = [[{"tokens": "64", "offers": 4, "static": "local", "load": "remote"}]] * 2
        census = {"guardedRoutes": {"shortLocal": 356, "shortRemote": 4, "longRemote": 360}}
        row = {"order": CONDITIONAL_ORDERS[0], "experiment": SHORT_LOAD_EXPERIMENT, "slurmJobId": "1",
               "sourceBuildReceiptSha256": "checked", "allocatedGpuUuids": ["a","b","c","d"], "qualityClear": True,
               "routeQualificationErrors": {}, "signedAa": 1, "signedContrasts": [2,3], "routeCells": cells,
               "conditionalDecisionLog": SHORT_LOAD_DECISION_LOG, "shortLocalToObservedIdlePrefill": [3, 2],
               "routes": {f"comparison/{arm}": census for arm in ("routerOnly", "joint")}}
        self.assertTrue(routes_diverged(row))
        self.assertFalse(routes_diverged({**row, "conditionalDecisionLog": None}))
        self.assertFalse(routes_diverged({**row, "shortLocalToObservedIdlePrefill": [3, 0]}))
        self.assertFalse(routes_diverged({**row, "shortLocalToObservedIdlePrefill": []}))
        self.assertFalse(routes_diverged({**row, "routes": {}}))
        self.assertFalse(routes_diverged({**row, "routeCells": [[{**cells[0][0], "tokens": "256"}]] * 2}))
        reverse = {**row, "order": CONDITIONAL_ORDERS[1], "slurmJobId": "2"}
        with self.assertRaises(ValueError):
            combined(row, reverse)
        self.assertTrue(combined(row, {**reverse, "allocatedGpuUuids": ["e","f","g","h"]})["loadAboveAaInBothOrders"])
