import json
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from experiments.collect_kvcr_loaded_restore import checked_serving, summarize
from experiments.collect_kvcr_output_isolation import contrasts
from experiments.collect_kvcr_output_isolation import (
    lean_check as check_output_isolation,
)
from experiments.collect_kvcr_promotion_trace import lean_check
from experiments.kvcr_g2_single_slot import CHECKER
from experiments.kvcr_loaded_restore import ARM_ORDER, G2_SLOTS, OFFERS, inputs
from experiments.kvcr_output_isolation import ARMS as OUTPUT_ARMS
from experiments.kvcr_output_isolation import COHORTS, setup_inputs
from experiments.kvcr_promotion_budget import bound_promotions


class LoadedRestoreTests(unittest.TestCase):
    def test_seeded_mix_fits_g2_and_replaces_the_gpu_cache(self):
        widths, seeds, churn, returning = inputs()
        self.assertEqual(Counter(widths), {256: 40, 768: 40, 1024: 40})
        self.assertEqual(len({tokens[0] for tokens in [*seeds, *churn]}), len(seeds) + len(churn))
        for width, seed, probe in zip(widths, seeds, returning, strict=True):
            self.assertEqual(seed[:width], probe[:width])
            self.assertNotEqual(seed[width:], probe[width:])
        self.assertEqual(sum(len(tokens) // 64 for tokens in [*seeds, *churn]), 1460)
        self.assertLess(1460, G2_SLOTS)
        self.assertGreater(sum(len(tokens) // 64 for tokens in churn), 128)

    def test_lean_scores_against_offer_time_including_dispatch_delay(self):
        rows = [{"ordinal": i, "dispatchDelayNs": 10_000_000,
                 "ttftNs": 90_000_000 + i % 2, "elapsedNs": 200_000_000, "completionTokens": 2}
                for i in range(OFFERS)]
        self.assertEqual(checked_serving(rows)["details"], {"offered": 120, "qualified": 60})

    def test_same_build_control_and_both_pair_orders(self):
        rounds = []
        for i, arm in enumerate(ARM_ORDER):
            rounds.append({"arm": arm, "quality": ["output"], "native": {
                "externalPromptTokens": 100 if arm == "control" else 50,
                "localRestoredBlocks": 10 if arm == "control" else 5,
                "promotionAllocationFailures": 0,
            }, "offerTtftP90Ms": 20 + i, "offerCompletionP90Ms": 30 + i,
                "goodputPerAllocatedGpuSecond": 8, "p90ByPrefixMs": dict.fromkeys(("256", "768", "1024"), 20)})
        result = summarize(rounds)
        self.assertEqual(result["sameBuildControl"]["ttftP90ChangeMs"], 1)
        self.assertEqual([p["ttftP90ChangeMs"] for p in result["pairs"]], [1, -1])
        self.assertTrue(result["readsReducedInBothPairs"])
        rounds[-1]["quality"] = ["different"]
        with self.assertRaisesRegex(ValueError, "Output token digests"):
            summarize(rounds)

    def test_promotion_trace_counts_repeated_key_and_rejects_wrong_owner(self):
        events = [{"event": "offer", "ordinal": i} for i in range(OFFERS)]
        first = {"ordinal": 7, "job": 11, "keys": ["ab"]}
        second = {**first, "job": 12}
        events.extend([
            {"event": "promotion", **first},
            {"event": "promotion-completion", **first},
            {"event": "promotion", **second},
            {"event": "promotion-completion", **second},
            {"event": "prepare-load", "ordinal": 7, "keys": ["ab"]},
            {"event": "batch", "scheduled": [[7, 64], [None, 1]]},
        ])
        details = lean_check(events)["details"]
        self.assertEqual(details["sameOfferRepeatedBlocks"], 1)
        self.assertEqual(details["distinctPreviouslyPromotedBlocksPreparedForLoad"], 1)
        events[-3]["ordinal"] = 5
        with self.assertRaisesRegex(ValueError, "kvcr_trace_promotion_owner_or_key"):
            lean_check(events)

    def test_retry_budget_matches_lean_with_independent_offers_and_keys(self):
        class Request:
            def __init__(self):
                self.state = {}

            def get_state(self, kind):
                return self.state.get(kind)

            def set_state(self, item):
                self.state[type(item)] = item

        class Manager:
            secondary_tiers = (SimpleNamespace(tier_type="kvcr"),)
            calls = 0

            def _initiate_promotion(self, tier_idx, key, context):
                self.calls += 1
                return self.capacity_available

        bound_promotions(Manager)
        manager = Manager()
        requests = [Request(), Request()]
        attempts = []
        for offer, key, capacity in ((0, "x", False), (0, "x", True), (0, "x", True),
                                     (0, "x", True), (0, "y", True), (1, "x", True), (0, "x", False)):
            manager.capacity_available = capacity
            before = manager.calls
            reserved = manager._initiate_promotion(0, key.encode(), requests[offer])
            attempts.append({"offer": offer, "key": key, "capacityAvailable": capacity,
                             "calledAllocator": manager.calls > before, "reserved": reserved})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proof.json"

            def check(expected_exit):
                path.write_text(json.dumps({"schemaVersion": 1, "attempts": attempts}))
                result = subprocess.run([CHECKER, "check-kvcr-promotion-budget", path], capture_output=True,
                                        check=False, timeout=10)
                self.assertEqual(result.returncode, expected_exit)
                return json.loads(result.stdout)

            self.assertEqual(check(0)["details"], {"limited": 2})
            attempts[3]["calledAllocator"] = True
            self.assertEqual(check(1)["reason"], "kvcr_budget_reservation_mismatch")

    def test_output_isolation_requires_realized_batches_in_both_repeats(self):
        widths, _, _ = setup_inputs()

        def cohort(arm, offers):
            width = widths[offers[0]]
            warm = arm.startswith("warm-")
            computed = 32 if warm else width + 32
            if arm.endswith("-pair"):
                batches = [[[i, computed] for i in offers], [[i, 1] for i in offers]]
            else:
                batches = [step for i in offers for step in ([[i, computed]], [[i, 1]])]
            return {"offers": offers, "prefixTokens": width, "outputIds": [[13, 715 if warm else 17], [11, 220]],
                    "scheduled": batches, "computedPromptTokens": 2 * computed, "externalPromptTokens": 2 * width if warm else 0,
                    "gpuCachedPromptTokens": 0, "localRestoredBlocks": width // 32 if warm else 0,
                    "tierReadBytes": (width // 32) * 7_340_032 if warm else 0}

        rounds = [{"arm": arm, "cohorts": [cohort(arm, offers) for offers in COHORTS]} for arm in OUTPUT_ARMS]
        rounds[3]["cohorts"][0]["scheduled"][1] = [[33, 1]]
        results = contrasts(check_output_isolation(rounds)["details"]["cells"])
        self.assertEqual(results[0]["contrasts"]["cacheAtBatchOne"]["status"], "different")
        self.assertEqual(results[0]["contrasts"]["cacheAtBatchTwo"]["status"], "insufficientMatchedRepeats")
        self.assertEqual(results[1]["contrasts"]["cacheAtBatchTwo"]["status"], "different")
