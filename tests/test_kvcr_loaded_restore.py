import unittest
from collections import Counter

from experiments.collect_kvcr_loaded_restore import checked_serving, summarize
from experiments.collect_kvcr_promotion_trace import lean_check
from experiments.kvcr_loaded_restore import ARM_ORDER, G2_SLOTS, OFFERS, inputs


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
