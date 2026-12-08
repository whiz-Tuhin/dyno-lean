from dataclasses import replace
import unittest

from experiments.graph_attribution import ArmTrace, compare_short_graph_attribution, measured_host_clock_envelope


def capture(mode, client_gap, launch_gap, epoch):
    client, batches, produced = [], [], []
    for offset, offer in enumerate(("tail", "other")):
        origin = 100 + 1_000 * offset
        token_ids = [17, 17, 29]
        attempt = f"{mode}-{offer}"
        gap = client_gap if offer == "tail" else 100
        times = [origin + ordinal * gap for ordinal in range(len(token_ids))]
        client.append({"id": offer, "status": "completed", "arrivalUs": origin - 50,
                       "outputTokens": len(token_ids), "emittedTokens": len(token_ids),
                       "firstTokenUs": times[0], "lastTokenUs": times[-1], "terminalUs": times[-1] + 1,
                       "requestBodySha256": "c" * 64, "tokenIds": token_ids,
                       "tokenChunks": [{"atUs": time, "count": 1} for time in times]})
        for index, token in enumerate(token_ids):
            batch = 3 * offset + index + 1
            launch = epoch + 1_000 * offset + index * launch_gap
            batches.append({"batch": batch, "members": [[attempt, offer, 1]], "device": 0,
                            "modelForwardHostUs": launch - 1, "modelForwardEndHostUs": launch + 3,
                            "firstModelLaunchUs": launch, "firstModelLaunchReturnUs": launch + 2,
                            "deviceStartUs": launch + 2, "deviceEndUs": launch + 3,
                            "launchMode": mode})
            produced.append({"offerId": offer, "attemptId": attempt, "ordinal": index + 1,
                             "batch": batch, "tokenId": token})
    return ArmTrace(client, batches, produced)


class GraphAttributionTests(unittest.TestCase):
    def setUp(self):
        self.eager = capture("kernel", 100, 80, 100_000_000)
        self.graph = capture("graph", 50, 30, 500_000_000)

    def compare(self, **options):
        return compare_short_graph_attribution(self.eager, self.graph, offer_ids=["tail", "other"],
                                               tail_offer_ids=["tail"], profiler_timestamp_error_us=1,
                                               duration_rate_error_ppm=options.get("ppm", 0))

    def test_uses_the_same_tail_offers_with_different_clock_offsets(self):
        result = self.compare()
        self.assertEqual(result["coveredOffers"], 2)
        self.assertEqual(result["tailOfferIds"], ["tail"])
        self.assertEqual(result["tailTokenGaps"], 2)
        self.assertEqual(result["meanClientItlReductionUs"], (49, 51))
        self.assertEqual(result["meanUsefulSubmissionGapReductionUs"], (46, 54))
        self.assertEqual(result["submissionShareBounds"], (46 / 51, 54 / 49))
        self.assertEqual(result["halfShareVerdict"], "supports_at_least_half")
        wider = self.compare(ppm=1_000)["submissionShareBounds"]
        self.assertLess(wider[0], result["submissionShareBounds"][0])
        self.assertGreater(wider[1], result["submissionShareBounds"][1])

    def test_host_clock_anchors_must_bracket_launches_and_agree_on_elapsed_time(self):
        anchors = [{"profilerUs": host, "monotonicBeforeNs": 8_000_000 + host * 1000,
                    "monotonicAfterNs": 8_001_000 + host * 1000} for host in (100, 1000, 2000)]
        batches = [{"firstModelLaunchUs": 101, "firstModelLaunchReturnUs": 103}]
        self.assertEqual(measured_host_clock_envelope(anchors, batches), 2)
        batches[0]["firstModelLaunchUs"] = 99
        with self.assertRaisesRegex(ValueError, "do not bracket"):
            measured_host_clock_envelope(anchors, batches)
        batches[0]["firstModelLaunchUs"] = 101
        anchors[1]["monotonicAfterNs"] += 300_000
        with self.assertRaisesRegex(ValueError, "predeclared tolerance"):
            measured_host_clock_envelope(anchors, batches)

    def test_preserves_stream_chunk_boundaries(self):
        expected = self.compare()
        chunks = self.eager.client[0]["tokenChunks"]
        chunks[0]["count"] = 2
        del chunks[1]
        self.assertEqual(self.compare(), expected)
        chunks.reverse()
        with self.assertRaisesRegex(ValueError, "invalid ordered client token chunks"):
            self.compare()

    def test_rejects_old_first_token_only_ledger(self):
        self.eager = replace(self.eager, produced=self.eager.produced[:1] + self.eager.produced[3:])
        with self.assertRaisesRegex(ValueError, "missing or mismatched produced token.*ordinal 2"):
            self.compare()

    def test_needs_an_explicit_model_forward_end(self):
        del self.eager.batches[0]["modelForwardEndHostUs"]
        with self.assertRaisesRegex(ValueError, "model-forward launch and device bounds"):
            self.compare()

    def test_device_clock_offset_does_not_change_host_submission_share(self):
        expected = self.compare()
        for batch in self.eager.batches[:3]:
            batch["deviceStartUs"] += 100
            batch["deviceEndUs"] += 100
        self.assertEqual(expected, self.compare())

    def test_rejects_a_launch_return_beyond_the_model_forward(self):
        self.eager.batches[0]["firstModelLaunchReturnUs"] += 100
        with self.assertRaisesRegex(ValueError, "model-forward launch and device bounds"):
            self.compare()

    def test_wide_launch_api_interval_can_make_share_inconclusive(self):
        for batch in self.eager.batches[:3]:
            batch["firstModelLaunchReturnUs"] += 75
            batch["modelForwardEndHostUs"] += 75
        result = self.compare()
        self.assertEqual(result["meanUsefulSubmissionGapReductionUs"], (8.5, 91.5))
        self.assertEqual(result["halfShareVerdict"], "inconclusive")

    def test_rejects_a_producing_batch_from_a_different_attempt(self):
        self.eager.produced[0]["attemptId"] = "kernel-other"
        with self.assertRaisesRegex(ValueError, "different attempt"):
            self.compare()

    def test_duplicate_production_and_batched_tokens_fail_closed(self):
        self.eager.produced.append(self.eager.produced[0].copy())
        with self.assertRaisesRegex(ValueError, "duplicate produced token"):
            self.compare()
        self.eager.produced.pop()
        self.eager.batches[0]["members"][0][2] = 2
        with self.assertRaisesRegex(ValueError, "non-single-token decode membership"):
            self.compare()

    def test_exact_outputs_must_match_in_both_arms(self):
        self.eager.produced[0]["tokenId"] = 18
        self.eager.client[0]["tokenIds"][0] = 18
        with self.assertRaisesRegex(ValueError, "paired request or output differs"):
            self.compare()

    def test_half_share_can_be_refuted_or_left_unresolved(self):
        self.graph = capture("graph", 50, 70, 500_000_000)
        self.assertEqual(self.compare()["halfShareVerdict"], "below_half")
        self.graph = capture("graph", 50, 55, 500_000_000)
        self.assertEqual(self.compare()["halfShareVerdict"], "inconclusive")
        self.graph = capture("graph", 100, 30, 500_000_000)
        result = self.compare()
        self.assertEqual(result["halfShareVerdict"], "inconclusive")
        self.assertIsNone(result["submissionShareBounds"])
