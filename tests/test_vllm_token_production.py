import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from experiments.vllm_token_production import FILE, TokenProduction, join_offer_ids


def schedule(**attempts):
    return SimpleNamespace(num_scheduled_tokens=attempts)


def materialized(**attempts):
    return SimpleNamespace(req_ids=list(attempts), sampled_token_ids=list(attempts.values()))


def scheduler_output(**attempts):
    return {0: SimpleNamespace(outputs=[SimpleNamespace(request_id=attempt, new_token_ids=tokens)
                                        for attempt, tokens in attempts.items()])}


class TokenProductionTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / FILE
        self.trace = TokenProduction(self.path)
        self.trace.start(drained=True)
        self.trace.remember(SimpleNamespace(request_id="a", external_req_id="dynamo-a"))
        self.trace.remember(SimpleNamespace(request_id="b", external_req_id="dynamo-b"))

    def submit(self, batch, scheduled):
        with self.trace.producing(batch, scheduled):
            self.assertEqual(self.trace.current.get(), batch)
        self.assertIsNone(self.trace.current.get())

    def finish(self, drained=True):
        self.trace.stop(drained)
        self.assertFalse(self.path.with_suffix(".tmp").exists())
        return json.loads(self.path.read_bytes())

    def test_reconciles_async_materialization_and_emission_before_assigning_ordinals(self):
        first, second = schedule(a=1, b=1), schedule(a=1, b=1)
        self.submit(30, first)
        self.submit(31, second)
        first_output = materialized(a=[17], b=[])
        second_output = materialized(a=[17], b=[29])
        self.trace.materialize(31, second_output)
        self.trace.materialize(30, first_output)
        self.trace.consume(first, first_output, scheduler_output(a=[17]))
        self.trace.consume(second, second_output, scheduler_output(a=[17], b=[29]))
        receipt = self.finish()
        self.assertFalse(receipt["invalid"])
        self.assertEqual(receipt["dynamoRequestIdsByAttempt"], {"a": "dynamo-a", "b": "dynamo-b"})
        rows = join_offer_ids(receipt, {"dynamo-a": "offer-a", "dynamo-b": "offer-b"})
        self.assertEqual(rows, [
            {"attemptId": "a", "offerId": "offer-a", "batch": 30, "ordinal": 1, "tokenId": 17},
            {"attemptId": "a", "offerId": "offer-a", "batch": 31, "ordinal": 2, "tokenId": 17},
            {"attemptId": "b", "offerId": "offer-b", "batch": 31, "ordinal": 1, "tokenId": 29},
        ])
        with self.assertRaisesRegex(ValueError, "lacks a verified frontend offer"):
            join_offer_ids(receipt, {"dynamo-a": "offer-a"})
        with self.assertRaisesRegex(ValueError, "multiple native decode attempts"):
            join_offer_ids(receipt, {"dynamo-a": "offer-a", "dynamo-b": "offer-a"})

    def test_matching_token_ids_cannot_mask_the_wrong_scheduled_batch(self):
        first, second = schedule(a=1), schedule(a=1)
        self.submit(2, first)
        self.submit(3, second)
        native = materialized(a=[17])
        self.trace.materialize(3, native)
        self.trace.consume(first, native, scheduler_output(a=[17]))
        receipt = self.finish()
        self.assertTrue(receipt["invalid"])
        self.assertEqual(receipt["produced"], [])
        self.assertIn("disagrees", receipt["error"])

    def test_snapshot_detects_tokens_rewritten_by_scheduler(self):
        scheduled, native = schedule(a=1), materialized(a=[17])
        self.submit(2, scheduled)
        self.trace.materialize(2, native)
        native.sampled_token_ids[0][0] = 18
        self.trace.consume(scheduled, native, scheduler_output(a=[18]))
        receipt = self.finish()
        self.assertTrue(receipt["invalid"])
        self.assertIn("disagrees", receipt["error"])

    def test_requires_native_materialization_hook_for_each_emission(self):
        scheduled = schedule(a=1)
        self.submit(2, scheduled)
        self.trace.consume(scheduled, materialized(a=[17]), scheduler_output(a=[17]))
        receipt = self.finish()
        self.assertTrue(receipt["invalid"])
        self.assertIn("without a marked native forward", receipt["error"])

    def test_rejects_a_truncated_profile_with_an_in_flight_result(self):
        self.submit(2, schedule(a=1))
        receipt = self.finish()
        self.assertTrue(receipt["invalid"])
        self.assertIn("unfinished", receipt["error"])
        with self.assertRaisesRegex(ValueError, "invalid native token ledger"):
            join_offer_ids(receipt, {"dynamo-a": "offer-a"})

    def test_rejects_multitoken_speculation_in_short_decode_profile(self):
        scheduled, native = schedule(a=2), materialized(a=[17, 20])
        self.submit(2, scheduled)
        self.trace.materialize(2, native)
        self.trace.consume(scheduled, native, scheduler_output(a=[17, 20]))
        receipt = self.finish()
        self.assertTrue(receipt["invalid"])
        self.assertIn("non-single-token", receipt["error"])

    def test_disabled_path_does_not_record_or_change_the_scheduler_inputs(self):
        trace = TokenProduction(None)
        trace.start(drained=False)
        with trace.producing(5, None):
            self.assertIsNone(trace.current.get())
        trace.consume(None, None, None)
        trace.stop(drained=False)
        self.assertEqual(trace.rows, [])
