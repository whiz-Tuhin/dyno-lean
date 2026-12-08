"""CPU checks for the pinned vLLM length batching intervention."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments import vllm_length_batch


def request(prompt_tokens: int):
    return SimpleNamespace(num_prompt_tokens=prompt_tokens, max_tokens=8, resumable=False)


class LengthBatchTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(vllm_length_batch, bound=272, enabled=True, rows=[]))

    def test_attempt_parity_includes_empty_attempts_and_preserves_context_boundary(self):
        short, long = request(264), request(265)
        self.assertTrue(vllm_length_batch.allows_running(long, 1))
        self.assertFalse(vllm_length_batch.allows_running(short, 1))
        self.assertTrue(vllm_length_batch.allows_running(short, 2))
        self.assertFalse(vllm_length_batch.allows_running(long, 2))

    def test_fifteen_running_from_either_class_leave_the_other_an_admission(self):
        short, long = request(264), request(265)
        for requested, other, tick in ((short, long, 2), (long, short, 1)):
            scheduler = SimpleNamespace(current_step=tick, running=[requested] * 15)
            self.assertFalse(vllm_length_batch.allows_admission(requested, scheduler))
            scheduler.current_step += 1
            self.assertTrue(vllm_length_batch.allows_admission(other, scheduler))

    def test_stock_snapshot_records_mixed_positive_steps_and_ignores_empty_steps(self):
        short, long = request(264), request(265)
        scheduler = SimpleNamespace(current_step=1, requests={"a": short, "b": long}, running=[short, long])
        with patch.object(vllm_length_batch, "enabled", False):
            self.assertTrue(vllm_length_batch.allows_running(short, 1))
            self.assertTrue(vllm_length_batch.allows_admission(short, scheduler))
            vllm_length_batch.record(scheduler, {})
            vllm_length_batch.record(scheduler, {"a": 1, "b": 1})
            first = vllm_length_batch.snapshot()
            scheduler.current_step = 2
            vllm_length_batch.record(scheduler, {"a": 1})
            self.assertEqual(first, {"bound": 272, "enabled": False, "rows": [
                {"step": 1, "shortScheduled": 1, "longScheduled": 1, "shortActive": 1, "longActive": 1},
            ]})
            self.assertEqual(vllm_length_batch.snapshot()["rows"][:1], first["rows"])
