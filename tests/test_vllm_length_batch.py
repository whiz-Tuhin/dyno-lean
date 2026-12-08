"""CPU checks for the pinned vLLM length batching intervention."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments import vllm_length_batch


def request(prompt_tokens: int):
    return SimpleNamespace(num_prompt_tokens=prompt_tokens, max_tokens=8, resumable=False,
                           num_computed_tokens=prompt_tokens, num_output_placeholders=0,
                           next_decode_eligible_step=0, num_tokens_with_spec=prompt_tokens + 1,
                           num_stale_output_tokens=0, drop_stale_output=False)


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

    def test_only_ready_group_can_borrow_an_attempt(self):
        short, long = request(264), request(265)
        scheduler = SimpleNamespace(current_step=1, running=[short], kv_holding_waiting=[], requests={"short": short})
        for policy in ("strict", "ready"):
            with self.subTest(policy=policy), patch.multiple(
                    vllm_length_batch, policy=policy, ready_attempts=0, empty_ready_attempts=0,
                    fallback_attempts=0, selected_short=False, ready_groups=set(), rows=[]):
                vllm_length_batch.begin_step(scheduler)
                ready = policy == "ready"
                self.assertEqual(vllm_length_batch.allows_running(short, 1), ready)
                vllm_length_batch.record(scheduler, {"short": 1} if ready else {})
                evidence = vllm_length_batch.snapshot()
                self.assertEqual(evidence["readyAttempts"], 1)
                self.assertEqual(evidence["fallbackAttempts"], int(ready))
                self.assertEqual(evidence["emptyReadyAttempts"], int(not ready))
                scheduler.running = [short, long]
                vllm_length_batch.begin_step(scheduler)
                self.assertTrue(vllm_length_batch.allows_running(long, 1))
                self.assertFalse(vllm_length_batch.allows_running(short, 1))
                scheduler.running = [short]

    def test_waiting_cohort_counts_after_a_successful_remote_load_with_capacity(self):
        short = request(264)
        short.request_id = "short"
        short.status = SimpleNamespace(name="WAITING_FOR_REMOTE_KVS")
        scheduler = SimpleNamespace(current_step=1, running=[], kv_holding_waiting=[short],
                                    finished_recving_kv_req_ids=set(), failed_recving_kv_req_ids=set())
        with patch.multiple(vllm_length_batch, policy="ready", ready_attempts=0, fallback_attempts=0,
                            selected_short=False, ready_groups=set()):
            vllm_length_batch.begin_step(scheduler)
            self.assertFalse(vllm_length_batch.allows_running(short, 1))
            scheduler.finished_recving_kv_req_ids.add(short.request_id)
            vllm_length_batch.begin_step(scheduler)
            self.assertTrue(vllm_length_batch.allows_admission(short, scheduler))
            scheduler.failed_recving_kv_req_ids.add(short.request_id)
            vllm_length_batch.begin_step(scheduler)
            self.assertFalse(vllm_length_batch.allows_admission(short, scheduler))
            scheduler.failed_recving_kv_req_ids.clear()
            short.num_tokens_with_spec = short.num_computed_tokens
            scheduler.running = [short] * 15
            vllm_length_batch.begin_step(scheduler)
            self.assertFalse(vllm_length_batch.allows_admission(short, scheduler))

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
