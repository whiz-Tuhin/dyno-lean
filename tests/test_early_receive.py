from collections import deque
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from experiments.gb300_engine_codesign import flush_readiness
from experiments.vllm_early_receive import AFTER, BEFORE, ReceiveGate, observed_delta


class EarlyReceiveTests(unittest.TestCase):
    def test_inspects_copy_readiness_only_for_current_successful_receives(self):
        gate = object.__new__(ReceiveGate)
        gate.enabled, gate.copy_pending, gate.waiting = True, 0, "waiting"
        gate.output_type, gate.future_type = SimpleNamespace, SimpleNamespace
        kv = SimpleNamespace(finished_recving={"retry"}, finished_sending=None,
                             failed_recving=set(), invalid_block_ids=set())
        event = Mock()
        event.query.return_value = False
        result = SimpleNamespace(pending_aux_output=None, _has_fault=None, copy_event=event,
                                 get_kv_connector_output=lambda: kv)
        future = SimpleNamespace(async_output=result, result=Mock(side_effect=AssertionError("would wait")))
        requests = {"retry": SimpleNamespace(status="waiting"), "retired": SimpleNamespace(status="cancelled")}
        core = SimpleNamespace(check_for_draft_tokens=False, batch_queue=deque([(future, None, None)]),
                               scheduler=SimpleNamespace(requests=requests))
        self.assertIsNone(gate.ready_requests(core))
        self.assertEqual(gate.copy_pending, 1)
        event.query.return_value = True
        self.assertEqual(gate.ready_requests(core), frozenset({"retry"}))
        kv.finished_recving = {"retired"}
        self.assertIsNone(gate.ready_requests(core))
        kv.finished_recving = kv.failed_recving = {"retry"}
        self.assertIsNone(gate.ready_requests(core))
        self.assertEqual(event.query.call_count, 2)
        future.result.assert_not_called()

    def test_before_and_after_snapshots_exclude_warmup(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            gate = object.__new__(ReceiveGate)
            gate.fifo, gate.output = path / "scores.fifo", path
            gate.enabled, gate.copy_pending, gate.early = True, 1, (1, 2, 1)
            gate.scheduler_capacity = (32, 24)
            os.mkfifo(gate.fifo, 0o600)
            thread = Thread(target=gate.snapshot, daemon=True)
            thread.start()
            with gate.fifo.open("wb", buffering=0):
                pass
            thread.join(timeout=0.1)
            self.assertTrue(thread.is_alive())
            flush_readiness(gate.fifo, path / BEFORE, (), receipt=path / BEFORE)
            gate.record_drained(3)
            gate.record_dispatch(2)
            gate.copy_pending += 1
            flush_readiness(gate.fifo, path / AFTER, (), receipt=path / AFTER)
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(observed_delta(path, True, capacity=(32, 24)), {"receiveBatches": 2, "copyPending": 1,
                "earlyBatches": 1, "earlyRequests": 3, "earlyDispatchedRequests": 2})
            with self.assertRaisesRegex(ValueError, "counter snapshot"):
                observed_delta(path, True, capacity=(32, 16))
