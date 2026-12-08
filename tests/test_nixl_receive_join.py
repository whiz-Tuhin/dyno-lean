import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dynosim.capture import json_bytes
from experiments.check_nixl_receive_join import QUEUE_INTERVALS, core_sample, join, queue_sample
from experiments.gb300_engine_codesign import flush_readiness
from experiments.vllm_nixl_receive_probe import ReceiveTrace, clock_domain


class ReceiveJoinTests(unittest.TestCase):
    def test_queue_partition_attributes_next_step_work_without_counting_same_step_twice(self):
        probe = ReceiveTrace(None, None)
        batch = object()
        probe.enqueue(batch, 10, 14, 16)
        later = probe.dequeue(batch, 20, 21, 35, 37)
        event = {"engineStepPath": "batch-queue", "queuePhases": later}
        checked = queue_sample(event, 12, 38, "later")
        self.assertEqual([checked[field] for field in QUEUE_INTERVALS], [2, 2, 4, 1, 14, 2, 1])

        probe.enqueue(batch, 10, 14, 16)
        same = probe.dequeue(batch, 10, 11, 14, 17)
        checked = queue_sample({**event, "queuePhases": same}, 15, 19, "same")
        self.assertEqual([checked[field] for field in QUEUE_INTERVALS], [0, 1, 0, 0, 0, 1, 2])
        with self.assertRaisesRegex(ValueError, "inconsistent batch-queue"):
            queue_sample({**event, "queuePhases": {**later, "consumeStepNs": 15}}, 12, 38, "overlap")
        self.assertIsNone(probe.dequeue(batch, 20, 21, 35, 37))
        self.assertEqual(probe.invalid, 1)

    def test_engine_boundaries_partition_worker_to_ready_without_counting_earlier_wait(self):
        event = {"engineStepPath": "batch-queue", "queuedBatches": 1, "scheduledTokens": 128,
                 "outputWaitStartedNs": 29, "modelOutputRetrievedNs": 45,
                 "schedulerUpdateEnteredNs": 47, "connectorConsumeNs": 55}
        case = core_sample(event, 31, 57, "a")
        fields = ("workerPublishToModelOutputNs", "modelOutputToSchedulerUpdateNs",
                  "schedulerUpdateToConnectorConsumeNs", "connectorConsumeToReadyNs")
        self.assertEqual([case[field] for field in fields], [14, 2, 8, 2])
        self.assertEqual(case["outputWaitAfterPublicationNs"], 14)
        self.assertEqual(case["workerPublishToOutputWaitStartNs"], 0)
        case = core_sample({**event, "outputWaitStartedNs": 40}, 31, 57, "a")
        self.assertEqual(case["workerPublishToOutputWaitStartNs"], 9)
        self.assertEqual(case["outputWaitAfterPublicationNs"], 5)
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            core_sample({**event, "schedulerUpdateEnteredNs": 44}, 31, 57, "a")

    def test_sealed_flush_and_retry_match(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fifo = root / "receive.fifo"
            path = root / "receive.jsonl"
            meta = path.with_suffix(".receipt.json")
            os.mkfifo(fifo, 0o600)
            probe = ReceiveTrace(path, fifo)
            probe.observe_poll("aborted-attempt", "PROC", 5, 6)
            probe.observe_poll("retry", "DONE", 6, 7)
            probe.observe_poll("retry", "PROC", 9, 11)
            probe.observe_poll("retry", "DONE", 15, 17)
            probe.observe_poll("unbounded", "DONE", 13, 14)
            probe.publish({"retry", "aborted-attempt", "unbounded"}, {"aborted-attempt"}, 19)
            self.assertFalse(path.exists())
            self.assertFalse(meta.exists())
            flush_readiness(fifo, path, (), receipt=meta)
            probe.thread.join(timeout=5)

            observations = root / "readiness.json"
            engine = root / "engine.json"
            ready = [{"offerId": "offer-1", "engineAttemptId": "40:retry", "readyNs": 22, "firstScheduledNs": 27},
                     {"offerId": "offer-2", "engineAttemptId": "40:unbounded", "readyNs": 21, "firstScheduledNs": 28}]
            ledger = {"schemaVersion": 1, "kind": "decode-readiness-observations", "samples": ready}
            observations.write_bytes(json_bytes(ledger))
            engine_record = {"enginePid": 40, "clockDomain": clock_domain()}
            engine.write_bytes(json_bytes(engine_record))
            result = join(observations, engine, path, meta)
            self.assertEqual(result["unscoredReceiveRecords"], 1)
            self.assertEqual(result["boundedOffers"], 1)
            by_offer = {row["offerId"]: row for row in result["samples"]}
            self.assertEqual([by_offer["offer-1"][key] for key in (
                "handlesDone", "pollIntervalNs", "transferCompletionToFirstScheduleLowerNs",
                "transferCompletionToFirstScheduleUpperNs", "workerPublishToReadyNs")], [2, 8, 10, 18, 3])
            self.assertIsNone(by_offer["offer-2"]["transferCompletionToFirstScheduleUpperNs"])

            ready[0]["engineAttemptId"] = "40:aborted-attempt"
            observations.write_bytes(json_bytes(ledger))
            with self.assertRaisesRegex(ValueError, "successful NIXL receive"):
                join(observations, engine, path, meta)
            ready[0]["engineAttemptId"] = "40:retry"
            observations.write_bytes(json_bytes(ledger))
            engine_record["clockDomain"]["timeNamespace"] = "another-namespace"
            engine.write_bytes(json_bytes(engine_record))
            with self.assertRaisesRegex(ValueError, "monotonic clock"):
                join(observations, engine, path, meta)
            engine_record["clockDomain"] = clock_domain()
            engine.write_bytes(json_bytes(engine_record))
            path.write_bytes(path.read_bytes().replace(b":", b": ", 1))
            with self.assertRaisesRegex(ValueError, "unsealed"):
                join(observations, engine, path, meta)

    def test_buffer_limit_is_reported_and_duplicate_is_invalid(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fifo = root / "receive.fifo"
            path = root / "receive.jsonl"
            meta = path.with_suffix(".receipt.json")
            os.mkfifo(fifo, 0o600)
            probe = ReceiveTrace(path, fifo, capacity=1)
            probe.observe_poll("first", "DONE", 2, 3)
            probe.observe_poll("excess", "DONE", 3, 4)
            probe.publish({"first"}, set(), 5)
            probe.publish({"first"}, set(), 6)
            flush_readiness(fifo, path, (), receipt=meta)
            probe.thread.join(timeout=5)
            receipt = json.loads(meta.read_bytes())
            self.assertEqual(receipt["invalidObservations"], 1)
            self.assertTrue(receipt["overflow"])
