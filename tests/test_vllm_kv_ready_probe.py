import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from dynosim.capture import sha256
from experiments.gb300_engine_codesign import flush_readiness
from experiments import vllm_kv_ready_probe as probe
from experiments.vllm_kv_ready_probe import MAX_BUFFERED_ATTEMPTS, readiness_receipt


RECORD_ATTEMPTS = """
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from experiments.vllm_kv_ready_probe import carry_dynamo_id, record_ready, record_scheduled

for attempt in range(int(sys.argv[1])):
    request = SimpleNamespace(request_id=f"engine-{attempt}", external_req_id=f"router-{attempt}",
                              trace_headers=None)
    carry_dynamo_id(request)
    record_ready(request, failed=False)
    record_scheduled(request, time.monotonic())
Path(sys.argv[2]).touch()
sys.stdin.readline()
"""


class BufferedReadinessTests(unittest.TestCase):
    def test_loaded_events_are_written_only_after_the_flush_command(self):
        for count in (729, MAX_BUFFERED_ATTEMPTS + 1):
            with self.subTest(attempts=count), tempfile.TemporaryDirectory() as directory:
                fifo = Path(directory) / "decode-kv-ready.fifo"
                trace = fifo.with_suffix(".jsonl")
                recorded = fifo.with_suffix(".recorded")
                os.mkfifo(fifo, 0o600)
                env = {**os.environ, "DYNO_LEAN_KV_READY_FILE": str(trace),
                       "DYNO_LEAN_KV_READY_FLUSH_FIFO": str(fifo)}
                with subprocess.Popen([sys.executable, "-B", "-c", RECORD_ATTEMPTS, str(count), recorded],
                                      stdin=subprocess.PIPE, env=env) as worker:
                    try:
                        stop = time.monotonic() + 5
                        while not (recorded.exists() and fifo.with_suffix(".armed").exists()):
                            self.assertIsNone(worker.poll())
                            self.assertLess(time.monotonic(), stop)
                            time.sleep(.01)
                        self.assertFalse(trace.exists())
                        self.assertFalse(readiness_receipt(trace).exists())
                        flush_readiness(fifo, trace, (worker,))
                    finally:
                        worker.communicate(input=b"done\n", timeout=5)
                raw = trace.read_bytes()
                rows = [json.loads(line) for line in raw.splitlines()]
                overflow = count > MAX_BUFFERED_ATTEMPTS
                expected = min(count, MAX_BUFFERED_ATTEMPTS) * 2 + int(overflow)
                self.assertEqual(len(rows), expected)
                self.assertEqual(rows[-1]["event"], "overflow" if overflow else "first_scheduled_after_ready")
                self.assertEqual([row["event"] for row in rows[:2]], ["kv_ready", "first_scheduled_after_ready"])
                self.assertEqual({row["dynamoRequestId"] for row in rows[:2]}, {"router-0"})
                self.assertLessEqual(rows[0]["timeNs"], rows[1]["timeNs"])
                self.assertEqual(json.loads(readiness_receipt(trace).read_bytes()), {
                    "schemaVersion": 1, "mode": "buffered", "enginePid": worker.pid,
                    "eventCount": expected, "traceSha256": sha256(raw),
                })

    def test_handoff_paths_and_event_bound(self):
        with patch.multiple(probe, HANDOFF=True, TRACE_FILE="memory", TRACE_FLUSH_FIFO="fifo",
                            _events=[], _attempts={}, _closed=False, _overflow_recorded=False,
                            _invalid_transitions=0), patch.object(probe, "Thread"):
            def enqueue(index, context):
                request = SimpleNamespace(request_id=f"engine-{index}", external_req_id=context, trace_headers=None)
                probe.carry_dynamo_id(request)
                probe.record_enqueue(request)
                return request

            direct = enqueue("direct", None)
            probe.record_scheduled(direct, time.monotonic())
            failed = enqueue("failed", "two")
            probe.record_async_wait_started(failed)
            probe.record_ready(failed, failed=True)
            probe.record_scheduled(failed, time.monotonic())
            self.assertEqual([e["event"] for e in probe._events], [
                "decode_enqueue", "first_scheduled_without_async_kv", "decode_enqueue", "async_kv_wait_started", "kv_failed",
            ])
            self.assertIsNone(probe._events[0]["dynamoRequestId"])
            for i in range(MAX_BUFFERED_ATTEMPTS - 2):
                req = enqueue(i, f"router-{i}")
                probe.record_async_wait_started(req)
                probe.record_async_wait_started(req)
                probe.record_ready(req, failed=False)
                probe.record_ready(req, failed=False)
                probe.record_scheduled(req, time.monotonic())
                probe.record_scheduled(req, time.monotonic())
                events = probe._events[-4:]
                self.assertEqual([e["event"] for e in events], [
                    "decode_enqueue", "async_kv_wait_started", "kv_ready", "first_scheduled_after_ready",
                ])
                self.assertEqual({e["engineRequestId"] for e in events}, {req.request_id})
                self.assertEqual({e["dynamoRequestId"] for e in events}, {req.external_req_id})
                times = [e["timeNs"] for e in events]
                self.assertEqual(times, sorted(times))
            self.assertEqual(probe._invalid_transitions, 0)
            # A conflicting late failure for a scheduled attempt must invalidate the receipt.
            probe.record_ready(req, failed=True)
            self.assertEqual(probe._invalid_transitions, 1)
            enqueue("extra-1", "extra-1")
            enqueue("extra-2", "extra-2")
            self.assertEqual(len(probe._attempts), MAX_BUFFERED_ATTEMPTS)
            self.assertEqual(len(probe._events), 5 + 4 * (MAX_BUFFERED_ATTEMPTS - 2) + 1)
            self.assertEqual(probe._events[-1]["event"], "overflow")
