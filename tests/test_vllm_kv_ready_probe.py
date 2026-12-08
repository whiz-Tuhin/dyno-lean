import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from dynosim.capture import sha256
from experiments.gb300_engine_codesign import flush_readiness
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
