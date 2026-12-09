import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from experiments.generated_kv_tests import (CpuTransport, DEFAULT_LEAN, MAX_HANDLE_POLLS, PollLimitExceeded,
                                            check_captures, generated_plans, run_process)


class GeneratedKvTests(unittest.TestCase):
    def test_generator_covers_every_fault_position_and_pending_poll_pattern(self):
        cases = generated_plans(DEFAULT_LEAN, 4, "all")
        self.assertEqual(len(cases), 618)
        self.assertEqual(len({case["caseId"] for case in cases}), 618)
        four = [case for case in cases if len(case["pendingPolls"]) == 4]
        self.assertEqual(len({tuple(case["pendingPolls"]) for case in four}), 16)
        for stage in ("local-descriptor", "remote-descriptor", "request", "submit", "terminal-failure",
                      "poll-interruption"):
            with self.subTest(stage=stage):
                self.assertEqual({case["fault"]["transfer"] for case in four if case["fault"]["stage"] == stage},
                                 {1, 2, 3, 4})

    def test_checker_expects_real_completion_after_a_poll_exception(self):
        plan = next(case for case in generated_plans(DEFAULT_LEAN, 1, "poll-interruption")
                    if case["pendingPolls"] == [1])
        events = [{"event": "ready"}, {"event": "submitted", "transfer": 1},
                  {"event": "inProgress", "transfer": 1}, {"event": "pollInterrupted", "transfer": 1},
                  {"event": "terminal", "transfer": 1, "failed": False},
                  {"event": "leaseReleased", "leaseId": plan["leaseId"]},
                  {"event": "published", "requestId": plan["requestId"], "failed": True}]
        capture = {"plan": plan, "events": events, "injectedFaults": [plan["fault"]], "destination": [1] * 4,
                   "publishedBytes": 0, "loads": 1, "failedLoads": 1, "pendingRequests": 0, "waitingLoads": 0,
                   "done": [{"requestId": plan["requestId"], "failed": True}]}
        early = {**capture, "plan": {**plan, "caseId": "early-release"}, "events": events[:4] + events[5:]}
        wrong_bytes = {**capture, "plan": {**plan, "caseId": "wrong-bytes"}, "publishedBytes": 4}
        wrong_lease = {**capture, "plan": {**plan, "caseId": "wrong-lease"},
                       "events": [*events[:5], {**events[5], "leaseId": plan["leaseId"] + 123}, events[6]]}
        wrong_request = {**capture, "plan": {**plan, "caseId": "wrong-request"},
                         "events": [*events[:6], {**events[6], "requestId": plan["requestId"] + 123}]}
        wrong_map = {**capture, "plan": {**plan, "caseId": "wrong-map"},
                     "done": [{"requestId": plan["requestId"] + 123, "failed": True}]}
        payload = {"schemaVersion": 1, "kind": "kv-read-drain-captures",
                   "rows": [capture, early, wrong_bytes, wrong_lease, wrong_request, wrong_map]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "captures.json"
            path.write_text(json.dumps(payload))
            result = run_process([DEFAULT_LEAN, "check-generated-kv-read-tests", path])
        self.assertEqual(result.returncode, 1)
        verdicts = [row["verdict"] for row in json.loads(result.stdout)["details"]["results"]]
        accepted, released, bytes_mismatch, lease_mismatch, request_mismatch, map_mismatch = verdicts
        self.assertEqual(accepted["status"], "accepted")
        self.assertEqual(released["reason"], "lease_released_while_transfers_pending")
        self.assertEqual(released["details"]["pendingTransfers"], [1])
        self.assertEqual(bytes_mismatch["details"]["field"], "publishedBytes")
        self.assertEqual(lease_mismatch["reason"], "kv_read_event_identity_mismatch")
        self.assertEqual(lease_mismatch["details"]["expectedLeaseId"], plan["leaseId"])
        self.assertEqual(request_mismatch["reason"], "kv_read_event_identity_mismatch")
        self.assertEqual(request_mismatch["details"]["expectedRequestId"], plan["requestId"])
        self.assertEqual(map_mismatch["details"]["field"], "completionMap")

    def test_checker_rejects_omitted_or_substituted_captures(self):
        plan = generated_plans(DEFAULT_LEAN, 1, "poll-interruption")[0]
        for captures in ([], [{"plan": {**plan, "caseId": "substitute"}}]):
            with self.subTest(captures=captures), self.assertRaisesRegex(ValueError, "exact generated plans"):
                check_captures(DEFAULT_LEAN, [plan], captures)

    def test_fixture_aborts_permanent_poll_errors_without_recording_a_release(self):
        plan = next(case for case in generated_plans(DEFAULT_LEAN, 1, "poll-interruption")
                    if case["pendingPolls"] == [0])
        wire = CpuTransport(plan, NS(VRAM="gpu"))
        handle = wire.submit((1, [], []))
        with patch.object(wire, "inject", side_effect=lambda stage, _: stage == "poll-interruption"):
            for _ in range(MAX_HANDLE_POLLS):
                with self.assertRaises(RuntimeError):
                    handle.wait(0)
            with self.assertRaises(PollLimitExceeded):
                handle.wait(0)
        with self.assertRaises(PollLimitExceeded):
            wire.release(plan["leaseId"])
        self.assertEqual([event["event"] for event in wire.events], ["submitted"] + ["pollInterrupted"] * MAX_HANDLE_POLLS)


if __name__ == "__main__":
    unittest.main()
