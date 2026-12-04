import copy
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from dynosim.capture import load_spec, reconcile_rows, rows_bytes, write_capture
from reward.fixed_schedule import FixedScheduleVerifier


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "dynosim"
CHECKER = ROOT / ".lake/build/bin/dyno-lean"
SIM_PYTHON = os.environ.get("DYNOSIM_PYTHON")
FROZEN_ROWS_SHA256 = "2344d8957f638f95755c9249356eb1bd0c058b99197e9d1b6a6668835bcfd6b5"


def fixture_rows():
    return [json.loads(line) for line in (FIXTURE / "native-per-request.jsonl").read_text().splitlines()]


class DynoSimCaptureTests(unittest.TestCase):
    def test_frozen_native_rows_match_independent_offered_ledger(self):
        rows = fixture_rows()
        ledger = reconcile_rows(load_spec(), rows)
        self.assertTrue(ledger["captureComplete"])
        self.assertEqual(ledger["anomalies"], [])
        self.assertEqual([record["arrivalMs"] for record in ledger["records"]], [0, 1, 2, 3])
        self.assertEqual([record["observation"]["terminalStatus"] for record in ledger["records"]],
                         ["completed"] * 4)
        self.assertEqual(hashlib.sha256(rows_bytes(rows)).hexdigest(), FROZEN_ROWS_SHA256)
        self.assertEqual(hashlib.sha256((FIXTURE / "native-per-request.jsonl").read_bytes()).hexdigest(),
                         FROZEN_ROWS_SHA256)
        manifest = json.loads((FIXTURE / "manifest.json").read_text())
        self.assertEqual(manifest["fileSha256"]["native-per-request.jsonl"], FROZEN_ROWS_SHA256)
        self.assertEqual(manifest["nativeCompletedByHorizon"], 3)
        self.assertEqual(
            manifest["interpretation"]["nativeObservedSourceReleaseMinusDestinationActivationMs"], [0.0]
        )

    def test_arrival_and_size_drift_make_capture_incomplete(self):
        rows = copy.deepcopy(fixture_rows())
        rows[1]["arrival_time_ms"] = 0.0
        rows[2]["requested_output_length"] = 3
        ledger = reconcile_rows(load_spec(), rows)
        self.assertFalse(ledger["captureComplete"])
        self.assertEqual(ledger["expectedRequests"], 4)
        self.assertEqual([(error["request"], error["field"]) for error in ledger["anomalies"]],
                         [(1, "arrival_time_ms"), (2, "requested_output_length")])

    def test_lost_and_duplicate_rows_are_incomplete(self):
        rows = fixture_rows()
        lost = reconcile_rows(load_spec(), rows[:1] + rows[2:])
        duplicate = reconcile_rows(load_spec(), rows + [rows[1]])
        self.assertFalse(lost["captureComplete"])
        self.assertEqual(lost["records"][1]["observation"]["kind"], "missing")
        self.assertEqual(lost["anomalies"][0]["kind"], "missing_record")
        self.assertFalse(duplicate["captureComplete"])
        self.assertEqual(duplicate["records"][1]["observation"]["kind"], "duplicate")
        self.assertEqual(duplicate["anomalies"][0]["kind"], "duplicate_record")

    def test_explicit_failure_remains_in_offered_ledger(self):
        rows = copy.deepcopy(fixture_rows())
        rows[1]["terminal_status"] = "failed"
        rows[1]["terminal_time_ms"] = 2.0
        ledger = reconcile_rows(load_spec(), rows)
        self.assertTrue(ledger["captureComplete"])
        self.assertEqual(len(ledger["records"]), 4)
        self.assertEqual(ledger["records"][1]["observation"]["terminalStatus"], "failed")

    def test_invalid_terminal_status_or_time_is_incomplete(self):
        rows = copy.deepcopy(fixture_rows())
        rows[0]["terminal_status"] = []
        rows[1]["terminal_time_ms"] = 0.0
        ledger = reconcile_rows(load_spec(), rows)
        self.assertFalse(ledger["captureComplete"])
        self.assertEqual([error["kind"] for error in ledger["anomalies"]],
                         ["invalid_terminal_status", "invalid_terminal_time"])

    def test_incomplete_capture_cannot_emit_or_retain_challenge(self):
        spec_bytes = (FIXTURE / "spec.json").read_bytes()
        native_report = json.loads((FIXTURE / "native-report.json").read_text())
        provenance = {"test": True}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            complete = write_capture(output, spec_bytes, native_report, provenance)
            self.assertTrue(complete["captureComplete"])
            self.assertTrue((output / "pipeline-reward-manifest.json").exists())
            with self.assertRaises(FileExistsError):
                write_capture(output, spec_bytes, native_report, provenance)
            with self.assertRaises(ValueError):
                write_capture(output, spec_bytes, {**native_report, "unserializable": float("nan")},
                              provenance, replace=True)
            self.assertTrue((output / "pipeline-reward-manifest.json").exists())
            incomplete_report = copy.deepcopy(native_report)
            incomplete_report["per_request"].pop()
            incomplete = write_capture(output, spec_bytes, incomplete_report, provenance, replace=True)
            self.assertFalse(incomplete["captureComplete"])
            self.assertIsNone(incomplete["nativeCompletedByHorizon"])
            for name in ("pipeline-workload.json", "pipeline-schedule.json", "pipeline-reward-manifest.json"):
                self.assertFalse((output / name).exists(), name)
                self.assertNotIn(name, incomplete["fileSha256"])
            self.assertEqual(json.loads((output / "offered-ledger.json").read_text())["expectedRequests"], 4)
            missing_capture = copy.deepcopy(native_report)
            del missing_capture["per_request"]
            missing = write_capture(output, spec_bytes, missing_capture, provenance, replace=True)
            self.assertFalse(missing["captureComplete"])
            self.assertEqual(missing["nativePerRequestRows"], 0)
            self.assertIsNone(missing["nativeCompletedByHorizon"])
            self.assertFalse((output / "pipeline-reward-manifest.json").exists())

    @unittest.skipUnless(SIM_PYTHON, "set DYNOSIM_PYTHON to a Dynamo replay environment")
    def test_local_repeat_has_same_canonical_native_rows(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            for directory in (first, second):
                result = subprocess.run(
                    [SIM_PYTHON, "-E", "-B", "-m", "dynosim.capture", "--output-dir", directory],
                    cwd=ROOT, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(json.loads(result.stdout)["captureComplete"])
            first_rows = (Path(first) / "native-per-request.jsonl").read_bytes()
            second_rows = (Path(second) / "native-per-request.jsonl").read_bytes()
            self.assertEqual(first_rows, second_rows)
            first_provenance = json.loads((Path(first) / "manifest.json").read_text())["provenance"]
            second_provenance = json.loads((Path(second) / "manifest.json").read_text())["provenance"]
            self.assertEqual(first_provenance, second_provenance)

    @unittest.skipUnless(CHECKER.exists(), "built Dyno-Lean checker unavailable")
    def test_projected_schedule_and_reward_manifest_verify(self):
        result = subprocess.run(
            [CHECKER, "check-schedule", FIXTURE / "pipeline-workload.json",
             FIXTURE / "pipeline-schedule.json"],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        verdict = json.loads(result.stdout)
        self.assertEqual((verdict["status"], verdict["details"]["completions"],
                          verdict["details"]["upperBound"]), ("accepted", 2, 2))
        verifier = FixedScheduleVerifier(FIXTURE / "pipeline-reward-manifest.json", CHECKER)
        reward = verifier.score((FIXTURE / "pipeline-schedule.json").read_bytes())
        self.assertEqual((reward["status"], reward["reward"]), ("accepted", 1))


if __name__ == "__main__":
    unittest.main()
