import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from experiments import harness_ci
from experiments.generated_tests import DEFAULT_LEAN, DEFAULT_NATIVE


ROOT = Path(__file__).resolve().parents[1]


class HarnessCiTests(unittest.TestCase):
    def test_duplicate_action_sequences_are_infrastructure_errors(self):
        plan = {"schemaVersion": 1, "kind": "slot-lifecycle-test", "caseId": "case-1",
                "actions": [{"event": "book", "attempt": 1}]}
        duplicate = {**plan, "caseId": "case-2"}
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(harness_ci.generated_tests, "generated_plans",
                              return_value=[plan, duplicate]), \
                    patch.object(harness_ci.generated_tests, "run_suite") as run_suite:
                suite = harness_ci.run_family(
                    "slot-lifecycle", 1, 2, DEFAULT_LEAN, DEFAULT_NATIVE,
                    harness_ci.inspect_dynamo_checkout("0" * 40)["revision"], Path(temporary),
                )
        self.assertEqual(suite["status"], "infrastructure_error")
        self.assertIn("duplicate action sequences", suite["error"])
        run_suite.assert_not_called()

    def test_native_report_with_wrong_revision_is_not_a_pass(self):
        observed_revision = harness_ci.inspect_dynamo_checkout("0" * 40)["revision"]
        wrong_revision = "0" * 40 if observed_revision != "0" * 40 else "1" * 40
        plan = {"schemaVersion": 1, "kind": "slot-lifecycle-test", "caseId": "case-1",
                "actions": [{"event": "book", "attempt": 1}]}
        passing_but_wrong_provenance = {
            "schemaVersion": 1,
            "kind": "dyno-lean-test-report",
            "component": "slot-lifecycle",
            "status": "passed",
            "cases": 1,
            "maxActions": 1,
            "counts": {"accepted": 1, "rejected": 0, "inconclusive": 0,
                       "invalid_input": 0, "adapter_error": 0},
            "dynamoBuild": {"revision": wrong_revision, "trackedChanges": False},
            "counterexamples": [],
            "totalFailures": 0,
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch.object(harness_ci.generated_tests, "generated_plans", return_value=[plan]), \
                    patch.object(harness_ci.generated_tests, "run_suite",
                                 return_value=passing_but_wrong_provenance):
                suite = harness_ci.run_family(
                    "slot-lifecycle", 1, 1, DEFAULT_LEAN, DEFAULT_NATIVE,
                    observed_revision, output,
                )
        self.assertEqual(suite["status"], "infrastructure_error")
        self.assertTrue(any("captured Dynamo revision" in issue for issue in suite["issues"]))
        self.assertEqual(suite["binaryDigests"]["lean"]["sha256"],
                         suite["binaryDigests"]["lean"]["sha256After"])
        self.assertEqual(suite["binaryDigests"]["native"]["sha256"],
                         suite["binaryDigests"]["native"]["sha256After"])

    def test_cli_checkout_revision_mismatch_writes_infrastructure_receipt(self):
        actual_revision = harness_ci.inspect_dynamo_checkout("0" * 40)["revision"]
        wrong_revision = "0" * 40 if actual_revision != "0" * 40 else "1" * 40
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "receipt"
            result = subprocess.run(
                [sys.executable, "-B", "-m", "experiments.harness_ci",
                 "--preset", "pre-merge", "--expected-revision", wrong_revision,
                 "--output", str(output)],
                cwd=ROOT, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, harness_ci.EXIT_CODES["infrastructure_error"], result.stderr)
            bundle = json.loads((output / "bundle.json").read_text())
            self.assertEqual(bundle["status"], "infrastructure_error")
            self.assertEqual(bundle["dynamoCheckout"]["before"]["revision"], actual_revision)
            self.assertFalse(bundle["dynamoCheckout"]["before"]["matchesExpectedRevision"])
            self.assertEqual(len(bundle["binaries"]["lean"]["sha256Before"]), 64)
            self.assertEqual(len(bundle["binaries"]["native"]["sha256Before"]), 64)
            xml = ET.parse(output / "junit.xml").getroot()
            cases = xml.findall("./testsuite/testcase")
            self.assertEqual(len(cases), 2)
            self.assertTrue(all(case.find("error") is not None for case in cases))


if __name__ == "__main__":
    unittest.main()
