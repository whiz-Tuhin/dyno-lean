import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reward.fixed_schedule import FixedScheduleVerifier


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
CHECKER = ROOT / ".lake/build/bin/dyno-lean"
MANIFEST = "pipeline-reward-manifest.json"


class FixedScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.verifier = FixedScheduleVerifier(EXAMPLES / MANIFEST, CHECKER)

    def test_valid_candidate_binds_challenge_manifest_and_checker(self):
        result = self.verifier.score((EXAMPLES / "pipeline-schedule.json").read_bytes())
        self.assertEqual((result["status"], result["reward"]), ("accepted", 1))
        self.assertEqual(result["challengeId"], "four-requests-five-slots-v1")
        for field, name in (("challengeSha256", "pipeline-workload.json"), ("manifestSha256", MANIFEST)):
            self.assertEqual(result[field], hashlib.sha256((EXAMPLES / name).read_bytes()).hexdigest())
        self.assertEqual(result["checkerSha256"], self.verifier.checker_sha256)

    def test_model_output_cannot_choose_workload_or_lower_target(self):
        candidate = b'{"schemaVersion":1,"kind":"pipeline-schedule","jobs":[],"minCompletions":0,"horizon":999}'
        result = self.verifier.score(candidate)
        self.assertEqual((result["status"], result["reason"], result["reward"]), ("rejected", "below_target", 0))
        self.assertEqual(result["details"]["minCompletions"], 2)

    def test_ambiguous_candidate_with_a_valid_last_jobs_field_earns_zero(self):
        witness = (EXAMPLES / "pipeline-schedule.json").read_bytes()
        duplicate = witness.replace(b'"jobs":', b'"jobs": [], "jobs":', 1)
        self.assertNotEqual(witness, duplicate)
        result = self.verifier.score(duplicate)
        self.assertEqual((result["status"], result["reason"], result["reward"]),
                         ("rejected", "invalid_candidate", 0))

    def test_manifest_rejects_modified_workload(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            shutil.copy(EXAMPLES / MANIFEST, directory)
            workload = json.loads((EXAMPLES / "pipeline-workload.json").read_bytes())
            workload["minCompletions"] = 0
            (directory / "pipeline-workload.json").write_text(json.dumps(workload))
            with self.assertRaisesRegex(ValueError, "workload sha256 mismatch"):
                FixedScheduleVerifier(directory / MANIFEST, CHECKER)

    def test_manifest_requires_a_verified_positive_witness(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            manifest = json.loads((EXAMPLES / MANIFEST).read_bytes())
            shutil.copy(EXAMPLES / "pipeline-workload.json", directory)
            witness = b'{"schemaVersion":1,"kind":"pipeline-schedule","jobs":[]}'
            (directory / "pipeline-schedule.json").write_bytes(witness)
            manifest["witness"]["sha256"] = hashlib.sha256(witness).hexdigest()
            (directory / MANIFEST).write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "trusted witness failed calibration"):
                FixedScheduleVerifier(directory / MANIFEST, CHECKER)

    def test_candidate_invalidity_and_verifier_failure_have_different_rewards(self):
        self.assertEqual(self.verifier.score(b"{")["reward"], 0)
        self.assertEqual(self.verifier.score(b"\xff")["reward"], 0)
        with patch("reward.fixed_schedule.subprocess.run", side_effect=subprocess.TimeoutExpired("checker", 1)):
            verdict = self.verifier.score(b"{}")
        self.assertEqual((verdict["status"], verdict["reason"], verdict["reward"]),
                         ("unavailable", "checker_timeout", None))

    def test_checker_that_exits_with_wrong_code_cannot_award_positive_reward(self):
        payload = b'{"schemaVersion":1,"status":"accepted","reason":"schedule_qualifies","reward":1,"details":{}}'
        with patch("reward.fixed_schedule.subprocess.run", return_value=subprocess.CompletedProcess([], 1, payload)):
            verdict = self.verifier.score(b"{}")
        self.assertEqual((verdict["reason"], verdict["reward"]), ("bad_checker_response", None))

    def test_checker_replacement_is_an_infrastructure_failure(self):
        with patch.object(self.verifier, "_checker_stamp", return_value=()), \
                patch("reward.fixed_schedule.subprocess.run") as run:
            verdict = self.verifier.score(b"{}")
        run.assert_not_called()
        self.assertEqual((verdict["reason"], verdict["reward"]), ("checker_changed", None))

    def test_size_limit_rejects_candidate_without_running_checker(self):
        with patch("reward.fixed_schedule.subprocess.run") as run:
            verdict = self.verifier.score(bytes(self.verifier.max_candidate_bytes + 1))
        run.assert_not_called()
        self.assertEqual((verdict["reason"], verdict["reward"]), ("candidate_too_large", 0))
