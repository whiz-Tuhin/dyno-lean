import json
import subprocess
import tempfile
import unittest
from pathlib import Path


CHECKER = Path(__file__).resolve().parents[1] / ".lake/build/bin/dyno-lean"


@unittest.skipUnless(CHECKER.is_file(), "built Dyno-Lean checker unavailable")
class EngineReplayTests(unittest.TestCase):
    def check(self, offers, completions):
        with tempfile.TemporaryDirectory() as directory:
            workload = Path(directory) / "workload.json"
            observations = Path(directory) / "observations.json"
            workload.write_text(json.dumps({
                "schemaVersion": 1, "kind": "engine-replay-workload", "ttftUs": 5,
                "meanItlUs": 2, "requests": offers,
            }))
            observations.write_text(json.dumps({
                "schemaVersion": 1, "kind": "engine-replay-completions", "requests": completions,
            }))
            result = subprocess.run([CHECKER, "check-engine-replay", workload, observations],
                                    capture_output=True, text=True, timeout=10)
        return result.returncode, json.loads(result.stdout)

    def test_slo_includes_exact_mean_interval_and_rejects_late_token_from_score(self):
        first = {"id": "first", "arrivalUs": 0, "inputTokens": 8, "outputTokens": 3}
        second = {**first, "id": "second"}
        exact = {**first, "firstTokenUs": 5, "lastTokenUs": 9, "terminalUs": 9}
        late = {**exact, "id": "second", "lastTokenUs": 10, "terminalUs": 10}
        status, verdict = self.check([first, second], [exact, late])
        self.assertEqual(status, 0)
        self.assertEqual(verdict["details"], {"offered": 2, "completed": 2, "qualifying": 1})

    def test_rejects_incomplete_or_inconsistent_ledgers(self):
        offer = {"id": "first", "arrivalUs": 4, "inputTokens": 8, "outputTokens": 2}
        row = {**offer, "firstTokenUs": 7, "lastTokenUs": 9, "terminalUs": 9}
        cases = ([], [row, row], [{**row, "firstTokenUs": 3}], [{**row, "outputTokens": 3}])
        for completions in cases:
            with self.subTest(completions=completions):
                status, verdict = self.check([offer], completions)
                self.assertEqual((status, verdict["reason"]), (1, "invalid_completion_ledger"))
        status, verdict = self.check([offer, offer], [row, row])
        self.assertEqual((status, verdict["reason"]), (1, "invalid_completion_ledger"))
