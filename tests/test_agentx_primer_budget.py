import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / ".lake/build/bin/dyno-lean"
REFERENCE = ROOT / "experiments/results/vera-rubin-agentx-primer-reference-1509346.json"


@unittest.skipUnless(CHECKER.is_file(), "Build the Lean checker first")
class AgentXPrimerBudgetTest(unittest.TestCase):
    def setUp(self):
        archived = json.loads(REFERENCE.read_bytes())
        self.comparison = {key: archived[key] for key in ("schemaVersion", "referenceManifestSha256",
                                                          "protocolSha256", "imageSha256")}
        self.comparison.update(kind="vera-rubin-agentx-primer-budget", arms=[])
        for name, budget, change in (("control-before", 8192, 0),
                                     ("candidate", 16384, -100_000_000),
                                     ("control-after", 8192, 20_000_000)):
            offers = copy.deepcopy(archived["offers"])
            for row in offers:
                if row["phase"] == "warmup":
                    row["firstTokenNs"] += change
            self.comparison["arms"].append({
                "name": name, "budget": budget, "exitCode": 0, "inputManifestSha256": "f" * 64,
                "workerBudget": budget, "gpuUuids": ["gpu-1", "gpu-2", "gpu-3", "gpu-4"],
                "nativeVerified": True, "submissionValid": False, "quality": copy.deepcopy(archived["quality"]),
                "profiling": copy.deepcopy(archived["profiling"]), "offers": offers,
            })

    def check(self, value):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "comparison.json"
            artifact.write_text(json.dumps(value))
            result = subprocess.run([CHECKER, "check-agentx-primer-budget", artifact], capture_output=True, text=True)
            return result.returncode, json.loads(result.stdout)

    def test_two_long_native_primers_can_clear_control_drift(self):
        code, verdict = self.check(self.comparison)
        self.assertEqual(code, 0)
        self.assertEqual(verdict["details"]["outcome"], "faster_on_both_primers")
        self.assertEqual(verdict["details"]["matchedPrimers"], 2)
        self.assertEqual({row["promptTokens"] for row in verdict["details"]["comparisons"]}, {65755, 314827})

    def test_bad_cache_residency_queueing_or_quality_cannot_support_gain(self):
        for change in ("cache", "arrival", "quality", "worker", "output"):
            with self.subTest(change=change):
                case = copy.deepcopy(self.comparison)
                candidate = case["arms"][1]
                primer = next(row for row in candidate["offers"]
                              if row["phase"] == "warmup" and row["promptTokens"] == 314827)
                if change == "cache":
                    primer["cacheReadTokens"] = 16
                elif change == "arrival":
                    primer["startOffsetNs"] = 300_000_000
                elif change == "quality":
                    candidate["quality"]["gsm8kCorrect"] = 14
                elif change == "worker":
                    candidate["workerBudget"] = 8192
                else:
                    primer["completionTokens"] = 2
                code, verdict = self.check(case)
                self.assertEqual(code, 3)
                self.assertEqual(verdict["reason"], "agentx_primer_budget_not_matched")

    def test_faster_than_both_controls_can_still_fall_inside_the_drift(self):
        candidate = self.comparison["arms"][1]
        for row in candidate["offers"]:
            if row["phase"] == "warmup":
                row["firstTokenNs"] += 90_000_000
        code, verdict = self.check(self.comparison)
        self.assertEqual(code, 0)
        self.assertEqual(verdict["details"]["outcome"], "flat_or_mixed")
