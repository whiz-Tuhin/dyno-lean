import json
import unittest
from pathlib import Path

from experiments.campaign_loop import finalize_review
from experiments.campaign_optimization import evaluate


class CampaignOptimizationTest(unittest.TestCase):
    def setUp(self):
        results = Path(__file__).resolve().parents[1] / "experiments/results/request-hash-cpu.json"
        self.report = json.loads(results.read_text())
        self.proposal = {"track": "hashing", "shape": "text", "size": 16}

    def test_recomputes_successful_paired_measurements(self):
        for case in self.report["cases"]:
            case["medianPairedRatio"] = 2.0
        result = evaluate(self.report, self.proposal)
        self.assertEqual(result["decision"], "eligible")
        self.assertAlmostEqual(result["targetMedianRatio"], 0.90927, places=5)

    def test_faster_target_cannot_hide_a_control_regression(self):
        control = next(case for case in self.report["cases"] if case["shape"] == "eagle" and case["tokens"] == 2048)
        for sample in control["samplesNsPerOperation"]:
            sample["candidate"] = sample["baseline"] * 1.10
        result = evaluate(self.report, self.proposal)
        self.assertEqual(result["decision"], "regression")
        self.assertLess(result["targetMedianRatio"], 1)

    def test_correctness_and_full_case_matrix_are_required(self):
        self.report["candidateLeanVerdict"]["status"] = "rejected"
        with self.assertRaisesRegex(ValueError, "Lean check"):
            evaluate(self.report, self.proposal)
        self.report["candidateLeanVerdict"]["status"] = "accepted"
        self.report["cases"].pop()
        with self.assertRaisesRegex(ValueError, "full case matrix"):
            evaluate(self.report, self.proposal)

    def test_reviewer_claim_alone_cannot_publish_speedup(self):
        review = {"summary": "Faster", "outcome": "improvement", "measurementScope": "component CPU",
                  "evidence": ["some-existing-file.json"]}
        result = finalize_review(review, None)
        self.assertEqual(result["outcome"], "inconclusive")
        self.assertEqual(result["measurementScope"], "none")

    def test_reviewer_cannot_promote_an_unchecked_modelled_improvement(self):
        review = {"summary": "Predicted faster", "outcome": "improvement",
                  "measurementScope": "simulation", "evidence": ["model.json"]}
        result = finalize_review(review, None)
        self.assertEqual(result["outcome"], "inconclusive")
        self.assertEqual(result["measurementScope"], "simulation")


if __name__ == "__main__":
    unittest.main()
