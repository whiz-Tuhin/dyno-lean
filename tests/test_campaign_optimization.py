import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import campaign_loop
from experiments.campaign_loop import finalize_review
from experiments.campaign_optimization import RepeatedBenchmark, evaluate, reject_repeated_benchmark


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

    def test_only_a_retained_identical_measurement_is_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first"
            (first / "benchmark").mkdir(parents=True)
            current = Path(directory) / "current"
            current.mkdir()
            index = first / "optimization.json"
            index.write_text(json.dumps({"benchmarkIdentity": "same-measurement"}))
            reject_repeated_benchmark(current, "same-measurement")
            (first / "benchmark/results.json").write_text("{}")
            reject_repeated_benchmark(current, "other-measurement")
            with self.assertRaises(RepeatedBenchmark) as raised:
                reject_repeated_benchmark(current, "same-measurement")
            self.assertEqual(raised.exception.receipt, index)

    def test_one_portfolio_check_does_not_spend_the_entire_experiment_tick(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            with (
                patch.object(campaign_loop.campaign_serving, "next_job", return_value=None),
                patch.object(campaign_loop.campaign_portfolio, "next_track", return_value="scala"),
                patch.object(campaign_loop.campaign_portfolio, "run_track", return_value={"status": "completed"}) as track,
                patch.object(campaign_loop, "show_status"),
                patch.object(campaign_loop, "prepare_component_checkout", side_effect=OSError("preflight reached")) as preflight,
                patch.object(campaign_loop, "diagnose_failure", return_value={}),
            ):
                self.assertEqual(campaign_loop.run_round(state), 0)
                track.assert_called_once_with("scala", state)
                preflight.assert_called_once()
                result = json.loads(next((state / "runs").glob("*/result.json")).read_text())
                self.assertEqual(result["summary"], "preflight reached")

    def test_incomplete_executor_history_does_not_stop_the_next_round(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            previous = state / "runs" / "previous"
            previous.mkdir(parents=True)
            (previous / "result.json").write_text('{"outcome":"inconclusive"}')
            (previous / "executor.json").write_text("")
            with (
                patch.object(campaign_loop.campaign_serving, "next_job", return_value=None),
                patch.object(campaign_loop.campaign_portfolio, "next_track", return_value=None),
                patch.object(campaign_loop, "show_status"),
                patch.object(campaign_loop, "prepare_component_checkout", side_effect=OSError("preflight reached")) as preflight,
                patch.object(campaign_loop, "diagnose_failure", return_value={}),
            ):
                self.assertEqual(campaign_loop.run_round(state), 0)
                preflight.assert_called_once()
                self.assertEqual((previous / "executor.json").read_text(), "")

    def test_designer_can_hold_a_round_before_starting_an_executor(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            previous = state / "runs" / "previous"
            previous.mkdir(parents=True)
            (previous / "result.json").write_text('{"outcome":"inconclusive"}')
            diagnosis = {"outcome": "inconclusive", "summary": "Prior attempt stopped during its compatibility check.",
                         "nextExperiment": "Replay the untouched c504 fixture."}
            (previous / "failure.json").write_text(json.dumps({"diagnosis": diagnosis}))
            plan = {"summary": "The exact baseline image is unavailable.", "measurementScope": "none",
                    "outcome": "inconclusive", "evidence": ["preflight.json"],
                    "nextExperiment": "Recheck the pinned image on the target cluster.", "optimization": None}
            with (
                patch.object(campaign_loop.campaign_serving, "next_job", return_value=None),
                patch.object(campaign_loop.campaign_portfolio, "next_track", return_value=None),
                patch.object(campaign_loop, "show_status"),
                patch.object(campaign_loop, "prepare_component_checkout", return_value=state),
                patch.object(campaign_loop, "snapshot"),
                patch.object(campaign_loop.subprocess, "check_output", return_value="codex test"),
                patch.object(campaign_loop, "run_role", side_effect=[RuntimeError("source-reader timed out"), plan]) as roles,
            ):
                self.assertEqual(campaign_loop.run_round(state), 0)
            self.assertEqual([call.args[0] for call in roles.call_args_list], ["source-reader", "designer"])
            self.assertIn(diagnosis["nextExperiment"], roles.call_args_list[1].args[3])
            self.assertIn("source-reader timed out", roles.call_args_list[1].args[3])
            result = json.loads(next((state / "runs").glob("20*/result.json")).read_text())
            self.assertEqual({k: result[k] for k in plan}, plan)
            self.assertTrue(result["finishedAt"])

    def test_skeptic_can_hold_a_designer_approved_round_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            plan = {"summary": "Try overlapping two peer reads.", "outcome": "verified", "optimization": None}
            objection = {"summary": "The observations cannot distinguish transfer wait from slot wait.",
                         "outcome": "inconclusive", "measurementScope": "none", "optimization": None,
                         "evidence": ["native-receipt.json"], "nextExperiment": "Join slot-ready and read events."}
            with (
                patch.object(campaign_loop.campaign_serving, "next_job", return_value=None),
                patch.object(campaign_loop.campaign_portfolio, "next_track", return_value=None),
                patch.object(campaign_loop, "show_status"),
                patch.object(campaign_loop, "prepare_component_checkout", return_value=state),
                patch.object(campaign_loop, "snapshot"),
                patch.object(campaign_loop.subprocess, "check_output", return_value="codex test"),
                patch.object(campaign_loop, "run_role", side_effect=[{}, plan, objection]) as roles,
            ):
                self.assertEqual(campaign_loop.run_round(state), 0)
            self.assertEqual([call.args[0] for call in roles.call_args_list], ["source-reader", "designer", "skeptic"])
            result = json.loads(next((state / "runs").glob("20*/result.json")).read_text())
            self.assertEqual({key: result[key] for key in objection}, objection)
            self.assertTrue(result["finishedAt"])


if __name__ == "__main__":
    unittest.main()
