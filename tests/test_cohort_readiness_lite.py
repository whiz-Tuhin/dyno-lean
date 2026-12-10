from copy import deepcopy
from itertools import count
from types import SimpleNamespace
import unittest

from experiments.check_cohort_readiness import check_first_token_path, check_pair
from experiments.check_glm_pair_witness import LEAN
from experiments.collect_cohort_readiness import compact_pair
from experiments.vllm_cohort_readiness_lite import FORMAT, LiteReadinessTrace, check_lite_trace


def native(name="native-a"):
    return SimpleNamespace(request_id=name, num_prompt_tokens=256, max_tokens=8, num_preemptions=0)


class CohortReadinessLiteTests(unittest.TestCase):
    def fixture(self):
        clock = count(100)
        trace = LiteReadinessTrace(clock=clock.__next__)
        request = native()
        before = trace.snapshot()
        trace.register(request, "dynamo-a")
        trace.receive(request, 1, True)
        trace.waiting_eligible(request, 2)
        trace.waiting_eligible(request, 3)
        scheduler = SimpleNamespace(current_step=3, requests={request.request_id: request})
        trace.commit_new(scheduler, [request], {request.request_id: 1, "other-running-request": 1})
        after = trace.snapshot()
        trace.waiting_eligible(request, 4)
        self.assertEqual(next(clock), 104)
        return before, after, {"offer-a": {"prompt": [0] * 256, "outputTokens": 8}}, {
            "offer-a": {"request_id": "dynamo-a"}}

    def test_two_clocks_per_attempt_and_repeated_visits_do_not_replace_the_first(self):
        before, after, selected, frontend = self.fixture()
        result = check_lite_trace(before, after, selected, frontend)
        self.assertEqual(result, {"coveredOffers": 1, "observations": {"offer-a": {"promptTokens": 256,
                         "eligibleStep": 2, "issuedStep": 3, "eligibilityToFirstIssueUs": .001}}})
        self.assertEqual(after["attempts"]["native-a"]["kvReceiptStep"], 1)
        self.assertEqual(after["drops"], {"attemptCapacity": 0, "identity": 0, "order": 0})

    def test_incomplete_cross_window_and_late_receipt_fences_fail_closed(self):
        before, after, offers, frontend = self.fixture()
        for mutation in ({"kvReceiptStep": 2}, {"firstIssue": None}, {"waitingEligible": (2, 99)},
                         {"failedFence": "retry"}):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                changed = deepcopy(after)
                changed["attempts"]["native-a"].update(mutation)
                check_lite_trace(before, changed, offers, frontend)

    def test_wrong_object_and_excess_attempts_are_explicit_drops(self):
        trace = LiteReadinessTrace(attempt_limit=1, clock=count(100).__next__)
        request = native()
        trace.snapshot()
        trace.register(request, "dynamo-a")
        trace.register(native("other"), "dynamo-b")
        trace.receive(native(request.request_id), 1, True)
        result = trace.snapshot()
        self.assertTrue(result["captureDropped"])
        self.assertEqual(result["drops"], {"attemptCapacity": 1, "identity": 1, "order": 0})

    @unittest.skipUnless(LEAN.is_file(), "build the Lean CLI to check the native first-token path")
    def test_first_token_path_joins_native_boundaries_to_the_same_exact_client_token(self):
        trace = LiteReadinessTrace(clock=count(100_000, 1000).__next__, first_token_path=True)
        request = native()
        request.num_prompt_tokens = 1024
        before = trace.snapshot()
        trace.register(request, "dynamo-a")
        trace.publish({"native-a"}, set())
        trace.receive(request, 1, True)
        trace.waiting_eligible(request, 2)
        scheduler = SimpleNamespace(current_step=2, requests={"native-a": request})
        trace.commit_new(scheduler, [request], {"native-a": 1})
        trace.model_result(SimpleNamespace(req_ids=["native-a"], sampled_token_ids=[[15]]), {"native-a": 1})
        outputs = SimpleNamespace(outputs=[SimpleNamespace(request_id="native-a", new_token_ids=[15])])
        trace.output_boundary(outputs, "queuedNs")
        trace.output_boundary(outputs, "socketNs")
        trace.output_boundary(outputs, "socketNs")
        after = trace.snapshot()
        offers = {"offer-a": {"prompt": [0] * 1024, "outputTokens": 8}}
        frontend = {"offer-a": {"request_id": "dynamo-a"}}
        capture = {"clockDomain": before["clockDomain"], "originMonotonicNs": 100_000,
                   "outcomes": [{"id": "offer-a", "arrivalUs": 0, "firstTokenUs": 8, "tokenIds": [15]}]}
        result = check_first_token_path(before, after, offers, frontend, capture, 7)
        self.assertEqual(result["leanVerdict"]["status"], "accepted")
        self.assertEqual(result["intervals"]["overTtftTarget"]["offers"], 1)
        self.assertEqual(result["intervals"]["all"]["p95Us"]["issueToResult"], 1)
        self.assertEqual(result["samples"][0]["socketNs"], 107_000)
        changed = deepcopy(capture)
        changed["outcomes"][0]["tokenIds"] = [16]
        with self.assertRaisesRegex(ValueError, "invalid_cohort_first_token_path"):
            check_first_token_path(before, after, offers, frontend, changed, 7)
        with self.assertRaisesRegex(ValueError, "matching monotonic clock domain"):
            check_first_token_path(before, after, offers, frontend, {**capture, "clockDomain": {"foreign": True}}, 7)
        after["attempts"]["native-a"]["firstTokenPath"].pop("publishedNs")
        with self.assertRaisesRegex(ValueError, "lacks a complete native first-token path"):
            check_first_token_path(before, after, offers, frontend, capture, 7)

    def test_cohort_perturbation_blocks_the_lite_pair_even_with_flat_aggregate_metrics(self):
        metrics = {"goodput": 200, "p95TtftUs": 100, "p95MeanItlUs": 200, "p95ResponseUs": 300}
        trace = {"observations": {"s": {"promptTokens": 256, "eligibilityToFirstIssueUs": 1},
                                  "l": {"promptTokens": 1024, "eligibilityToFirstIssueUs": 1}}}

        def allocation(job, order):
            entry = {**metrics, "clientCohorts": {"short": dict(metrics), "long": dict(metrics)}}
            return {"traceFormat": FORMAT, "workloadSha256": "test", "gpuUuids": [job],
                    "allocation": {"slurmJobId": job, "order": order},
                    "calibration": {arm: deepcopy(entry) for arm in ("baseline", "routerOnly")},
                    "comparison": {arm: {**deepcopy(entry), "probeOn": arm in ("engineOnly", "joint"),
                                         "issueTrace": trace if arm in ("engineOnly", "joint") else None}
                                   for arm in order}}

        abba = allocation("1", ["baseline", "engineOnly", "joint", "routerOnly"])
        baab = allocation("2", ["engineOnly", "baseline", "routerOnly", "joint"])
        self.assertEqual(check_pair(abba, baab)["status"], "checked_observation")
        abba["comparison"]["engineOnly"]["clientCohorts"]["short"]["p95TtftUs"] += 1
        pair = check_pair(abba, baab)
        self.assertEqual(pair["status"], "probe_perturbed_workload")
        self.assertTrue(pair["clientCohorts"]["long"]["withinControls"])
        self.assertFalse(pair["clientCohorts"]["short"]["withinControls"])
        compact = compact_pair(pair)
        self.assertEqual(compact["timing"]["all"]["p95Us"], {"eligibilityToFirstIssueUs": 1})
