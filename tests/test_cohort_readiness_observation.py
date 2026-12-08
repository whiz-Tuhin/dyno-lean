from copy import deepcopy
from itertools import count
from types import SimpleNamespace
import unittest

from experiments.check_cohort_readiness import check_trace
from experiments.vllm_cohort_readiness import ReadinessTrace


def request(attempt, length):
    return SimpleNamespace(request_id=attempt, num_prompt_tokens=length, max_tokens=8, num_preemptions=0)


class CohortReadinessObservationTests(unittest.TestCase):
    def capture(self, *, visits=True):
        trace = ReadinessTrace(visits=visits, clock=count(100).__next__)
        short, long = request("native-a", 256), request("native-b", 1024)
        trace.register(request("warmup", 256), "warmup")
        before = trace.snapshot()
        trace.register(short, "dynamo-a")
        trace.register(long, "dynamo-b")
        scheduler = SimpleNamespace(current_step=1, requests={short.request_id: short, long.request_id: long})
        trace.commit(scheduler, {}, False)
        trace.receive(short, 1, True)
        trace.receive(long, 1, True)
        trace.promote(short, 2)
        trace.promote(long, 2)
        trace.eligible(short, 2, True)
        trace.eligible(long, 2, True)
        trace.eligible(long, 2, True)
        scheduler.current_step = 2
        trace.commit(scheduler, {short.request_id: 1}, False)
        trace.eligible(long, 3, True)
        trace.block_waiting_allocation(3)
        scheduler.current_step = 3
        trace.commit(scheduler, {}, True)
        trace.eligible(long, 4, True)
        scheduler.current_step = 4
        trace.commit(scheduler, {long.request_id: 1}, False)
        after = trace.snapshot()
        trace.register(request("after-window", 256), "after-window")
        offers = {name: {"prompt": [0] * length, "outputTokens": 8}
                  for name, length in (("offer-a", 256), ("offer-b", 1024))}
        frontend = {"offer-a": {"request_id": "dynamo-a"}, "offer-b": {"request_id": "dynamo-b"}}
        return before, after, offers, frontend

    def test_first_eligible_visit_is_fenced_separately_from_first_actual_issue(self):
        before, after, offers, frontend = self.capture()
        result = check_trace(before, after, offers, frontend)
        self.assertEqual(result["coveredOffers"], 2)
        self.assertEqual(result["observations"]["offer-b"]["eligibleStep"], 2)
        self.assertEqual(result["observations"]["offer-b"]["issuedStep"], 4)
        self.assertEqual(after["eligibleVisits"][1], [2, 0, 0, 1, 1, False, False])
        self.assertEqual((result["budgetStopSteps"], result["waitingAllocationBlockedSteps"]), (1, 1))
        self.assertEqual(set(after["attempts"]), {"native-a", "native-b"})

    def test_fence_rejects_missing_swapped_preempted_failed_or_out_of_order_evidence(self):
        before, after, offers, frontend = self.capture(visits=False)
        self.assertEqual(check_trace(before, after, offers, frontend)["visitSteps"], 0)
        variants = {
            "missing receipt": lambda row: row.pop("kvReceived"),
            "wrong Dynamo identity": lambda row: row.update(dynamoId="dynamo-a"),
            "preemption": lambda row: row.update(preemptionsAtFirstIssue=1),
            "failed receipt": lambda row: row.update(failedFence="failed-or-repeated-kv-receipt"),
            "issue before eligibility": lambda row: row.update(firstIssue=[1, 110]),
        }
        for name, mutate in variants.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                broken = deepcopy(after)
                mutate(broken["attempts"]["native-b"])
                check_trace(before, broken, offers, frontend)

    def test_capacity_loss_and_native_attempt_reuse_are_explicit(self):
        trace = ReadinessTrace(visits=True, attempt_limit=1, step_limit=1, clock=count(100).__next__)
        a = request("same-attempt", 256)
        before = trace.snapshot()
        trace.register(a, "dynamo-a")
        trace.register(request("overflow", 256), "overflow")
        trace.receive(request(a.request_id, 256), 1, True)
        trace.commit(SimpleNamespace(current_step=1, requests={}), {}, False)
        trace.commit(SimpleNamespace(current_step=2, requests={}), {}, False)
        after = trace.snapshot()
        self.assertTrue(after["captureDropped"])
        self.assertEqual(after["drops"], {"attemptCapacity": 1, "stepCapacity": 1, "identity": 1, "order": 0})
        with self.assertRaisesRegex(ValueError, "dropped"):
            check_trace(before, after, {}, {})
