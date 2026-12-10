import unittest

from experiments.analyze_cohort_wait_headroom import COMMAND, recompute
from experiments.audit_glm_c640 import check
from experiments.check_glm_pair_witness import LEAN
from experiments.decode_cohort_packing import ReadyCohort, Timing, choose_cohort, replay


class DecodeCohortPackingTests(unittest.TestCase):
    def test_first_ready_work_precedes_the_larger_cohort(self):
        short = ReadyCohort(1, 90)
        self.assertEqual(choose_cohort(short, ReadyCohort(7), False), (True, "first-ready"))
        self.assertEqual(choose_cohort(short, ReadyCohort(7, 80), True), (False, "first-ready"))
        self.assertEqual(choose_cohort(short, ReadyCohort(7, 90), False), (False, "first-ready"))

    def test_wait_limit_precedes_first_ready_and_empty_cohorts_never_win(self):
        waiting = ReadyCohort(1, skipped_turns=2)
        self.assertEqual(choose_cohort(waiting, ReadyCohort(7, 80), False), (True, "bounded-wait"))
        self.assertEqual(choose_cohort(ReadyCohort(0), waiting, True), (False, "one-ready"))
        self.assertEqual(choose_cohort(ReadyCohort(0), ReadyCohort(0), True), (None, "no-work"))

    def test_packing_is_the_only_change_when_both_cohorts_have_slack(self):
        short, long = ReadyCohort(1), ReadyCohort(4)
        self.assertEqual(choose_cohort(short, long, True), (False, "packing"))
        self.assertEqual(choose_cohort(short, long, True, packing=False), (True, "alternation"))
        self.assertEqual(choose_cohort(long, long, False), (False, "alternation"))

    def test_replay_services_fixed_tokens_and_enforces_wait_limit(self):
        workload = {"requests": [
            {"id": f"offer-{i}", "arrivalUs": i * 25_000,
             "inputTokens": (64, 256, 512, 1024)[i % 4], "outputTokens": 8}
            for i in range(80)
        ]}
        timing = Timing(5_000, 15_000, 400, 32_000, 16, 12_000)
        control = replay(workload, timing, "first-ready")
        packed = replay(workload, timing, "bounded-packing")
        self.assertEqual(packed, replay(workload, timing, "bounded-packing"))
        self.assertEqual(control["producedTokens"], 640)
        self.assertEqual(packed["producedTokens"], 640)
        self.assertLessEqual(packed["maxSkippedTurns"], 2)
        self.assertGreater(packed["packingOverrides"], 0)

    @unittest.skipUnless(LEAN.is_file(), "build the Lean CLI to check the serving bound")
    def test_wait_removal_preserves_inter_token_gaps_and_only_credits_observed_eligible_waits(self):
        limits = {"ttftUs": 100, "meanItlUs": 10, "responseUs": 200}
        reached = {"inputTokens": 64, "outputTokens": 8, "firstTokenUs": 110, "tokenSpanUs": 70,
                   "responseUs": 210, "opposingWaitUs": 20, "shortBehindEager": True}
        rows = [reached, {**reached, "inputTokens": 65, "tokenSpanUs": 71},
                {**reached, "inputTokens": 1024, "shortBehindEager": False}]
        args = {"schemaVersion": 1, "kind": "cohort-wait-upper-bound", "limits": limits, "arms": [rows]}
        result = check(LEAN, args, "accepted", command=COMMAND)["details"]["arms"][0]
        for scenario, expected in (("observed", 0), ("shortBehindEager", 1), ("everyOpposingWait", 2)):
            self.assertEqual(result[scenario], recompute(rows, limits, scenario))
            self.assertEqual(result[scenario]["goodput"], expected)
        self.assertEqual(result["everyOpposingWait"]["remainingMissesByInputTokens"], [{"inputTokens": 65, "misses": 1}])
        rows[0]["opposingWaitUs"] = 111
        self.assertEqual(check(LEAN, args, "rejected", command=COMMAND)["reason"], "invalid_cohort_wait_budget")
