import unittest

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
