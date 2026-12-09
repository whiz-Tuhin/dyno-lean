from pathlib import Path
import tempfile
import unittest

from experiments.generated_kvcr_journal import DEFAULT_LEAN, generated_plans, check_captures


class GeneratedKvcrJournalTests(unittest.TestCase):
    def test_lean_generates_bounded_cross_attachment_cases(self):
        plans = generated_plans(DEFAULT_LEAN)
        self.assertEqual(len(plans), 4)
        self.assertEqual([plan["caseId"] for plan in plans], [
            "kvcr-journal-stock-existing", "kvcr-journal-stock-late",
            "kvcr-journal-shared-invalid-check-existing", "kvcr-journal-shared-invalid-check-late",
        ])
        self.assertEqual(len({tuple(plan["actions"]) for plan in plans}), 2)
        self.assertTrue(all(plan["corruptRecordType"] == 65535 for plan in plans))

    def test_lean_replay_reports_only_the_cached_stock_writer_violation(self):
        plans = generated_plans(DEFAULT_LEAN)
        captures = []
        for plan in plans:
            accepted = plan["caseId"] == "kvcr-journal-stock-existing"
            published = 32 if accepted else 16
            captures.append({
                "plan": plan,
                "readerError": "journal frame has an unknown type: 65535",
                "events": [
                    {"actor": "writer", "event": "seed-published", "accepted": True,
                     "invalid": False, "raised": False, "published": 16, "consumed": 0},
                    {"actor": "reader", "event": "reader-invalidated", "accepted": False,
                     "invalid": True, "raised": True, "published": 16, "consumed": 0},
                    {"actor": "writer", "event": "post-invalidation-publish", "accepted": accepted,
                     "invalid": True, "raised": False, "published": published, "consumed": 0,
                     "publishedBefore": 16},
                ],
            })
        with tempfile.TemporaryDirectory() as directory:
            report = check_captures(DEFAULT_LEAN, captures, Path(directory))
        self.assertEqual((report["status"], report["reason"]),
                         ("rejected", "kvcr_journal_invalidation_checked"))
        rows = {row["caseId"]: row["verdict"] for row in report["details"]["results"]}
        self.assertEqual(rows["kvcr-journal-stock-existing"]["reason"], "publication_after_invalidation")
        self.assertTrue(all(rows[case_id]["status"] == "accepted" for case_id in (
            "kvcr-journal-stock-late", "kvcr-journal-shared-invalid-check-existing",
            "kvcr-journal-shared-invalid-check-late")))


if __name__ == "__main__":
    unittest.main()
