import hashlib
import json
from pathlib import Path
from subprocess import TimeoutExpired
import tempfile
from threading import Barrier, Lock
import unittest
from unittest.mock import patch

from experiments import campaign_review


class CampaignReviewRolesTest(unittest.TestCase):
    def setUp(self):
        scratch = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(scratch) / "repo"
        self.state = Path(scratch) / "state"
        self.checkout = self.state / "review-checkout"
        tracked = self.root / "experiments"
        self.notes = self.write(tracked / "ROUTER-CAMPAIGN.md")
        self.measured = self.write(tracked / "results" / "engine-codesign-replay.json", "{}")
        self.scout = self.write(self.state / "scouting" / self.notes.name)
        self.agent = self.write(self.state / "runs" / "old-round" / "result.json", "{}")
        self.inputs = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (self.notes, self.measured, self.scout, self.agent)
        }
        loop = campaign_review.campaign_loop
        self.enterContext(patch.object(loop, "ROOT", self.root))
        self.enterContext(patch.object(campaign_review, "review_inputs", return_value=[Path(p) for p in self.inputs]))
        self.enterContext(patch.object(campaign_review.collect_loaded_decode_readiness, "collect"))
        self.checkout_for = self.enterContext(patch.object(loop, "checkout_for", return_value=self.checkout))
        self.enterContext(patch.object(loop, "refresh_checkout"))
        self.git = self.enterContext(patch.object(loop, "git", side_effect=self.git_result))
        self.specification = {
            "summary": "one matched comparison",
            "measurementScope": "none",
            "outcome": "inconclusive",
            "evidence": [str(self.measured)],
            "nextExperiment": "record a reversed crossover with fixed offers",
            "optimization": None,
        }

    def write(self, path, value="test"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
        return path

    def git_result(self, directory, *args):
        if args[0] == "status":
            return ""
        if directory == self.checkout / "vendor/dynamo" or args[-1] == "HEAD:vendor/dynamo":
            return "dynamo-pin\n"
        return "framework-pin\n"

    def latest(self):
        return json.loads((self.state / "reviews" / "latest.json").read_text())

    def archive_map(self, role, directory):
        root = directory if role == "reviewer" else directory.parents[1]
        return {original: archived for archived, original in json.loads((root / "source-index.json").read_text()).items()}

    def result_for(self, role, _checkout, directory, _instruction, source=None):
        source = str(self.measured if source is None else source)
        return {**self.specification, "evidence": [self.archive_map(role, directory)[source]]}

    def test_synthesis_sees_a_checked_prerequisite_even_when_specialists_do_not_cite_it(self):
        track = campaign_review.collect_glm_nixl_native_drain.PAIR_WITNESS_TRACKER
        job_id = "37"
        payload = {"kind": track, "scope": "native GPU fixture", "bindingSha256": "a" * 64,
                   "pairWitness": {"overlap": {"observedPendingPairs": 6}}}
        receipt = self.write(self.state / track / job_id / "result.json", json.dumps(payload))
        sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
        tracker = self.write(self.state / f"{track}.json", json.dumps({
            "jobId": job_id, "state": "COMPLETED", "collection": "checked", "resultSha256": "stale",
        }))
        self.inputs[str(receipt)] = sha
        self.enterContext(patch.object(campaign_review, "review_inputs", return_value=[Path(p) for p in self.inputs]))
        self.assertEqual(campaign_review.checked_prerequisites(self.state, self.inputs), set())
        tracker.write_text(tracker.read_text().replace("stale", sha))
        self.write(self.state / "reviews" / "latest.json", '{"nextExperiment":"Wait for job 37."}')

        def run_role(role, checkout, directory, instruction):
            if role == "reviewer":
                brief = json.loads((directory / "synthesis-input.json").read_text())
                archived = self.archive_map(role, directory)[str(receipt)]
                self.assertEqual(brief["checkedPrerequisites"], [archived])
                self.assertEqual(brief["primaryEvidence"][archived]["excerpt"]["pairWitness"], payload["pairWitness"])
                self.assertEqual(brief["previousDecision"]["nextExperiment"], "Wait for job 37.")
                return self.result_for(role, checkout, directory, instruction, source=receipt)
            return self.result_for(role, checkout, directory, instruction)

        with patch.object(campaign_review.campaign_loop, "run_role", side_effect=run_role):
            self.assertEqual(campaign_review.run(self.state), 0)

    def test_two_areas_can_run_concurrently_and_one_failure_keeps_a_receipt(self):
        both_active = Barrier(2, timeout=5)
        lock = Lock()
        active = set()
        seen = []
        peak = 0

        def run_role(role, checkout, directory, instruction):
            nonlocal peak
            self.assertEqual(checkout, self.checkout)
            with lock:
                seen.append(role)
                active.add(role)
                peak = max(peak, len(active))
            try:
                raw = json.loads((directory / "input.json").read_text())
                copies = self.archive_map(role, directory)
                if role == "reviewer":
                    self.assertEqual(active, {"reviewer"})
                    self.assertEqual(raw, {copies[source]: checksum for source, checksum in self.inputs.items()})
                    areas = json.loads((directory / "areas.json").read_text())
                    for entry in areas.values():
                        self.assertTrue((directory / entry["receipt"]).is_file())
                    self.assertIn(str(directory / "areas.json"), instruction)
                else:
                    expected = [self.measured, self.notes] if role == "serving" else [self.measured]
                    self.assertEqual(raw, {copies[str(path)]: self.inputs[str(path)] for path in expected})
                    self.assertIn(f"prompts/playbooks/{role}.md", instruction)
                    if role in {"modelling", "kernels"}:
                        both_active.wait()
                    if role == "kernels":
                        raise TimeoutExpired("codex", 1)
                return self.result_for(role, checkout, directory, instruction)
            finally:
                with lock:
                    active.remove(role)

        with patch.object(campaign_review.campaign_loop, "run_role", side_effect=run_role):
            self.assertEqual(campaign_review.run(self.state), 0)
        self.checkout_for.assert_called_once_with(self.state, "review-checkout")
        self.assertCountEqual(seen, ["modelling", "kernels", "serving", "reviewer"])
        self.assertEqual(seen[-1], "reviewer")
        self.assertEqual(peak, 2)

        latest = self.latest()
        self.assertEqual(latest["inputs"], self.inputs)
        self.assertEqual(latest["revision"], {"frameworkRevision": "framework-pin", "dynamoRevision": "dynamo-pin"})
        self.assertEqual(latest["areas"]["kernels"], {"status": "failed", "receipt": "areas/kernels/error.json"})
        for role in ("modelling", "serving"):
            self.assertEqual(latest["areas"][role], {"status": "completed", "receipt": f"areas/{role}/result.json"})
        directory = self.state / "reviews" / latest["round"]
        error = json.loads((directory / latest["areas"]["kernels"]["receipt"]).read_text())
        self.assertEqual(error["type"], "TimeoutExpired")
        for key, value in self.specification.items():
            if key == "evidence":
                self.assertEqual(latest[key], [self.archive_map("reviewer", directory)[str(self.measured)]])
            else:
                self.assertEqual(latest[key], value)

    def test_rechecks_a_legacy_receipt_once_then_deduplicates_unchanged_evidence(self):
        self.write(self.state / "reviews" / "latest.json", json.dumps({"inputs": self.inputs}))
        with patch.object(campaign_review.campaign_loop, "run_role", side_effect=self.result_for) as call:
            self.assertEqual(campaign_review.run(self.state), 0)
            first = self.latest()
            self.assertEqual(call.call_count, 4)
            self.assertEqual(campaign_review.run(self.state), 0)
            self.assertEqual(call.call_count, 4)
            self.assertEqual(self.latest(), first)
            self.measured.write_text('{"updated":true}')
            self.assertEqual(campaign_review.run(self.state), 0)
            self.assertEqual(call.call_count, 8)
            self.assertNotEqual(self.latest()["inputs"], first["inputs"])

    def test_out_of_scope_citations_are_retained_as_a_failed_area(self):
        def run_role(role, checkout, directory, instruction):
            if role == "modelling":
                return self.result_for(role, checkout, directory, instruction, source=self.scout)
            return self.result_for(role, checkout, directory, instruction)

        with patch.object(campaign_review.campaign_loop, "run_role", side_effect=run_role):
            self.assertEqual(campaign_review.run(self.state), 0)
        latest = self.latest()
        result = latest["areas"]["modelling"]
        self.assertEqual(result["status"], "failed")
        error = json.loads((self.state / "reviews" / latest["round"] / result["receipt"]).read_text())
        self.assertIn("outside its input manifest", error["message"])
        self.assertEqual(latest["areas"]["serving"]["status"], "completed")

    def test_manifest_citation_with_markdown_is_normalized(self):
        citation = f"The checked comparison qualified. [Receipt]({self.measured}:12)"
        self.assertEqual(campaign_review.area_citations([citation], self.inputs), [str(self.measured)])
        with self.assertRaisesRegex(ValueError, "outside its input manifest"):
            campaign_review.area_citations([f"{citation} [Other](/tmp/unassigned.json)"], self.inputs)

    def test_changed_live_source_keeps_the_review_of_the_archived_evidence(self):
        def run_role(role, checkout, directory, instruction):
            if role == "reviewer":
                self.measured.write_text('{"arrived_during_review":true}')
            return self.result_for(role, checkout, directory, instruction)

        with patch.object(campaign_review.campaign_loop, "run_role", side_effect=run_role):
            self.assertEqual(campaign_review.run(self.state), 0)
        latest = self.latest()
        self.assertTrue(latest["evidenceChangedDuringReview"])
        self.assertEqual(latest["inputs"], self.inputs)
        self.assertEqual(Path(latest["evidence"][0]).read_text(), "{}")

    def test_in_flight_hardware_keeps_a_checked_arm_while_its_pair_is_collecting(self):
        prefix = campaign_review.collect_early_receive.GUARDED_GRAPH_COHORT
        abba = {"jobId": "10", "state": "COMPLETED", "collection": "checked", "sequence": "abba"}
        baab = {"jobId": "11", "state": "COMPLETED", "collection": "pending", "sequence": "baab"}
        self.write(self.state / f"{prefix}abba.json", json.dumps({**abba, "updatedAt": "clock tick"}))
        tracker = self.write(self.state / f"{prefix}baab.json", json.dumps(baab))
        self.assertEqual(campaign_review.hardware_in_flight(self.state), {prefix.removesuffix("-"): [abba, baab]})
        tracker.write_text(json.dumps({**baab, "collection": "checked"}))
        self.assertEqual(campaign_review.hardware_in_flight(self.state), {})

    def test_changed_archive_leaves_the_previous_review_in_place(self):
        previous = {"summary": "previous completed review"}
        self.write(self.state / "reviews" / "latest.json", json.dumps(previous))

        def run_role(role, checkout, directory, instruction):
            if role == "reviewer":
                archived = Path(self.archive_map(role, directory)[str(self.measured)])
                archived.chmod(0o600)
                archived.write_text('{"tampered":true}')
            return self.result_for(role, checkout, directory, instruction)

        with patch.object(campaign_review.campaign_loop, "run_role", side_effect=run_role):
            self.assertEqual(campaign_review.run(self.state), 1)
        self.assertEqual(self.latest(), previous)
        status = json.loads((self.state / "reviews" / "status.json").read_text())
        self.assertEqual(status["state"], "failed")

    def test_area_packet_prefers_related_distinct_receipts_and_omits_raw_records(self):
        results = self.root / "experiments" / "results"
        reference = self.write(results / "gb300-trtllm-reference-123.json",
                               '{"references": {"case": "digest"}, "observations": 2, "raw": ["private input"]}')
        duplicate = self.write(self.state / "gb300-trtllm-reference" / "123" / "checked" / "results.json",
                               reference.read_text())
        rubin = self.write(results / "vera-rubin-long-context-456.json", '{"verified":true}')
        sglang = self.write(results / "gb300-sglang-loaded-789.json", '{"qualityReferenceComplete":true}')
        paths = [rubin, duplicate, reference, sglang]
        digests = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        selected = campaign_review.area_evidence("kernels", self.state, paths, digests)
        self.assertIn(selected[0], (reference, duplicate))
        self.assertEqual(selected[1], sglang)
        self.assertEqual(campaign_review.receipt_summary(selected[0]),
                         {"referencesCount": 1, "observations": 2, "arms": {}})

    def test_rejects_unpinned_checkout_before_dispatch(self):
        self.git.side_effect = lambda directory, *args: (
            "wrong-parent-pin\n" if args[-1] == "HEAD:vendor/dynamo" else self.git_result(directory, *args)
        )
        with patch.object(campaign_review.campaign_loop, "run_role") as call:
            self.assertEqual(campaign_review.run(self.state), 1)
            call.assert_not_called()
        status = json.loads((self.state / "reviews" / "status.json").read_text())
        self.assertEqual(status["state"], "failed")
        self.assertFalse((self.state / "reviews" / "latest.json").exists())


if __name__ == "__main__":
    unittest.main()
