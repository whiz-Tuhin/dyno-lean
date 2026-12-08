"""Offline route attribution depends on completed dispatches and both worker roles."""

import json
import subprocess
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path

from dynosim.capture import sha256
from experiments import collect_conditional_trial as collector
from experiments.check_conditional_routes import attribution, frontend_dispatches, verify_meter


class ConditionalRoutesTest(unittest.TestCase):
    roles = {"prefill": 17, "decode": 39}

    def test_registered_remote_and_bypass_are_distinct(self):
        split = dict(prefill_worker_id=17, prefill_dp_rank=0, decode_worker_id=39, decode_dp_rank=0)
        direct = dict(decode_worker_id=39, decode_dp_rank=0)
        self.assertEqual(attribution(split, self.roles, None), "remote")
        self.assertEqual(attribution(direct, self.roles, (39, 0)), "bypass")
        for record, decision in ((split, (39, 0)), (direct, None), (direct, (17, 0)),
                                 ({**split, "prefill_worker_id": 39, "decode_worker_id": 17}, None)):
            with self.assertRaises(ValueError):
                attribution(record, self.roles, decision)

    def test_default_info_attempts_and_selection_are_different(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "frontend.log"
            bypass = "Conditional disagg routing to decode worker request_id=direct worker_id=39 dp_rank=0"
            complete = ('route request completed request.outcome="success" request_id=direct dp_rank=0 '
                        'phase=Decode worker_id=39 request.attempt=0 migration.is_retry=false x_request_id="offer"')
            preview = 'Selected worker request_id="direct" worker_id=17 dp_rank=0'
            path.write_text(f"{preview}\n{bypass} request_id=direct\n{complete}\n")
            decisions, dispatch = frontend_dispatches(path)
            self.assertEqual(decisions, {"direct": (39, 0)})
            self.assertEqual(dispatch["direct"], [("Decode", (39, 0), "success", "0", "false", "offer")])
            for line in (bypass, complete + " request_id=other"):
                path.write_text(bypass + "\n" + line + "\n")
                with self.assertRaises(ValueError):
                    frontend_dispatches(path)

    def test_mixed_computation_reconciles_on_the_registered_workers(self):
        def metrics(worker, local, remote, completed):
            labels = f'worker_id="{worker:x}"'
            return (f'vllm:prompt_tokens_by_source_total{{{labels},source="local_compute"}} {local}\n'
                    f'vllm:prompt_tokens_by_source_total{{{labels},source="external_kv_transfer"}} {remote}\n'
                    f'vllm:nixl_xfer_time_seconds_count{{{labels}}} {completed}\n'
                    f'vllm:nixl_num_failed_transfers_total{{{labels}}} 0\n')

        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            for idx, worker in enumerate((39, 17)):
                (directory / f"worker-{idx}-before.prom").write_text(metrics(worker, 0, 0, 0))
            (directory / "worker-0-after.prom").write_text(metrics(39, 256, 64, 1))
            (directory / "worker-1-after.prom").write_text(metrics(17, 64, 0, 0))
            counts = {"remote": 1, "bypass": 1}
            self.assertEqual(verify_meter(directory, self.roles, counts, {"remote": 64, "bypass": 256})
                             ["decode"]["transfers"], 1)
            with self.assertRaises(ValueError):
                verify_meter(directory, self.roles, counts, {"remote": 256, "bypass": 64})

    def test_collector_polls_one_job_and_handles_a_retained_receipt_idempotently(self):
        with tempfile.TemporaryDirectory() as d:
            state = Path(d)
            stage = state / "stage"
            stage.mkdir()
            (stage / "baab.json").write_bytes(b"plan")
            (stage / "inputs.sha256").write_bytes(b"manifest")
            plan, manifest = sha256(b"plan"), sha256(b"manifest")
            tracker = state / collector.REPEAT_TRACKER
            job_id = "4242"
            tracker.write_text(json.dumps({"planSha256": plan, "inputsManifestSha256": manifest,
                                           "jobId": job_id, "sequence": "baab",
                                           "collection": "pending", "staging": str(stage)}))
            trials = {**collector.TRIALS, "baab": (collector.REPEAT_TRACKER, plan)}
            with patch.object(collector, "MANIFEST", manifest), patch.object(collector, "TRIALS", trials):
                status = subprocess.CompletedProcess([], 0, stdout=f"{job_id}|RUNNING|0:0\n")
                with patch.object(collector.subprocess, "run", return_value=status) as poll:
                    collector.collect(state)
                    self.assertEqual(json.loads(tracker.read_bytes())["state"], "RUNNING")
                    self.assertIn(job_id, poll.call_args.args[0][-1])
                checked = state / collector.EXPERIMENT / job_id / "checked"
                checked.mkdir()
                receipt = {"kind": "gb300-conditional-route-trial", "slurmJobId": job_id, "planSha256": plan,
                           "sequence": "baab", "bothBranchesInEachCandidate": False, "positiveInBothOrders": False,
                           "pairedDifferences": [], "serving": {"arms": dict.fromkeys(("baseline", "routerOnly", "joint", "engineOnly")),
                           "leanVerdict": {"reason": "replicated_router_ledgers_conform", "status": "accepted"}}}
                (checked / "results.json").write_text(json.dumps(receipt))
                misbound = {**receipt, "sequence": "abba"}
                (checked / "results.json").write_text(json.dumps(misbound))
                with self.assertRaisesRegex(ValueError, "sealed conditional routing"):
                    collector.collect_trial(state, "baab", tracker, plan)
                (checked / "results.json").write_text(json.dumps(receipt))
                with patch.object(collector.subprocess, "run") as poll:
                    collector.collect(state)
                    first = tracker.read_bytes()
                    collector.collect(state)
                    poll.assert_not_called()
                    self.assertEqual(tracker.read_bytes(), first)
                    self.assertEqual(json.loads(first)["collection"], "checked")


if __name__ == "__main__":
    unittest.main()
