import copy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from experiments.audit_glm_c640 import PROFILE, PROFILE_WINDOW, check
from experiments.check_glm_c640_serving_result import normalize_arm, profile_counts
from experiments.glm_agentx_send_capture import KIND as HTTP_KIND, PHASE_KIND
from experiments.glm_c640_arrival_replay import COMMAND as ARRIVAL_REPLAY, arrival_chains, recompute
from experiments.glm_fixed_offers import PlannedOffer, audit_observed_sends, check_sends, phase_origins, read_plan
from experiments.pin_glm_rubin_dataset import MARKER, WORKLOAD, install
from experiments.prepare_glm_rubin_overlap import ALLOCATION, PACKET_KIND


ROOT = Path(__file__).resolve().parents[1]
LEAN = ROOT / ".lake/build/bin/dyno-lean"


def comparison():
    arms = []
    for index, (mode, ttft) in enumerate(((0, 8500), (1, 8000), (1, 8020), (0, 8550))):
        arms.append({
            "jobId": str(index + 1), "overlapMode": mode, "overlappedPeerPairs": mode * 20,
            "contractSha256": "1" * 64, "gpuInventorySha256": "2" * 64,
            "overlayManifestSha256": "3" * 64, "clientExportSha256": str(index + 4) * 64,
            "concurrency": 640, "gpuCount": 48, "completed": 200, "errors": 0, "warmup": 20, "records": 220,
            "durationNs": 3600 * 10**9, "ttftP90Ns": ttft * 10**6, "itlP90Ns": 5 * 10**6,
            "outputTokens": 20_000, "qualifiedRequests": 180, "evaluation": [{"id": "case-0", "passed": True}],
            "matchedOffers": {"planSha256": "8" * 64, "sendReceiptSha256": str(index + 1) * 64,
                              "matchedOffers": 220, "sendToleranceNs": 10_000_000, "maxSendDeviationNs": 1_000_000},
        })
    return {"schemaVersion": 1, "kind": "glm-serving-overlap", "arms": arms, "goodputContractSha256": "8" * 64}


@unittest.skipUnless(LEAN.is_file(), "run lake build to exercise the comparator")
class GlmServingPairTest(unittest.TestCase):
    def verify(self, request):
        with tempfile.TemporaryDirectory(prefix="glm-overlap-test-") as directory:
            path = Path(directory) / "arms.json"
            path.write_text(json.dumps(request))
            run = subprocess.run([str(LEAN), "check-glm-serving-overlap", str(path)], capture_output=True, text=True, timeout=20)
        return run.returncode, json.loads(run.stdout)

    def test_score_requires_a_gain_in_both_adjacent_pairs(self):
        request = comparison()
        code, verdict = self.verify(request)
        self.assertEqual((code, verdict["reason"]), (0, "glm_overlap_serving_gain_checked"))
        self.assertTrue(verdict["details"]["fixedOffersChecked"])
        self.assertEqual(verdict["details"]["serialTtftP90SpreadNs"], 50 * 10**6)
        self.assertEqual([row["ttftChangeNs"] for row in verdict["details"]["pairs"]], [-500 * 10**6, -530 * 10**6])
        request["arms"][2]["ttftP90Ns"] = 8520 * 10**6
        code, verdict = self.verify(request)
        self.assertEqual((code, verdict["status"]), (3, "inconclusive"))
        self.assertFalse(verdict["details"]["pairs"][1]["checks"]["ttftBeyondControlSpread"])

    def test_balanced_order_rejects_a_middle_only_ttft_dip(self):
        request = comparison()
        request["requireBalancedOrder"] = True
        for index, arm in enumerate(request["arms"]):
            arm["measuredWindow"] = {"startNs": 2 * index, "endNs": 2 * index + 1}
        code, verdict = self.verify(request)
        self.assertEqual((code, verdict["status"], verdict["details"]["balancedOrderChecked"]), (3, "inconclusive", False))

        reverse = copy.deepcopy(request["arms"])
        for instant, index in enumerate((1, 0, 3, 2), 5):
            reverse[index].update(jobId=str(30 + index), clientExportSha256=chr(97 + index) * 64,
                                  measuredWindow={"startNs": 2 * instant, "endNs": 2 * instant + 1})
            reverse[index]["matchedOffers"]["sendReceiptSha256"] = chr(97 + index) * 64
        request["reverseArms"] = reverse
        code, verdict = self.verify(request)
        self.assertEqual((code, verdict["status"], verdict["details"]["balancedOrderChecked"]), (0, "accepted", True))

        for arm, changes in (
                (1, {"measuredWindow": reverse[0]["measuredWindow"]}),
                (1, {"gpuInventorySha256": "0" * 64}),
                (1, {"clientExportSha256": request["arms"][1]["clientExportSha256"]})):
            invalid = copy.deepcopy(request)
            invalid["reverseArms"][arm].update(**changes)
            code, verdict = self.verify(invalid)
            self.assertEqual((code, verdict["status"]), (1, "rejected"))

        for arm in reverse:
            arm["ttftP90Ns"] = (8500 if arm["overlapMode"] else 8000) * 10**6
        code, verdict = self.verify(request)
        self.assertEqual((code, verdict["status"]), (3, "inconclusive"))
        self.assertTrue(verdict["details"]["pairs"][0]["checks"]["ttftBeyondControlSpread"])
        self.assertFalse(verdict["details"]["reverseOrder"]["pairs"][0]["checks"]["ttftBeyondControlSpread"])

    def test_drift_and_ledger_substitution_reject(self):
        for field, value in (("gpuInventorySha256", "f" * 64), ("contractSha256", "f" * 64),
                             ("overlayManifestSha256", "f" * 64), ("clientExportSha256", "4" * 64),
                             ("records", 219), ("overlapMode", 0)):
            with self.subTest(field=field):
                request = comparison()
                request["arms"][1][field] = value
                code, verdict = self.verify(request)
                self.assertEqual((code, verdict["status"]), (1, "rejected"))

    def test_latency_gain_cannot_hide_other_changes(self):
        for field, value, check in (
                ("overlappedPeerPairs", 0, "overlapEngaged"),
                ("quality", False, "noAdditionalEvalFailures"),
                ("outputTokens", 18_900, "outputThroughputWithinControlSpread"),
                ("qualifiedRequests", 179, "goodputWithinControlSpread"),
                ("itlP90Ns", 5_100_000, "itlWithinControlSpread")):
            with self.subTest(field=field):
                request = comparison()
                candidate = request["arms"][1]
                if field == "quality":
                    candidate["evaluation"][0]["passed"] = value
                else:
                    candidate[field] = value
                code, verdict = self.verify(request)
                self.assertEqual((code, verdict["status"]), (3, "inconclusive"))
                self.assertFalse(verdict["details"]["pairs"][0]["checks"][check])

    def test_absent_slo_cannot_produce_a_goodput_verdict(self):
        request = comparison()
        request["goodputContractSha256"] = None
        for arm in request["arms"]:
            arm["qualifiedRequests"] = None
        code, verdict = self.verify(request)
        self.assertEqual((code, verdict["status"]), (3, "inconclusive"))
        self.assertIsNone(verdict["details"]["serialGoodputSpreadMicroRequestsPerSec"])

    def test_order_and_matching_declared_digest_cannot_substitute_for_fixed_offers(self):
        request = comparison()
        for field, value in (("planSha256", "9" * 64), ("matchedOffers", 219),
                             ("maxSendDeviationNs", 10_000_001), ("sendReceiptSha256", "1" * 64)):
            with self.subTest(field=field):
                corrupt = copy.deepcopy(request)
                corrupt["arms"][1]["matchedOffers"][field] = value
                code, verdict = self.verify(corrupt)
                self.assertEqual((code, verdict["status"]), (1, "rejected"))
        for arm in request["arms"]:
            arm.pop("matchedOffers")
        code, verdict = self.verify(request)
        self.assertEqual((code, verdict["status"], verdict["details"]["fixedOffersChecked"]), (3, "inconclusive", False))


class GlmServingProfileTest(unittest.TestCase):
    def test_rubin_loader_binds_the_actual_trace_bytes_and_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            trace = Path(temp) / "traces.jsonl"
            trace.write_bytes(b"{}\n")
            corpus = WORKLOAD | {"traceBytes": trace.stat().st_size, "traceSha256": sha256(trace.read_bytes()).hexdigest()}
            datasets = SimpleNamespace(load_dataset=lambda path, **kwargs: (path, kwargs))
            with patch("experiments.pin_glm_rubin_dataset.WORKLOAD", corpus), patch("sys.stderr"):
                install(datasets, lambda **_: trace, "123")
                self.assertEqual(datasets.load_dataset(corpus["dataset"], split="train"),
                                 (corpus["dataset"], {"split": "train", "revision": corpus["revision"]}))
                self.assertEqual(datasets.load_dataset("another/dataset"), ("another/dataset", {}))
                with self.assertRaisesRegex(ValueError, "sealed revision"):
                    datasets.load_dataset(corpus["dataset"], revision="main")
                trace.write_bytes(b"[]\n")
                with self.assertRaisesRegex(ValueError, "corpus bytes"):
                    datasets.load_dataset(corpus["dataset"])

    def test_rubin_profile_requires_workload_readback_and_checks_28_gpus(self):
        job = "123"
        stack = {"tensorrtLlm": "engine-pin", "srtSlurm": "srt-pin", "agentxAiperf": "client-pin"}
        image = "a" * 64
        manifest = {"kind": PACKET_KIND, "cluster": "rhea", "allocation": ALLOCATION, "pairWitnessStride": 128,
                    "workload": WORKLOAD, "rheaEngineBuild": {"imageSha256": image}, "engineRevision": stack["tensorrtLlm"],
                    "srtRevision": stack["srtSlurm"], "clientRevision": stack["agentxAiperf"]}
        runtime = {"imageSha256": image, "workload": WORKLOAD, "stack": stack}
        gpus = {f"host-{i}": [f"gpu-{i}-{j}" for j in range(4)] for i in range(7)}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            payloads = {
                "packet.json": manifest,
                "job.json": {"slurm_job_id": job, "outcome": "success", "conc": 504, "recipe_fingerprint": "fixed",
                             "versions": {"srt_slurm_sha": stack["srtSlurm"]}, "slurm_started_at": "1970-01-01T00:00:00+00:00",
                             "slurm_ended_at": "1970-01-01T00:00:20+00:00"},
                "benchmark.json": {"conc": 504, "num_gpus": 28, "recipe_fingerprint": "fixed", "dataset": WORKLOAD["dataset"],
                                   "request_accounting": {"records_profiled": 1, "records_warmup_dropped": 0,
                                                          "records_error_dropped": 0, "records_total": 1},
                                   "request_metrics": {"throughput": {"duration_seconds": 1, "output": {"tokens_per_second": 3}},
                                                       "latency": {"ttft": {"p90": 0.5}, "itl": {"p90": 0.005}}}},
                "identity.json": {"jobId": job, "runtimeIdentity": runtime, "gpusByHost": gpus, "workloadSha256": "b" * 64},
                "evaluation.json": {"jobId": job, "valid": True, "suiteSha256": "c" * 64,
                                    "cases": [{"id": "synthetic-case", "passed": True}]},
            }
            for name, value in payloads.items():
                (root / name).write_text(json.dumps(value))
            profile = {"metadata": {"x_request_id": "request-1", "benchmark_phase": "profiling",
                                    "was_cancelled": False, "context_overflow_skip": False},
                       "metrics": {"output_token_count": {"value": 3, "unit": "tokens"},
                                   "time_to_first_token": {"value": 500, "unit": "ms"},
                                   "decode_duration": {"value": 10, "unit": "ms"}}}
            with ZipFile(root / "client.zip", "w") as archive:
                archive.writestr(PROFILE, json.dumps(profile))
                archive.writestr(PROFILE_WINDOW, json.dumps({"benchmark_start_time_unix": 2,
                                                            "benchmark_end_time_unix": 3, "completed": 1}))
            log = root / "client.log"
            log.write_text(MARKER + json.dumps({"slurmJobId": job, **WORKLOAD}) + "\n")
            overlay = {"measuredLoadsByHost": {"host-0": {}}, "overlayManifestSha256": "d" * 64,
                       "overlapMode": 1, "overlappedPeerPairs": 1, "pairWitness": {"observedPendingPairs": 1}}
            with patch("experiments.check_glm_c640_serving_result.qualify", return_value=overlay):
                row = normalize_arm(root, "overlap-first", root, None, root / "window.json")
                self.assertEqual((row["concurrency"], row["gpuCount"], row["overlappedPeerPairs"]), (504, 28, 1))
                self.assertIsNone(row["matchedOffers"])
                log.write_text(MARKER + json.dumps({**WORKLOAD, "slurmJobId": "999"}) + "\n")
                with self.assertRaisesRegex(ValueError, "different AgentX workload"):
                    normalize_arm(root, "overlap-first", root, None, root / "window.json")

    def test_native_warmup_and_profiling_origins_are_independent_and_ordered(self):
        offers = {"warm": PlannedOffer("warmup", 100, "1" * 64, "warm", 0),
                  "measure": PlannedOffer("profiling", 100, "2" * 64, "measure", 0)}
        origins = {"warmup": 1000, "profiling": 2000}
        self.assertEqual(phase_origins({"phaseOriginsUnixNs": origins}, offers), origins)
        for invalid in ({"warmup": 1000}, {"warmup": 2000, "profiling": 1000}):
            with self.assertRaises(ValueError):
                phase_origins({"phaseOriginsUnixNs": invalid}, offers)

    def test_observed_capture_audits_both_phases_without_a_fixed_plan(self):
        phases = {"warmup": 1000, "profiling": 2000}
        records = [{"metadata": {"x_request_id": phase, "conversation_id": "fixture", "turn_index": 0,
                                 "benchmark_phase": phase, "request_start_ns": origin + 10,
                                 "was_cancelled": False, "context_overflow_skip": False}}
                   for phase, origin in phases.items()]
        rows = [{"jobId": "500", "kind": PHASE_KIND, "phase": phase, "originUnixNs": origin}
                for phase, origin in phases.items()]
        rows.extend({"jobId": "500", "kind": HTTP_KIND, "requestId": phase,
                     "sentUnixNs": origin + 11, "bodySha256": "a" * 64} for phase, origin in phases.items())
        with tempfile.TemporaryDirectory(prefix="glm-observed-capture-") as directory:
            root = Path(directory)
            client, journal = root / "client.zip", root / "client.jsonl"
            with ZipFile(client, "w") as archive:
                archive.writestr(PROFILE, "\n".join(json.dumps(row) for row in records))
            journal.write_text("\n".join(json.dumps(row) for row in rows))
            result = audit_observed_sends(root, client, "500", (500, 3000))
            self.assertEqual(result["capturedByPhase"], {"warmup": 1, "profiling": 1})
            self.assertFalse(result["fixedArrivalsVerified"])
            rows[2]["sentUnixNs"] = phases["profiling"] + 10
            journal.write_text("\n".join(json.dumps(row) for row in rows))
            with self.assertRaisesRegex(ValueError, "phase clock"):
                audit_observed_sends(root, client, "500", (500, 3000))

    def test_native_profile_recomputes_tokens_quantiles_and_qualified_count(self):
        row = {"metadata": {"x_request_id": "offer-1", "benchmark_phase": "profiling",
                            "was_cancelled": False, "context_overflow_skip": False},
               "metrics": {"output_token_count": {"value": 3, "unit": "tokens"},
                           "time_to_first_token": {"value": 500, "unit": "ms"},
                           "decode_duration": {"value": 10, "unit": "ms"},
                           "request_latency": {"value": 510, "unit": "ms"}}}
        second = copy.deepcopy(row)
        second["metadata"]["x_request_id"] = "offer-2"
        second["metrics"]["time_to_first_token"]["value"] = 600
        second["metrics"]["request_latency"]["value"] = 610
        with tempfile.TemporaryDirectory(prefix="glm-client-test-") as directory:
            path = Path(directory) / "client.zip"
            with ZipFile(path, "w") as export:
                export.writestr(PROFILE, "\n".join(json.dumps(r) for r in (row, second)))
            counts, tokens, qualified, ttft, itl = profile_counts(path, {"ttftNs": 550_000_000, "responseNs": 600_000_000})
        self.assertEqual((counts["profiling"], tokens, qualified, ttft, itl), (2, 6, 1, 590_000_000, 5_000_000))

    def test_twelve_cheaper_turns_cannot_create_a_fixed_offer_gain(self):
        def encode(payload):
            return json.dumps(payload).encode()

        bodies = [encode({"messages": [{"role": "user", "content": "word " * (1000 if i < 12 else 1)}],
                          "max_tokens": 160}) for i in range(100)]
        planned = [{"offerId": f"turn-{i}", "phase": "profiling", "scheduledNs": i * 10_000_000,
                    "bodySha256": sha256(body).hexdigest()} for i, body in enumerate(bodies)]
        plan = read_plan(encode({"schemaVersion": 1, "kind": "glm-fixed-offer-plan", "sendToleranceNs": 1_000_000,
                                 "offers": planned}))
        origin = 2_000_000_000
        rows = [{"offerId": row["offerId"], "requestId": f"request-{i}", "bodySha256": row["bodySha256"],
                 "sentUnixNs": origin + row["scheduledNs"] + 200_000} for i, row in enumerate(planned)]
        receipt = {"schemaVersion": 1, "kind": "glm-observed-http-sends", "jobId": "500",
                   "planSha256": plan[0], "scheduleOriginUnixNs": origin, "sends": rows}
        records = [{"metadata": {"x_request_id": row["requestId"], "benchmark_phase": "profiling",
                                 "conversation_id": row["offerId"], "turn_index": 0,
                                 "request_start_ns": row["sentUnixNs"] - 1}} for row in rows]
        with tempfile.TemporaryDirectory(prefix="glm-offer-test-") as directory:
            client = Path(directory) / "client.zip"
            with ZipFile(client, "w") as export:
                export.writestr(PROFILE, "\n".join(json.dumps(row) for row in records))
            allocation = (origin - 1_000_000, origin + 2_000_000_000)
            matches = check_sends(plan, encode(receipt), client, "500", allocation)
            self.assertEqual((matches["matchedOffers"], matches["maxSendDeviationNs"]), (100, 200_000))

            substituted = copy.deepcopy(receipt)
            for row in substituted["sends"][:12]:
                row["bodySha256"] = sha256(bodies[-1]).hexdigest()
            with self.assertRaisesRegex(ValueError, "body differs"):
                check_sends(plan, encode(substituted), client, "500", allocation)

            for field, value, error in (("requestId", "unjoined", "one-to-one"),
                                        ("sentUnixNs", origin + 1_000_001, "arrival tolerance")):
                corrupt = copy.deepcopy(receipt)
                corrupt["sends"][0][field] = value
                with self.assertRaisesRegex(ValueError, error):
                    check_sends(plan, encode(corrupt), client, "500", allocation)

    def test_two_turns_with_the_same_body_cannot_exchange_native_identity(self):
        raw_plan = {"schemaVersion": 1, "kind": "glm-fixed-offer-plan", "sendToleranceNs": 10_000_000,
                    "offers": [{"offerId": f"turn-{turn}", "phase": "profiling", "conversationId": "session",
                                "turnIndex": turn, "scheduledNs": turn * 200_000, "bodySha256": "d" * 64}
                               for turn in range(2)]}
        plan = read_plan(json.dumps(raw_plan).encode())
        origin = 2_000_000_000
        rows = [{"offerId": f"turn-{turn}", "requestId": f"request-{turn}", "sentUnixNs": origin + turn * 200_000,
                 "bodySha256": "d" * 64} for turn in range(2)]
        receipt = {"schemaVersion": 1, "kind": "glm-observed-http-sends", "jobId": "500", "planSha256": plan[0],
                   "phaseOriginsUnixNs": {"profiling": origin}, "sends": rows}
        with tempfile.TemporaryDirectory(prefix="glm-two-turn-test-") as directory:
            client = Path(directory) / "client.zip"
            with ZipFile(client, "w") as export:
                export.writestr(PROFILE, "\n".join(json.dumps({"metadata": {"x_request_id": row["requestId"],
                    "conversation_id": "session", "turn_index": turn, "benchmark_phase": "profiling",
                    "request_start_ns": origin - 1}}) for turn, row in enumerate(rows)))
            allocation = (origin - 1_000_000, origin + 2_000_000_000)
            self.assertEqual(check_sends(plan, json.dumps(receipt).encode(), client, "500", allocation)["matchedOffers"], 2)
            rows[0]["requestId"], rows[1]["requestId"] = rows[1]["requestId"], rows[0]["requestId"]
            with self.assertRaisesRegex(ValueError, "profile, turn"):
                check_sends(plan, json.dumps(receipt).encode(), client, "500", allocation)
            rows[0]["requestId"], rows[1]["requestId"] = rows[1]["requestId"], rows[0]["requestId"]
            rows[0]["sentUnixNs"], rows[1]["sentUnixNs"] = rows[1]["sentUnixNs"], rows[0]["sentUnixNs"]
            with self.assertRaisesRegex(ValueError, "conversation turn order"):
                check_sends(plan, json.dumps(receipt).encode(), client, "500", allocation)
        raw_plan["offers"][1]["turnIndex"] = 0
        with self.assertRaisesRegex(ValueError, "repeats a conversation turn"):
            read_plan(json.dumps(raw_plan).encode())

    def test_fixed_arrivals_require_the_same_native_execution_across_declared_phase_boundary(self):
        origins = {"warmup": 10_000, "profiling": 11_000}
        phases = list(origins)
        planned = [{"offerId": phase, "phase": phase, "conversationId": "session", "turnIndex": turn,
                    "scheduledNs": 100, "bodySha256": "d" * 64} for turn, phase in enumerate(phases, 6)]
        raw_plan = {"schemaVersion": 1, "kind": "glm-fixed-offer-plan", "sendToleranceNs": 10,
                    "carryConversationsAcrossPhases": ["session"], "offers": planned}
        plan = read_plan(json.dumps(raw_plan).encode())
        sends = [{"offerId": row["offerId"], "requestId": row["phase"], "bodySha256": row["bodySha256"],
                  "sentUnixNs": origins[row["phase"]] + row["scheduledNs"]} for row in planned]
        receipt = {"schemaVersion": 1, "kind": "glm-observed-http-sends", "jobId": "500", "planSha256": plan[0],
                   "phaseOriginsUnixNs": origins, "sends": sends}
        records = [{"x_request_id": row["offerId"], "conversation_id": row["conversationId"],
                    "turn_index": row["turnIndex"], "benchmark_phase": row["phase"],
                    "request_start_ns": sent["sentUnixNs"] - 1, "request_end_ns": sent["sentUnixNs"] + 10,
                    "x_correlation_id": "execution"} for row, sent in zip(planned, sends)]
        with tempfile.TemporaryDirectory(prefix="glm-carried-conversation-") as directory:
            client = Path(directory) / "client.zip"

            def verify():
                with ZipFile(client, "w") as export:
                    export.writestr(PROFILE, "\n".join(json.dumps({"metadata": row}) for row in records))
                return check_sends(plan, json.dumps(receipt).encode(), client, "500", (0, 20_000))

            self.assertEqual(verify()["carriedExecutions"], 1)
            records[1]["x_correlation_id"] = "replacement"
            with self.assertRaisesRegex(ValueError, "native execution changed"):
                verify()
            records[1]["x_correlation_id"] = "execution"
            records[0]["request_end_ns"] = sends[1]["sentUnixNs"] + 1
            with self.assertRaisesRegex(ValueError, "before its predecessor completed"):
                verify()
        planned[1]["turnIndex"] += 1
        with self.assertRaisesRegex(ValueError, "adjacent warmup and profiling turns"):
            read_plan(json.dumps(raw_plan).encode())


@unittest.skipUnless(LEAN.is_file(), "run lake build to exercise the arrival replay")
class GlmArrivalReplayTest(unittest.TestCase):
    def test_receipt_reports_the_selected_archive_counts(self):
        metadata = [
            {
                "benchmark_phase": phase, "conversation_id": "conversation", "turn_index": turn,
                "x_correlation_id": "execution", "x_request_id": f"request-{turn}",
                "credit_issued_ns": 10 + 20 * turn, "request_start_ns": 11 + 20 * turn,
                "request_end_ns": 20 + 20 * turn, "was_cancelled": False, "context_overflow_skip": False,
            }
            for turn, phase in enumerate(("warmup", "profiling"))
        ]
        counts = {"warmup": 1, "profiling": 1}
        _, evidence = arrival_chains(metadata, counts)
        self.assertEqual(evidence["archiveRequestCounts"], counts)
        self.assertEqual(evidence["links"], {"warmup->profiling": 1})

    def test_warmup_delay_carries_into_profiling_and_keeps_independent_offers_fixed(self):
        chains = [[{"profiled": False, "startNs": 0, "durationNs": 100, "clientDispatchNs": 0},
                   {"profiled": True, "startNs": 115, "durationNs": 20, "clientDispatchNs": 10}],
                  [{"profiled": True, "startNs": 120, "durationNs": 20, "clientDispatchNs": 0}]]
        payload = {"schemaVersion": 1, "kind": "glm-arrival-replay", "chains": chains,
                   "sendToleranceNs": 10, "addedServiceNs": [0, 20]}
        verdict = check(LEAN, payload, "accepted", command=ARRIVAL_REPLAY)
        scenario = verdict["details"]["scenarios"][1]
        self.assertEqual(scenario["zeroClientDispatch"]["profiling"], {"offers": 2, "lateOffers": 0, "maxDelayNs": 5})
        self.assertEqual(scenario["retainClientDispatch"]["profiling"], {"offers": 2, "lateOffers": 1, "maxDelayNs": 15})
        self.assertEqual(scenario["retainClientDispatch"], recompute(chains, 20, 10, True))
        chains[0][1]["startNs"] = 109
        rejected = check(LEAN, payload, "rejected", command=ARRIVAL_REPLAY)
        self.assertEqual(rejected["reason"], "invalid_glm_arrival_chains")


if __name__ == "__main__":
    unittest.main()
