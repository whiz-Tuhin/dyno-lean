from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import CalledProcessError, TimeoutExpired
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.audit_glm_c640 import check
from experiments.campaign_loop import write_json
from experiments.campaign_site import glm_rubin_handoff_rows
from experiments.check_glm_first_token_tap import LEAN, check_local_release_ceiling
from experiments.check_glm_prefill_trace import MARKER
from experiments.collect_glm_openengine_arm64 import ACCOUNT, IMAGE, TRACKER, collect_locked
from experiments import collect_glm_frontend_arm64 as frontend_collect
from experiments.glm_rubin_handoff_load import EARLY_RECEIVE_ARMS, ORDERS, PADDING_ELISION_ARMS, arm_order, verify_early_receive
from experiments.glm_rubin_model_token_smoke import ARMS, PAIR_KIND, TRACE_FILES, launch_commands, native_provenance, qualify_pair
from experiments.glm_rubin_padding_trace import padding_witness, trial_votes
from experiments.prepare_glm_c640_capture import checked_sidecar_pair


def attributes(**values):
    return [{"key": key, "value": {"stringValue": str(value)}} for key, value in values.items()]


class ModelProvenanceTest(unittest.TestCase):
    def test_completed_handoff_transient_and_invalid_capture_have_distinct_states(self):
        kind = frontend_collect.EARLY_RECEIVE_TRACKER
        manifest = "b" * 64
        job = {"jobId": "7", "collection": "pending", "state": "RUNNING", "cluster": "rhea",
               "account": frontend_collect.ACCOUNT, "partition": "backfill", "image": frontend_collect.IMAGE,
               "remoteStage": f"/lustre/fsw/{frontend_collect.ACCOUNT}/tkhare/research/dyno-lean-glm-early-receive-{manifest[:12]}",
               "inputManifestSha256": manifest, "sidecarSha256": "a" * 64, "receiveStages": True, "earlyReceiveTrial": True}
        completed = f"7|COMPLETED|0:0|node|{frontend_collect.ACCOUNT}|backfill|1|00:06:30\n"
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            tracker = root / f"{kind}.json"
            path = root / kind / "7"
            write_json(tracker, job)
            timed_out = TimeoutExpired("ssh", 15)
            with patch.object(frontend_collect.subprocess, "check_output", side_effect=[completed, timed_out]):
                status = frontend_collect.collect_locked(root, tracker, kind)
            self.assertEqual((status["state"], status["collection"]), ("COMPLETED", "pending"))
            self.assertIn("retrying", glm_rubin_handoff_rows(root)[0]["status"])

            missing = CalledProcessError(44, "ssh")
            with patch.object(frontend_collect.subprocess, "check_output", side_effect=[completed, missing]):
                status = frontend_collect.collect_locked(root, tracker, kind)
            self.assertEqual((status["state"], status["collection"]), ("COMPLETED", "check_failed"))
            failure = path / "check-failure.json"
            self.assertEqual(sha256(failure.read_bytes()).hexdigest(), status["failureSha256"])
            self.assertIn("capture check failed", glm_rubin_handoff_rows(root)[0]["status"])
            with patch.object(frontend_collect.subprocess, "check_output") as ssh:
                self.assertEqual(frontend_collect.collect_locked(root, tracker, kind)["collection"], "check_failed")
                ssh.assert_not_called()

            result = {"status": "inconclusive", "pairs": [], "slurmJobId": "7"}
            with patch.object(frontend_collect.subprocess, "check_output", side_effect=[completed, b"archive"]), \
                 patch.object(frontend_collect, "verified_files", return_value={"capture.json": b"{}"}), \
                 patch.object(frontend_collect, "verify_completed_capture", return_value=result.copy()):
                status = frontend_collect.collect_locked(root, tracker, kind, retry_check=True)
            self.assertEqual((status["state"], status["collection"]), ("COMPLETED", "checked"))
            self.assertEqual(glm_rubin_handoff_rows(root)[0]["qualification"], "inconclusive")

            receipt = json.loads((path / "result.json").read_bytes())
            receipt.update(status="qualified_diagnostic_gain", criteria={"minimumBurstP90SavingsNs": 25_000_000},
                           pairs=[{"load": "burst", "stock": {"firstTokenP90Ns": 400_000_000},
                                   "early": {"firstTokenP90Ns": 350_000_000, "pendingBeforeForward": 2}}],
                           leanVerdict={"details": {"earlyFencesPerBurst": [1], "passingPairs": 1}})
            write_json(path / "result.json", receipt)
            status["resultSha256"] = sha256((path / "result.json").read_bytes()).hexdigest()
            write_json(tracker, status)
            row, = glm_rubin_handoff_rows(root)
            self.assertEqual(row["comparison"], receipt["pairs"])
            self.assertIn("+50.0", row["status"])

            receipt["slurmJobId"] = "8"
            write_json(path / "result.json", receipt)
            status["resultSha256"] = sha256((path / "result.json").read_bytes()).hexdigest()
            write_json(tracker, status)
            row, = glm_rubin_handoff_rows(root)
            self.assertIn("receipt identity check failed", row["status"])
            self.assertNotIn("comparison", row)

    def test_idle_batch_checks_each_pair_and_rejects_wrong_order(self):
        stock = {"firstTokenP90Ns": 250_000_000, "responseP90Ns": 450_000_000, "maxIdleFetch": 1}
        pairs = []
        for i, load in enumerate(ORDERS):
            candidate = {**stock, "firstTokenP90Ns": 220_000_000, "maxIdleFetch": 4} if load == "burst" else stock.copy()
            pairs.append({"stock": stock.copy(), "idle4": candidate, "load": load, "order": list(arm_order(i))})

        def verdict(rows, expected):
            return check(LEAN, {"schemaVersion": 1, "kind": "glm-idle-batch-trial", "pairs": rows},
                         expected, command="check-glm-idle-batch")

        self.assertEqual(verdict(pairs, "accepted")["details"]["passingPairs"], 8)
        for index, field, value in ((0, "firstTokenP90Ns", 261_000_000), (1, "maxIdleFetch", 1),
                                    (1, "responseP90Ns", 466_000_000)):
            with self.subTest(index=index, field=field):
                changed = deepcopy(pairs)
                changed[index]["idle4"][field] = value
                self.assertEqual(verdict(changed, "rejected")["details"]["passingPairs"], 7)
        pairs[0]["order"].reverse()
        self.assertEqual(verdict(pairs, "rejected")["reason"], "invalid_idle_batch_plan")

    def test_early_receive_requires_fenced_work_and_client_gain(self):
        stock = {"firstTokenP90Ns": 250_000_000, "responseP90Ns": 450_000_000,
                 "admissionToReleaseP90Ns": 80_000_000, "pendingBeforeForward": 2, "checkedEarlyFences": 0}
        pairs = []
        for index, load in enumerate(ORDERS):
            early = stock.copy()
            if load == "burst":
                early.update(firstTokenP90Ns=200_000_000, admissionToReleaseP90Ns=10_000_000, checkedEarlyFences=2)
            pairs.append({"stock": stock.copy(), "early": early, "load": load,
                          "order": list(arm_order(index, EARLY_RECEIVE_ARMS))})

        def verdict(rows, expected):
            return check(LEAN, {"schemaVersion": 1, "kind": "glm-early-receive-trial", "pairs": rows},
                         expected, command="check-glm-early-receive")

        self.assertEqual(verdict(pairs, "accepted")["details"]["passingPairs"], 8)
        changes = ((0, "firstTokenP90Ns", 261_000_000), (1, "admissionToReleaseP90Ns", 60_000_000),
                   (1, "firstTokenP90Ns", 240_000_000), (1, "responseP90Ns", 466_000_000))
        for index, field, value in changes:
            with self.subTest(index=index, field=field):
                bad = deepcopy(pairs)
                bad[index]["early"][field] = value
                self.assertEqual(verdict(bad, "rejected")["details"]["passingPairs"], 7)
        no_engagement = [{**pair, "early": {**pair["early"], "checkedEarlyFences": 0}} for pair in pairs]
        self.assertEqual(verdict(no_engagement, "inconclusive")["reason"], "no_early_receive_engagement")
        pairs[1]["stock"]["checkedEarlyFences"] = 1
        self.assertEqual(verdict(pairs, "rejected")["reason"], "invalid_early_receive_plan")

    def test_early_receive_probe_must_match_the_request_process(self):
        arms = {}
        capture = {}
        events = []
        for arm in EARLY_RECEIVE_ARMS:
            blocks = []
            capture[arm] = {"blocks": []}
            for index, load in enumerate(ORDERS):
                first = arm_order(index, EARLY_RECEIVE_ARMS)[0] == arm
                start = index * 100 + (1 if first else 10)
                offers = []
                burst_early = load == "burst" and arm == "early"
                phases = []
                for prompt in range(4):
                    identifier = f"{arm}-b{index}-p{prompt}"
                    trace = sha256(identifier.encode()).hexdigest()[:32]
                    native_id = (100 if arm == "early" else 0) + index * 4 + prompt
                    binding = {"scope": "job", "clock": "decode", "clientId": native_id}
                    offers.append({"requestId": identifier, "traceId": trace, "sendNs": start, "terminalNs": start + 5})
                    events.extend([{**binding, "event": "firstTokenHandoffReceive", "traceparent": f"00-{trace}-abcdef-01"},
                                   {**binding, "event": "firstTokenImport", "pid": 42, "processEpoch": "d", "nativeId": native_id}])
                    phases.append({"offerId": identifier, "admissionToRelease": 20_000_000 if burst_early else 80_000_000})
                capture[arm]["blocks"].append({"offers": offers})
                if burst_early:
                    events.append({"event": "genBeforeForward", "arm": f"early:early-b{index}", "scope": "job",
                                   "clock": "decode", "nativeIds": [native_id], "pid": 42, "processEpoch": "d"})
                blocks.append({"clientFirstContentNs": {"p90Ns": 220_000_000 if burst_early else 250_000_000},
                               "responseNs": {"p90Ns": 450_000_000},
                               "leanVerdict": {"details": {"beforePostIntervalsNs": phases,
                                                           "earlyFenceOfferIds": [identifier] if burst_early else []}}})
            arms[arm] = {"status": "timing_checked", "slurmJobId": "7", "blocks": blocks}

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "capture.json").write_text(json.dumps({"arms": {"earlyReceiveArms": capture}}))
            with patch("experiments.glm_rubin_handoff_load.verify", side_effect=lambda *args, arm, **kwargs: arms[arm]), \
                 patch("experiments.check_glm_prefill_trace.read_events", return_value=events):
                self.assertEqual(verify_early_receive(directory, "pinned-sidecar", LEAN)["status"], "qualified_diagnostic_gain")
                events[-1]["pid"] = 43
                self.assertEqual(events[-1]["event"], "genBeforeForward")
                with self.assertRaisesRegex(ValueError, "evidence disagrees"):
                    verify_early_receive(directory, "pinned-sidecar", LEAN)

    def test_padding_overlap_needs_complete_rank_pairs_and_no_real_work(self):
        native = {"scope": "job", "pid": 42, "processEpoch": "decode", "clock": "node", "nativeId": 9,
                  "contextId": "ctx", "clientId": 5}
        events = [{**native, "event": "firstTokenHandoffReceive", "traceparent": "00-t-s-01", "timestampNs": 2},
                  {**native, "event": "firstTokenImport", "timestampNs": 30},
                  {**native, "event": "firstTokenGenActivated", "timestampNs": 24}]
        for iteration, starts, ends, real in ((1, (0, 1), (8, 9), (0, 0)), (2, (10, 10), (20, 22), (0, 1))):
            for rank, (start, end, work) in enumerate(zip(starts, ends, real, strict=True)):
                identity = {"scope": "job", "pid": 42 + rank, "processEpoch": f"rank{rank}", "clock": "node",
                            "rank": rank, "iteration": iteration, "world": 2}
                events.extend([{**identity, "event": "adpForwardStart", "rows": 1, "realRows": work, "timestampNs": start},
                               {**identity, "event": "adpForwardPassEnd", "timestampNs": end}])
        capture = {"blocks": [{"mode": "burst", "offers": [{"traceId": "t", "requestId": "r"}]}]}
        checked = [{"leanVerdict": {"details": {"beforePostIntervalsNs": [{"offerId": "r", "receiveToActivation": 22}]}}}]
        witness = padding_witness(events, capture, checked)
        verdict = check(LEAN, witness, "accepted", command="check-glm-adp-padding")
        self.assertEqual(verdict["details"]["paddingOnlyPasses"], 1)
        self.assertEqual(verdict["details"]["offers"], [{"offerId": "r", "load": "burst", "receiveToActivationNs": 22,
                                                       "paddingOnlyOverlapNs": 6, "anyForwardOverlapNs": 16}])
        events.pop()
        with self.assertRaisesRegex(ValueError, "missing its rank-local pass end"):
            padding_witness(events, capture, checked)
        witness["passes"][0]["ranks"].pop()
        self.assertEqual(check(LEAN, witness, "rejected", command="check-glm-adp-padding")["reason"],
                         "invalid_adp_padding_trace")

    def test_padding_elision_rejects_an_unsafe_vote_and_requires_measured_engagement(self):
        ms = 1_000_000
        state = {"rows": 1, "realRows": 0, "encoderRows": 0, "hasPendingDummy": True,
                 "scheduledPendingDummy": True, "pendingGeneration": True, "preparedDummy": False,
                 "previousBatch": False}
        pairs, events = [], []
        for index, load in enumerate(ORDERS):
            pair = {"load": load, "order": list(arm_order(index, PADDING_ELISION_ARMS))}
            for arm in PADDING_ELISION_ARMS:
                skip = arm == "skip"
                code = 4 * (index + 1) + skip
                if load == "burst":
                    for rank in range(2):
                        who = {"scope": "job", "pid": 10 + rank, "processEpoch": "a", "clock": "node",
                               "world": 2, "rank": rank, "iteration": code}
                        events.append({**who, "event": "adpElisionVote", "timestampNs": 15 * ms,
                                       "arm": code, "skipped": skip, "state": dict(state)})
                        if not skip:
                            events.extend([{**who, "event": "adpForwardStart", "timestampNs": 16 * ms,
                                            "rows": 1, "realRows": 0},
                                           {**who, "event": "adpForwardPassEnd", "timestampNs": 50 * ms}])
                pair[arm] = {"clock": "node", "firstTokenP90Ns": (170 if skip else 220) * ms,
                             "responseP90Ns": 500 * ms,
                             "intake": [{"offerId": str(i), "clock": "node", "load": load, "receivedNs": 10 * ms,
                                         "activatedNs": (35 if skip else 80) * ms} for i in range(4)]}
            pairs.append(pair)
        votes = trial_votes(events)
        for index, pair in enumerate(pairs):
            for arm in PADDING_ELISION_ARMS:
                pair[arm]["votes"] = votes.get(4 * (index + 1) + (arm == "skip"), [])
        payload = {"schemaVersion": 1, "kind": "glm-adp-elision-trial", "pairs": pairs}
        command = "check-glm-adp-elision-trial"
        verified = check(LEAN, payload, "accepted", command=command)
        self.assertEqual(verified["details"]["passingPairs"], 8)
        unsafe = deepcopy(payload)
        unsafe["pairs"][1]["skip"]["votes"][0]["ranks"][1]["state"]["previousBatch"] = True
        self.assertEqual(check(LEAN, unsafe, "rejected", command=command)["reason"], "invalid_adp_elision_trial")
        missing = deepcopy(payload)
        missing["pairs"][1]["skip"]["votes"][0]["ranks"][0]["timeNs"] = 40 * ms
        self.assertEqual(check(LEAN, missing, "inconclusive", command=command)["reason"],
                         "adp_elision_engagement_incomplete")
        unexpected_forward = next(row for row in events if row["event"] == "adpElisionVote" and row["skipped"])
        with self.assertRaisesRegex(ValueError, "disagrees with the observed native forward"):
            trial_votes([*events, {**unexpected_forward, "event": "adpForwardStart"}])

    def test_loaded_packet_rejects_a_sidecar_that_differs_from_the_build_receipt(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "stock").write_bytes(b"stock fixture")
            (root / "candidate").write_bytes(b"candidate fixture")
            digests = {arm: sha256((root / arm).read_bytes()).hexdigest() for arm in ("stock", "candidate")}
            (root / "result.json").write_text(json.dumps({"kind": "glm-openengine-arm64", "status": "arm64_build_checked",
                                                        "slurmJobId": "7", "binariesSha256": digests}))
            self.assertEqual(checked_sidecar_pair(root)["binariesSha256"], digests)
            (root / "candidate").write_bytes((root / "stock").read_bytes())
            with self.assertRaisesRegex(ValueError, "candidate sidecar differs"):
                checked_sidecar_pair(root)

    def test_clock_local_ceiling_never_credits_time_before_decode_import(self):
        offer = {"clientTtftNs": 100, "stages": {"decodeGenerateNs": 60}}
        chain = {"offerId": "measured", "traceId": "trace", "internalRequestId": "request", "prefillSpanId": "a",
                 "decodeSpanId": "b", "contextId": "context", "tokenIds": [8] * 7, "prefillClock": "prefill",
                 "decodeClock": "decode", "prefillResultNs": 1, "prefillHandoffNs": 3, "decodeReceiveNs": 10,
                 "decodeImportNs": 20, "engineResultNs": 21, "rpcYieldNs": 24}
        offers = {"measured": offer, "unmeasured": offer}
        report = check_local_release_ceiling(offers, [chain], 80)["details"]
        self.assertEqual(report["offersWithClockLocalCeiling"], 1)
        self.assertEqual(report["p90RemovingJoinedDecodeIntervalsNs"], 40)
        self.assertEqual(report["directReleaseDecision"]["optimisticP90WithUnobservedJoinedIntervalsNs"], 96)
        self.assertEqual(report["directReleaseDecision"]["classification"], "optimistic_joined_decode_misses_target")
        with self.assertRaisesRegex(ValueError, "distinct profiled offers"):
            check_local_release_ceiling(offers, [{**chain, "offerId": "other"}], 80)

    def test_sidecar_pair_requires_token_equality_and_the_expected_chain_control(self):
        digests = {"stock": "1" * 64, "candidate": "2" * 64}
        record = {"schemaVersion": 1, "kind": PAIR_KIND, "slurmJobId": "7", "order": list(digests),
                  "sidecarPair": {"buildJobId": "6", "binariesSha256": digests}}
        reports = {arm: {"slurmJobId": "7", "status": "model_smoke_checked", "sidecarBinarySha256": checksum}
                   for arm, checksum in digests.items()}
        reports["stock"]["nativeFirstTokenProvenance"] = {
            "status": "inconclusive", "reason": "no_independently_joined_first_token_chain",
        }
        reports["candidate"]["nativeFirstTokenProvenance"] = {"status": "accepted"}

        def stream(token):
            event = {"choices": [{"delta": {"content": "color"}}], "nvext": {"completion_token_ids": [token]}}
            return "data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n"

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for arm in digests:
                (directory / arm).mkdir()
                for request in ARMS:
                    (directory / arm / f"{request}.sse").write_text(stream(8))
            with patch("experiments.glm_rubin_model_token_smoke.qualify_capture", side_effect=lambda path: reports[path.name]):
                self.assertEqual(qualify_pair(directory, record)["status"], "sidecar_pair_checked")
                (directory / "candidate/diagnostic.sse").write_text(stream(9))
                self.assertEqual(qualify_pair(directory, record)["status"], "rejected")
                (directory / "candidate/diagnostic.sse").write_text(stream(8))
                reports["candidate"]["nativeFirstTokenProvenance"] = {"status": "inconclusive"}
                self.assertEqual(qualify_pair(directory, record)["status"], "inconclusive")

    def test_arm64_build_verifies_two_distinct_binary_digests(self):
        manifest = "a" * 64
        job = {"jobId": "7", "cluster": "rhea", "account": ACCOUNT, "partition": "backfill", "image": IMAGE,
               "collection": "pending", "inputManifestSha256": manifest,
               "remoteStage": f"/lustre/fsw/{ACCOUNT}/tkhare/research/dyno-lean-{TRACKER}-{manifest[:12]}"}
        accounting = f"7|COMPLETED|0:0|node|{ACCOUNT}|backfill|1|00:02:20\n"
        receipt = f"{manifest}  inputs.sha256\n{IMAGE}\nrustc 1.96.1 version\nlibprotoc 31.1\ncmake version 3.31.6\n"
        stock, candidate = "1" * 64, "2" * 64
        with TemporaryDirectory() as temporary:
            state = Path(temporary)
            tracker = state / f"{TRACKER}.json"
            tracker.write_text(json.dumps(job))
            raw = receipt + f"{stock}  stock\n{stock}  candidate\n"
            with patch("experiments.collect_glm_openengine_arm64.subprocess.check_output", side_effect=[accounting, raw]):
                with self.assertRaisesRegex(ValueError, "matched binary pair"):
                    collect_locked(state, tracker)
            self.assertEqual(json.loads(tracker.read_bytes())["collection"], "pending")
            raw = receipt + f"{stock}  stock\n{candidate}  candidate\n"
            with patch("experiments.collect_glm_openengine_arm64.subprocess.check_output", side_effect=[accounting, raw]):
                self.assertEqual(collect_locked(state, tracker)["collection"], "checked")
            result = json.loads((state / TRACKER / "7" / "result.json").read_bytes())
            self.assertEqual(result["binariesSha256"], {"stock": stock, "candidate": candidate})

    def test_same_node_roles_use_separate_openengine_metrics_ports(self):
        ports = {"prefill": 9211, "decode": 9212, "prefill-metrics": 9213, "decode-metrics": 9214}
        for role in ("prefill", "decode"):
            engine, sidecar = launch_commands(Path("/input"), ports, role)
            self.assertEqual(engine[engine.index("--openengine-metrics-port") + 1], str(ports[f"{role}-metrics"]))
            self.assertEqual(sidecar[sidecar.index("--grpc-endpoint") + 1], f"127.0.0.1:{ports[role]}")
            staged = Path("/input/dynamo-trtllm-sidecar")
            _, custom = launch_commands(Path("/input"), ports, role, staged)
            self.assertEqual(custom, [str(staged), *sidecar[4:]])

    def test_bind_frontend_and_worker_tapes_with_an_independent_trace(self):
        job = "7"
        offer = f"glm-smoke-{job}-diagnostic"
        trace = sha256(offer.encode()).hexdigest()[:32]
        request = "internal"
        prefill_id, decode_id = "2" * 16, "4" * 16

        def resource(role, entries):
            spans = [{"name": name, "traceId": trace, "spanId": span, "parentSpanId": parent,
                      "startTimeUnixNano": start, "endTimeUnixNano": end, "attributes": values}
                     for name, span, parent, start, end, values in entries]
            return {"resource": {"attributes": attributes(**{"service.name": f"dynamo-{role}"})},
                    "scopeSpans": [{"spans": spans}]}

        def operation(role):
            return attributes(**{"dynamo.request.id": request, "dynamo.operation.role": role,
                                  "dynamo.instance.id": "host", "dynamo.process.epoch": role,
                                  "dynamo.operation.id": "1"})

        doc = {"resourceSpans": [resource("frontend", [("http-request", "0" * 15 + "1", None, 1, 2000,
            attributes(request_id=request, x_request_id=offer, ttft_ms=0.001))]),
            resource("prefill", [("request.dispatch", "1" * 16, None, 10, 20, operation("prefill")),
                                  ("engine.generate", prefill_id, "1" * 16, 11, 19, attributes(disagg_role="prefill"))]),
            resource("decode", [("worker.admission", "5" * 16, None, 29, 30, operation("decode")),
                                ("request.dispatch", "3" * 16, None, 30, 40, operation("decode")),
                                ("engine.generate", decode_id, "3" * 16, 31, 39, attributes(disagg_role="decode")),
                                ("response.streaming.decode", "6" * 16, None, 40, 51, operation("decode"))])]}

        def event(kind, seq, role, client, tick, context):
            span_id = prefill_id if role == "prefill" else decode_id
            return {"schemaVersion": 1, "scope": f"glm-c640/{job}/node", "hostname": "node", "pid": client,
                    "processEpoch": role, "sequence": seq, "event": f"firstToken{kind}", "clock": role,
                    "requestId": request, "traceparent": f"00-{trace}-{span_id}-01", "clientId": client,
                    "contextId": context, "nativeContextId": "native", "tokenId": 8, "timestampNs": tick,
                    "holdbackTokens": 0, "laterEngineUpdates": 0, "carriesText": True}

        events = [event("ContextResult", 1, "prefill", 1, 100, "session"),
                  event("Handoff", 2, "prefill", 1, 105, "session"),
                  event("HandoffReceive", 1, "decode", 2, 5, "session"),
                  event("Import", 2, "decode", 2, 7, "native"),
                  event("EngineResult", 3, "decode", 2, 8, "session"),
                  event("RpcYield", 4, "decode", 2, 10, "session")]
        events[3]["scope"] += f"/{job}/node"
        with TemporaryDirectory() as scratch:
            directory = Path(scratch)
            native_trace, tape = (directory / name for name in TRACE_FILES)
            native_trace.write_text(json.dumps(doc) + "\n")
            tape.write_text("".join(MARKER + json.dumps(row) + "\n" for row in events))
            record = {"slurmJobId": job, "arms": {"diagnostic": {"requestId": offer, "traceIdSent": trace}},
                      "traceArtifacts": {name: sha256((directory / name).read_bytes()).hexdigest()
                                         for name in TRACE_FILES}}
            verdict = native_provenance(directory, record, 8)
            self.assertEqual(verdict["status"], "accepted")
            self.assertEqual(verdict["duplicatedLocalScopeSuffixes"], 1)
            self.assertEqual(verdict["hostTrace"]["chainLeanVerdict"]["details"]["joinedOffers"], 1)
            self.assertEqual(native_provenance(directory, record, 9)["status"], "rejected")

            for row in events:
                row["timestampNs"] *= 10
            stages = [dict(event(name, i, "decode", 2, tick, "native"), nativeId=9)
                      for i, (name, tick) in enumerate((("ReceivePosted", 51), ("LocalReady", 53), ("LocalComplete", 54),
                                                        ("LocalComplete", 55), ("ReceivePublished", 62),
                                                        ("ReceivePicked", 64)), start=5)]
            events[3]["nativeId"] = 9

            def checked_stages():
                tape.write_text("".join(MARKER + json.dumps(row) + "\n" for row in (*events, *stages)))
                record["traceArtifacts"][TRACE_FILES[1]] = sha256(tape.read_bytes()).hexdigest()
                return native_provenance(directory, record, 8)

            gathered = dict(event("ResponseGather", 17, "decode", 2, 78, "native"), nativeId=9,
                            preparedNs=72, gatherStartNs=76, rank=0, iteration=3, mode="tp-gather")
            stages.append(gathered)
            expanded = checked_stages()["hostTrace"]["chainLeanVerdict"]["details"]
            self.assertEqual(expanded["offersWithJoinedResponseGather"], 1)
            self.assertEqual([expanded[key] for key in ("importToResponsePreparationP90Ns", "responsePreparationToGatherP90Ns",
                                                       "responseGatherP90Ns", "responseGatherToEngineResultP90Ns")], [2, 4, 2, 2])
            gathered["transferQueue"] = {"queuedNs": 73, "mergedNs": 75, "selectiveEligible": True}
            queued = checked_stages()["hostTrace"]
            self.assertEqual(queued["responseGatherCoverage"]["mergedTransferFlush"], 1)
            self.assertEqual(queued["chainLeanVerdict"]["details"]["offersWithJoinedResponseGather"], 1)
            gathered["gatherOrdinal"] = 11
            owner = dict(event("GatherOwners", 18, "decode", 3, 79, "native"), gatherOrdinal=11,
                         iteration=3, world=32, owners=[{"nativeId": 9, "clientId": 2, "ranks": [0]}])
            stages.append(owner)
            bound = checked_stages()["hostTrace"]
            self.assertEqual(bound["responseGatherCoverage"]["rootConfirmedUniqueOwner"], 1)
            owner["owners"][0]["ranks"].append(31)
            duplicated = checked_stages()["hostTrace"]
            self.assertEqual(duplicated["responseGatherCoverage"]["rootUnconfirmedOwner"], 1)
            owner["owners"][0]["ranks"].pop()
            owner["gatherOrdinal"] -= 1
            stale = checked_stages()["hostTrace"]
            self.assertEqual(stale["responseGatherCoverage"]["rootUnconfirmedOwner"], 1)
            stages.pop()
            del gathered["gatherOrdinal"]
            del gathered["transferQueue"]["mergedNs"]
            with self.assertRaisesRegex(ValueError, "selective eligibility requires"):
                checked_stages()
            gathered["transferQueue"]["mergedNs"] = 77
            with self.assertRaisesRegex(ValueError, "transfer merge is outside"):
                checked_stages()
            del gathered["transferQueue"]
            gathered["timestampNs"] = 81
            overlap = checked_stages()["hostTrace"]
            self.assertEqual(overlap["responseGatherCoverage"]["gatherReturnOverlapsEngineResult"], 1)
            self.assertNotIn("offersWithJoinedResponseGather", overlap["chainLeanVerdict"]["details"])
            gathered["clock"] = "different-clock"
            detached = checked_stages()["hostTrace"]
            self.assertEqual(detached["responseGatherCoverage"]["missingOrAmbiguousProducerImport"], 1)
            gathered["clock"], gathered["timestampNs"] = "decode", 75
            with self.assertRaisesRegex(ValueError, "response gather disagrees"):
                checked_stages()
            stages.pop()

            expanded = checked_stages()["hostTrace"]["chainLeanVerdict"]["details"]
            self.assertEqual(expanded["receiveStageOffers"], 1)
            self.assertEqual(expanded["postToLocalCompletionP90Ns"], 3)
            self.assertEqual(expanded["localReadyStageOffers"], 1)
            self.assertEqual(expanded["postToLocalReadyP90Ns"], 2)
            self.assertEqual(expanded["localReadyToSuccessfulWaitP90Ns"], 1)
            self.assertEqual(expanded["publicationToSchedulerPickupP90Ns"], 2)
            bracket = dict(event("ReceivePollBracket", 16, "decode", 2, 53, "native"), nativeId=9,
                           fetchReturnedNs=51, firstPollBeforeNs=51, lastPendingBeforeNs=52,
                           completedPollBeforeNs=53, completedPollAfterNs=53, polls=3)
            stages.append(bracket)
            details = checked_stages()["hostTrace"]["chainLeanVerdict"]["details"]
            self.assertEqual(details["receivePollBracketsNs"], [{
                "offerId": offer, "polls": 3, "fetchCallNs": 0, "fetchReturnToFirstPollNs": 0,
                "readinessLowerNs": 1, "readinessUpperNs": 2, "positivePollToLocalReadyNs": 0}])
            bracket["lastPendingBeforeNs"] = 54
            self.assertEqual(checked_stages()["status"], "rejected")
            bracket["lastPendingBeforeNs"] = None
            bracket["polls"] = 1
            bracket["firstPollBeforeNs"] = 53
            details = checked_stages()["hostTrace"]["chainLeanVerdict"]["details"]
            self.assertEqual(details["receivePollBracketsNs"][0]["readinessLowerNs"], 0)
            self.assertEqual(details["receivePollBracketsNs"][0]["fetchReturnToFirstPollNs"], 2)
            stages.pop()
            intervals, = expanded["receiveStageIntervalsNs"]
            self.assertEqual(intervals.pop("offerId"), offer)
            self.assertEqual(sum(intervals.values()), expanded["decodeReceiveToImportP90Ns"])
            stages[-1]["pid"] = 10
            self.assertNotIn("receiveStageOffers", checked_stages()["hostTrace"]["chainLeanVerdict"]["details"])
            stages[-1]["pid"] = 2
            stages[-1]["timestampNs"] = 61
            self.assertEqual(checked_stages()["status"], "rejected")
            stages[-1]["timestampNs"] = 64

            phases = [("GenActivated", 50), ("GenAdmitted", 50), ("GenReleased", 50), ("GenPeerOpen", 51)]
            stages.extend(dict(event(name, i, "decode", 2, tick, "native"), nativeId=9)
                          for i, (name, tick) in enumerate(phases, start=11))
            expanded = checked_stages()["hostTrace"]["chainLeanVerdict"]["details"]
            before_post, = expanded["beforePostIntervalsNs"]
            self.assertEqual(before_post.pop("offerId"), offer)
            self.assertEqual(sum(before_post.values()), expanded["receiveToPostP90Ns"])
            self.assertEqual(expanded["beforePostOffers"], 1)
            early_fence = dict(event("GenEarlyFence", 15, "decode", 2, 50, "native"), nativeId=9)
            stages.append(early_fence)
            self.assertEqual(checked_stages()["hostTrace"]["chainLeanVerdict"]["details"]["earlyFenceOfferIds"], [offer])
            early_fence["timestampNs"] = 51
            self.assertEqual(checked_stages()["status"], "rejected")
            stages.pop()
            stages[-1]["pid"] = 10
            self.assertNotIn("beforePostOffers", checked_stages()["hostTrace"]["chainLeanVerdict"]["details"])
            stages[-1]["pid"] = 2
            stages[-1]["timestampNs"] = 52
            self.assertEqual(checked_stages()["status"], "rejected")

            doc["resourceSpans"][-1]["scopeSpans"][0]["spans"][2]["spanId"] = "9" * 16
            native_trace.write_text(json.dumps(doc) + "\n")
            with self.assertRaisesRegex(ValueError, "trace artifacts changed"):
                native_provenance(directory, record, 8)
            record["traceArtifacts"][TRACE_FILES[0]] = sha256(native_trace.read_bytes()).hexdigest()
            self.assertEqual(native_provenance(directory, record, 8)["status"], "inconclusive")
