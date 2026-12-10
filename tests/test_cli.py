import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / ".lake" / "build" / "bin" / "dyno-lean"


def fixture(name):
    return json.loads((ROOT / "examples" / name).read_text())


def expiry_trace():
    trace = fixture("lease-retry.json")
    trace["kind"] = "router-expiry"
    trace["events"] = [
        {"sequence": i, "event": event, "attempt": attempt, "bookingAfter": booking,
         "outcome": outcome, "publishedFreeCount": publications}
        for i, (event, attempt, booking, outcome, publications) in enumerate([
            ("book", 1, 1, "applied", 0),
            ("expireLocal", 1, None, "applied", 0),
            ("book", 2, 2, "applied", 0),
            ("expireLocal", 1, 2, "no_change", 0),
            ("free", 2, None, "applied", 1),
        ])
    ]
    return trace


class DynoLeanTests(unittest.TestCase):
    def test_live_serving_reference_rejects_wrong_output_with_valid_timing(self):
        row = {"ordinal": 0, "dispatchDelayNs": 1, "ttftNs": 5, "elapsedNs": 8, "completionTokens": 4}
        ledger = {"schemaVersion": 1, "kind": "fixed-offer-http", "requests": 1, "outputTokens": 4,
                  "ttftSloNs": 6, "responseSloNs": 9, "observations": [row]}
        code, verdict = self.check("check-live-serving", ledger)
        self.assertEqual((code, verdict["details"]), (0, {"offered": 1, "qualified": 1}))

        reference = {"outputSha256": "a" * 64, "finish": "length"}
        ledger["reference"] = reference
        row.update(reference)
        code, verdict = self.check("check-live-serving", ledger)
        self.assertEqual((code, verdict["reward"], verdict["details"]["referenceMatched"]), (0, 1, True))
        for field, changed in (("outputSha256", "b" * 64), ("finish", "stop")):
            with self.subTest(field=field):
                ledger["observations"] = [{**row, field: changed}]
                code, verdict = self.check("check-live-serving", ledger)
                self.assertEqual((code, verdict["reason"]), (1, "completion_reference_mismatch"))

    def test_sandbox_receipt_replay_rejects_duplicate_work_and_scope_leaks(self):
        archive = ROOT / "experiments/results/sandbox-receipt-lean.json"
        capture = json.loads(archive.read_text())["proof"]["capture"]
        code, verdict = self.check("check-sandbox-receipt", capture)
        self.assertEqual((code, verdict["status"], verdict["details"]["operations"]), (0, "accepted", 24))

        run = capture["runs"][0]
        retry = run["observations"][6]
        retry["verifierStarts"] = 1
        code, verdict = self.check("check-sandbox-receipt", capture)
        self.assertNotEqual(code, 0)
        self.assertEqual(verdict["status"], "rejected")
        retry["verifierStarts"] = 0

        run["observations"][3] = retry.copy()
        code, verdict = self.check("check-sandbox-receipt", capture)
        self.assertNotEqual(code, 0)
        self.assertEqual(verdict["status"], "rejected")

    def test_hard_affinity_checks_workers_turns_and_completion_accounting(self):
        workers = [2**63 + 3, 2**64 - 1]
        turns = [{"firstWorkerId": worker, "returnWorkerId": worker} for worker in workers] * 2
        receipt = {"kind": "deepseek-v41-flash-two-worker-routing-qualification", "workerIds": workers,
                   "directRoutes": workers, "sessionRoutes": turns, "completed": 10}

        code, verdict = self.check("check-hard-affinity", receipt)
        self.assertEqual((code, verdict["status"]), (0, "accepted"))
        self.assertEqual(verdict["details"], {"directWorkers": 2, "retainedSessions": 4, "completedRequests": 10})

        switched = {"firstWorkerId": workers[0], "returnWorkerId": workers[1]}
        unknown = {"firstWorkerId": 7, "returnWorkerId": 7}
        for change in ({"sessionRoutes": [switched, *turns[1:]]}, {"sessionRoutes": [unknown, *turns[1:]]},
                       {"directRoutes": workers[::-1]}, {"completed": 9},
                       {"workerIds": [7, 7], "directRoutes": [7, 7], "sessionRoutes": [unknown] * 4}):
            with self.subTest(change=change):
                code, verdict = self.check("check-hard-affinity", {**receipt, **change})
                self.assertEqual((code, verdict["reason"]), (1, "hard_affinity_receipt_mismatch"))

    def test_event_residency_checks_rank_attribution_and_engine_reported_cache_reuse(self):
        def snapshot(when, seeded=None):
            return {"blockSize": 16, "numBlocks": 3, "seenNs": when,
                    "workers": [{"workerId": worker, "rank": 0, "deviceBlocks": 3 if worker == seeded else 0}
                                for worker in (1, 2)]}

        cases = [{"seedTargetWorkerId": seeded, "seedWorkerId": seeded, "before": snapshot(10), "after": snapshot(12, seeded),
                  "replays": [{"targetWorkerId": worker, "workerId": worker, "cachedPromptTokens": 48 if worker == seeded else 0}
                              for worker in (1, 2)]} for seeded in (1, 2, 1, 2)]
        receipt = {"kind": "deepseek-v41-event-residency-audit", "useKvEvents": True, "workerIds": [1, 2],
                   "blockSize": 16, "expectedWarmBlocks": 3, "cases": cases}
        code, verdict = self.check("check-event-residency", receipt)
        self.assertEqual((code, verdict["details"]["checkedPinnedReplays"], verdict["details"]["warmCachedTokens"]), (0, 8, 48))

        missing = {**receipt, "cases": [{**case, "after": snapshot(12)} for case in cases]}
        code, verdict = self.check("check-event-residency", missing)
        self.assertEqual((code, verdict["reason"], verdict["details"]["missedWarmPrefixes"]),
                         (1, "event_residency_index_missed_engine_reuse", 4))

        cases[0]["replays"][0]["cachedPromptTokens"] = 16
        code, verdict = self.check("check-event-residency", receipt)
        self.assertEqual((code, verdict["reason"]), (1, "event_residency_engine_cache_mismatch"))

        cases[0]["replays"][0]["cachedPromptTokens"] = None
        code, verdict = self.check("check-event-residency", receipt)
        self.assertEqual((code, verdict["reason"]), (3, "event_residency_missing_engine_cache_accounting"))

        cases[0]["after"]["workers"][0]["rank"] = 1
        code, verdict = self.check("check-event-residency", receipt)
        self.assertEqual((code, verdict["reason"]), (3, "event_residency_incomplete_index_observation"))

    def test_frontend_pressure_requires_fresh_per_worker_samples_and_matched_timing(self):
        def snapshot(when, loaded=None):
            return {"startedNs": when, "seenNs": when + 1, "workers": [
                {"workerId": worker, "rank": 0, "prefillTokens": 81 if worker == loaded else 0}
                for worker in (1, 2)]}

        def probe(worker, elapsed):
            return {"workerId": worker, "offeredNs": 20, "firstTokenNs": elapsed,
                    "cachedPromptTokens": 0, "nativeOutputSha256": "a" * 64}

        cases = [{"loadedWorkerId": worker, "backgroundWorkers": [worker] * 4, "promptSha256": str(index) * 64,
                  "before": snapshot(0), "during": snapshot(10, worker), "after": snapshot(30),
                  "loadedProbe": probe(worker, 19), "idleProbe": probe(3 - worker, 11)}
                 for index, worker in enumerate((1, 2, 1, 2))]
        receipt = {"schemaVersion": 1, "kind": "dynamo-frontend-pressure-audit", "workerIds": [1, 2],
                   "sampleBudgetNs": 10, "cases": cases}
        code, verdict = self.check("check-frontend-pressure", receipt)
        self.assertEqual((code, verdict["details"]["loadedMinusIdleFirstTokenNs"]), (0, [8] * 4))

        cold = probe(1, 25)
        warm = {**probe(1, 9), "offeredNs": 35, "cachedPromptTokens": 512}
        receipt["sameWorkerCacheControls"] = [{"targetWorkerId": 1, "cold": cold, "warm": warm},
                                              {"targetWorkerId": 2, "cold": cold, "warm": warm}]
        code, verdict = self.check("check-frontend-pressure", receipt)
        self.assertEqual((code, verdict["details"]["sameWorkerMatchedCachePairs"],
                          verdict["details"]["sameWorkerColdMinusWarmFirstTokenNs"]), (0, 1, [16]))

        for change in ({"sampleBudgetNs": 9}, {"cases": [{**cases[0], "during": {
            **cases[0]["during"], "workers": cases[0]["during"]["workers"][:1]}}, *cases[1:]]}):
            with self.subTest(change=change):
                code, verdict = self.check("check-frontend-pressure", {**receipt, **change})
                self.assertEqual((code, verdict["reason"]), (3, "frontend_pressure_missing_fresh_isolated_contrast"))

        cases[0]["idleProbe"]["nativeOutputSha256"] = "b" * 64
        code, verdict = self.check("check-frontend-pressure", receipt)
        self.assertEqual((code, verdict["reason"], verdict["details"]["matchedTimingPairs"]),
                         (3, "frontend_pressure_timing_pairs_not_comparable", 3))

    def test_affinity_crossover_requires_an_unbound_control_to_choose_the_other_worker(self):
        pairs = [{"seededTargetId": worker, "firstWorkerId": worker, "returnWorkerId": worker,
                  "warmupWorkerId": other, "unboundWorkerId": other} for worker, other in ((1, 2), (2, 1))] * 2
        receipt = {"kind": "deepseek-v41-flash-affinity-crossover", "workerIds": [1, 2],
                   "directRoutes": [1, 2], "sessionRoutes": pairs, "completed": 18}
        code, verdict = self.check("check-hard-affinity", receipt)
        self.assertEqual((code, verdict["details"]["engagedControls"]), (0, 4))

        pairs[0] = {**pairs[0], "unboundWorkerId": 1}
        code, verdict = self.check("check-hard-affinity", receipt)
        self.assertEqual((code, verdict["status"], verdict["details"]["engagedControls"]), (3, "inconclusive", 3))

        pairs[0] = {**pairs[0], "unboundWorkerId": 2, "returnWorkerId": 2}
        code, verdict = self.check("check-hard-affinity", receipt)
        self.assertEqual((code, verdict["reason"]), (1, "hard_affinity_moved_a_session"))

    def test_same_worker_quality_distinguishes_repeatability_from_cache_state(self):
        cases = []
        for worker in (1, 2):
            for length in (513, 8193):
                for seed in (None, 7):
                    prefix = f"{worker}-{length}-{seed}"
                    phases = [("cold", "a"), ("warm", "a"), ("cold", "b"), ("warm", "a"), ("cold", "c")]
                    samples = [{"workerId": worker, "expectedCache": cache, "salt": f"{prefix}-{salt}",
                                "cachedPromptTokens": 0 if cache == "cold" else 512,
                                "nativeTokens": [5, 6] if cache == "cold" or seed is not None else [7, 8]}
                               for cache, salt in phases]
                    cases.append({"targetWorkerId": worker, "promptTokens": length, "seed": seed, "samples": samples})
        receipt = {"schemaVersion": 1, "kind": "deepseek-same-worker-quality-controls", "workerIds": [1, 2], "cases": cases}
        code, verdict = self.check("check-same-worker-quality", receipt)
        details = verdict["details"]
        self.assertEqual((code, details["checkedQualityCases"], details["coldRepeatableCases"],
                          details["warmRepeatableCases"], details["coldWarmEqualCases"]), (0, 8, 8, 8, 4))
        cases[0]["samples"][2]["cachedPromptTokens"] = 512
        code, verdict = self.check("check-same-worker-quality", receipt)
        self.assertEqual((code, verdict["details"]["checkedQualityCases"]), (3, 7))

    def test_one_turn_guard_rechecks_native_routes_and_rejects_a_wrong_rank(self):
        path = ROOT / "experiments/results/deepseek-v41-one-turn-affinity-guard.json"
        receipt = json.loads(path.read_text())["nativeReplay"]
        code, verdict = self.check("check-one-turn-guard-replay", receipt)
        self.assertEqual((code, verdict["details"]["checkedReplayCases"], verdict["details"]["authorizedMoves"]),
                         (0, 11, 1))

        cases = receipt["cases"]
        eligible = next(index for index, row in enumerate(cases) if row["label"] == "eligible")
        cases[eligible] = {**cases[eligible], "selectedRank": 1}
        code, verdict = self.check("check-one-turn-guard-replay", receipt)
        self.assertEqual((code, verdict["reason"]), (1, "one_turn_guard_replay_diverged_from_verified_decision"))

    def test_affinity_cost_filters_different_outputs_and_missing_cache_contrasts(self):
        digest = "a" * 64
        same = {"unboundFirstTokenNs": 12, "returnFirstTokenNs": 20, "unboundCachedPromptTokens": 50,
                "returnCachedPromptTokens": 0, "unboundNativeOutputSha256": digest, "returnNativeOutputSha256": digest}
        pair = {"seededTargetId": 1, "firstWorkerId": 1, "returnWorkerId": 1, "warmupWorkerId": 2, "unboundWorkerId": 2}
        reverse = {"seededTargetId": 2, "firstWorkerId": 2, "returnWorkerId": 2, "warmupWorkerId": 1, "unboundWorkerId": 1}
        receipt = {"kind": "deepseek-v41-flash-affinity-crossover", "workerIds": [1, 2], "directRoutes": [1, 2], "completed": 18,
                   "sessionRoutes": [{**pair, **same}, {**reverse, **same, "returnFirstTokenNs": 11},
                                     {**pair, **same, "returnNativeOutputSha256": "b" * 64},
                                     {**reverse, **same, "unboundCachedPromptTokens": None}]}
        code, verdict = self.check("check-hard-affinity", receipt)
        self.assertEqual(code, 0)
        self.assertEqual(verdict["details"]["matchedCacheCostPairs"], 2)
        self.assertEqual(verdict["details"]["coldMinusWarmFirstTokenNs"], [8, -1])

    def test_passive_timeline_rejects_submission_before_receive_consumption(self):
        work = {"schemaVersion": 1, "kind": "passive-handoff-workload", "offerIds": ["offer"]}
        row = {"offerId": "offer", "attemptId": "retry", "arrivalNs": 1, "publishedNs": 2, "consumedNs": 4,
               "submittedNs": 5, "firstTokenNs": 9, "publishedPass": 1, "consumedPass": 2, "submittedPass": 2}
        data = {"schemaVersion": 1, "kind": "passive-handoff-observations", "samples": [row]}
        code, verdict = self.check("check-passive-handoff", work, data)
        self.assertEqual((code, verdict["details"]["checkedOffers"]), (0, 1))
        row["submittedPass"] = 1
        code, verdict = self.check("check-passive-handoff", work, data)
        self.assertEqual((code, verdict["reason"]), (1, "invalid_passive_handoff_timeline"))

    def test_device_timeline_rejects_a_swap_or_a_missing_launch(self):
        offer_ids = ["first", "second"]
        expected = {"schemaVersion":1,"kind":"decode-device-workload","offerIds":offer_ids}
        samples = [{"offerId":offer,"attemptId":f"attempt-{offer}","batchId":7,"kvUsableNs":4,
                    "scheduledNs":5,"launchNs":8,"deviceStartNs":12,"deviceEndNs":14} for offer in offer_ids]
        actual = {"schemaVersion":1,"kind":"decode-device-observations","samples":samples}
        code, verdict = self.check("check-device-timeline", expected, actual)
        self.assertEqual((code, verdict["details"]["checkedOffers"]), (0, 2))
        samples[1]["launchNs"] = 9
        code, verdict = self.check("check-device-timeline", expected, actual)
        self.assertEqual((code, verdict["reason"]), (1, "invalid_decode_device_timeline"))
        samples[1].pop("launchNs")
        code, verdict = self.check("check-device-timeline", expected, actual)
        self.assertEqual((code, verdict["status"]), (2, "invalid_input"))

    def test_native_forward_cadence_accounts_for_intervening_forwards(self):
        def arm(windows):
            return {"steps": [{"batch": batch, "beginNs": start, "endNs": end}
                              for batch, (start, end) in enumerate(windows, 1)],
                    "tail": [{"offerId": "slow-offer", "tokenIds": [1, 2, 3], "batchIds": [1, 3, 4]}]}

        command = "check-native-forward-cadence"
        receipt = {"schemaVersion": 1, "kind": "native-forward-cadence", "tailOfferIds": ["slow-offer"],
                   "tokensPerOffer": 3, "baseline": arm([(0, 3), (5, 9), (10, 12), (13, 14)]),
                   "candidate": arm([(0, 2), (3, 4), (6, 8), (9, 10)])}
        code, verdict = self.check(command, receipt)
        self.assertEqual((code, verdict["reason"]), (0, "native_forward_cadence_partition_checked"))
        self.assertEqual(verdict["details"]["reductionTotalsNs"], {
            "total": 4, "producingForward": 1, "interveningForwards": 3, "outsideRecordedForwards": 0})

        candidate = receipt["candidate"]
        path = candidate["tail"][0]
        for broken, reason in (
            ({**candidate, "tail": [{**path, "tokenIds": [1, 2, 4]}]}, "native_forward_cadence_tokens_differ"),
            ({**candidate, "tail": [{**path, "batchIds": [1, 1, 4]}]}, "invalid_native_forward_cadence_windows"),
            (arm([(0, 3), (2, 4), (6, 8), (9, 10)]), "invalid_native_forward_cadence_windows"),
        ):
            with self.subTest(candidate=broken):
                code, verdict = self.check(command, {**receipt, "candidate": broken})
                self.assertEqual((code, verdict["reason"]), (1, reason))

    def check(self, command, *artifacts):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index, artifact in enumerate(artifacts):
                path = Path(directory) / f"input-{index}.json"
                path.write_text(artifact if isinstance(artifact, str) else json.dumps(artifact))
                paths.append(str(path))
            result = subprocess.run([BIN, command, *paths], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.stderr, "")
        verdict = json.loads(result.stdout)
        self.assertEqual(verdict["schemaVersion"], 1)
        return result.returncode, verdict

    def test_picker_checks_binary64_threshold_and_last_row_fallback(self):
        def bits(value):
            return int.from_bytes(struct.pack(">d", value), "big")

        weights = [bits(1.0), bits(1.0)]
        # Seven sequential additions of 1/7 finish below the largest draw below 1.
        cases = [
            {"weights": weights, "sample": bits(0.5), "selected": 0},
            {"weights": weights, "sample": bits(0.5) + 1, "selected": 1},
            {"weights": [0, 0, 0], "sample": bits(0.25), "selected": 2},
            {"weights": [bits(1.0)] * 7, "sample": bits(1.0) - 1, "selected": 6},
        ]
        artifact = {"schemaVersion": 1, "kind": "worker-picker-sampling", "cases": cases}
        code, verdict = self.check("check-picker", artifact)
        self.assertEqual((code, verdict["details"]["checked"]), (0, 4))

        cases[1]["selected"] = 0
        code, verdict = self.check("check-picker", artifact)
        self.assertEqual((code, verdict["reason"]), (1, "picker_row_mismatch"))
        self.assertEqual(verdict["details"], {"case": 1, "expectedRow": 1, "observedRow": 0})

        cases[1]["sample"] = 2**64
        code, verdict = self.check("check-picker", artifact)
        self.assertEqual((code, verdict["status"]), (2, "invalid_input"))

    def test_hash_check_counts_eagle_boundary_and_reports_chain_mismatch(self):
        observation = {
            "tokenCount": 9,
            "blockSize": 4,
            "eagle": True,
            "blocks": [2**64 - 1, 5],
            "sequence": [2**64 - 1, 7],
            "referenceBlocks": [2**64 - 1, 5],
            "referenceSequence": [2**64 - 1, 7],
        }
        case = {"schemaVersion": 1, "kind": "request-hash-layout", "cases": [observation]}
        code, verdict = self.check("check-hashes", case)
        self.assertEqual((code, verdict["details"]["windows"]), (0, 2))

        observation["sequence"][1] = 8
        code, verdict = self.check("check-hashes", case)
        self.assertEqual((code, verdict["reason"]), (1, "hash_value_mismatch"))
        self.assertEqual(verdict["details"], {
            "case": 0, "stream": "sequence", "window": 1, "expected": 7, "observed": 8,
        })

        observation["tokenCount"] = 8
        code, verdict = self.check("check-hashes", case)
        self.assertEqual((code, verdict["reason"]), (1, "hash_window_count_mismatch"))
        self.assertEqual(verdict["details"]["expected"], 1)

        observation["blocks"][0] = 2**64
        code, verdict = self.check("check-hashes", case)
        self.assertEqual((code, verdict["status"]), (2, "invalid_input"))

    def test_transfer_oracle_checks_ties_boundaries_and_the_returned_prefix(self):
        case = {
            "schemaVersion": 1,
            "kind": "kv-transfer-source-choices",
            "cases": [{
                "sources": [
                    {"id": 3, "start": 2, "end": 5},
                    {"id": 2, "start": 0, "end": 4},
                    {"id": 1, "start": 2, "end": 5},
                ],
                "answers": [
                    {"localPrefix": 0, "selected": 2, "prefixBlocks": 4},
                    {"localPrefix": 2, "selected": 1, "prefixBlocks": 5},
                    {"localPrefix": 5, "selected": None, "prefixBlocks": None},
                ],
            }],
        }
        code, verdict = self.check("check-transfer", case)
        self.assertEqual((code, verdict["status"], verdict["details"]["checked"]), (0, "accepted", 3))

        answer = case["cases"][0]["answers"][1]
        answer["prefixBlocks"] = 4
        code, verdict = self.check("check-transfer", case)
        self.assertEqual((code, verdict["reason"]), (1, "transfer_source_mismatch"))
        self.assertEqual((verdict["details"]["predictedPrefixBlocks"],
                          verdict["details"]["observedPrefixBlocks"]), (5, 4))

        answer["prefixBlocks"] = 5
        answer["selected"] = 3
        code, verdict = self.check("check-transfer", case)
        self.assertEqual((code, verdict["details"]["predictedId"]), (1, 1))

        del answer["selected"]
        code, verdict = self.check("check-transfer", case)
        self.assertEqual((code, verdict["status"]), (2, "invalid_input"))

    def test_projection_oracle_checks_longest_prefix_for_each_registered_rank(self):
        first_hash = 2**64 - 1
        first_rank = {"workerId": 7, "rank": 0}
        second_rank = {"workerId": 7, "rank": 1}
        other_worker = {"workerId": 8, "rank": 0}
        idle_rank = {"workerId": 9, "rank": 0}
        query = [first_hash, 2, 3, 4, 5]
        observation = {
            "registeredRanks": [first_rank, second_rank, other_worker, idle_rank],
            "activePrompts": [
                {**first_rank, "sequence": [first_hash, 2, 8, 4, 5]},
                {**first_rank, "sequence": [first_hash, 2, 3, 8]},
                {**first_rank, "sequence": [first_hash, 2, 3, 8]},
                {**second_rank, "sequence": query},
                {**other_worker, "sequence": [first_hash, 9, 3, 4]},
            ],
            "query": query,
            "projections": [
                {**idle_rank, "overlapBlocks": 0, "additionalActiveBlocks": 5},
                {**first_rank, "overlapBlocks": 3, "additionalActiveBlocks": 2},
                {**other_worker, "overlapBlocks": 1, "additionalActiveBlocks": 4},
                {**second_rank, "overlapBlocks": 5, "additionalActiveBlocks": 0},
            ],
        }
        without_hashes = {
            **observation,
            "query": None,
            "projections": [
                {**rank, "overlapBlocks": 0, "additionalActiveBlocks": 0}
                for rank in observation["registeredRanks"]
            ],
        }
        artifact = {
            "schemaVersion": 1,
            "kind": "slot-tracker-projections",
            "cases": [observation, without_hashes, {**without_hashes, "query": []}],
        }
        code, verdict = self.check("check-projections", artifact)
        self.assertEqual((code, verdict["status"], verdict["details"]["checked"]), (0, "accepted", 12))

        first_projection = observation["projections"][1]
        first_projection["additionalActiveBlocks"] = 1
        code, verdict = self.check("check-projections", artifact)
        self.assertEqual((code, verdict["reason"]), (1, "projection_blocks_mismatch"))
        self.assertEqual(verdict["details"], {
            "case": 0, **first_rank,
            "expected": {"overlapBlocks": 3, "additionalActiveBlocks": 2},
            "observed": {"overlapBlocks": 3, "additionalActiveBlocks": 1},
        })

        first_projection["additionalActiveBlocks"] = 2
        first_projection["overlapBlocks"] = 4
        code, verdict = self.check("check-projections", artifact)
        self.assertEqual((code, verdict["reason"]), (1, "projection_blocks_mismatch"))
        first_projection["overlapBlocks"] = 3

        last_projection = observation["projections"].pop()
        code, verdict = self.check("check-projections", artifact)
        self.assertEqual((code, verdict["reason"]), (1, "missing_projection_rank"))
        self.assertEqual(verdict["details"], {"case": 0, **second_rank})

        observation["projections"].append(first_projection)
        code, verdict = self.check("check-projections", artifact)
        self.assertEqual((code, verdict["reason"]), (1, "duplicate_projection_rank"))

        observation["projections"][-1] = {**last_projection, "rank": 2}
        code, verdict = self.check("check-projections", artifact)
        self.assertEqual((code, verdict["reason"]), (1, "unexpected_projection_rank"))

    def test_replays_late_cleanup_without_touching_the_replacement(self):
        code, verdict = self.check("replay", fixture("lease-retry.json"))
        self.assertEqual((code, verdict["status"], verdict["reward"]), (0, "accepted", None))
        self.assertEqual(verdict["details"]["finalBooking"], 1)

    def test_reports_first_booking_mismatch(self):
        trace = fixture("lease-retry.json")
        trace["events"][4]["bookingAfter"] = None
        code, verdict = self.check("replay", trace)
        self.assertEqual((code, verdict["status"], verdict["reason"]), (1, "rejected", "booking_mismatch"))
        self.assertEqual(verdict["details"]["sequence"], 4)
        self.assertEqual(verdict["details"]["predictedBooking"], 1)

    def test_loss_stays_inconclusive_even_if_the_remainder_could_match(self):
        trace = fixture("lease-retry.json")
        del trace["events"][1]
        code, verdict = self.check("replay", trace)
        self.assertEqual((code, verdict["status"], verdict["reason"]),
                         (3, "inconclusive", "noncontiguous_sequence"))
        trace["capture"]["complete"] = False
        code, verdict = self.check("replay", trace)
        self.assertEqual((code, verdict["reason"], verdict["reward"]), (3, "capture_incomplete", None))

    def test_declared_incomplete_capture_does_not_decode_partial_events(self):
        trace = fixture("lease-retry.json")
        trace["capture"]["complete"] = False
        del trace["events"][-1]["bookingAfter"]
        code, verdict = self.check("replay", trace)
        self.assertEqual((code, verdict["reason"]), (3, "capture_incomplete"))
        trace["capture"]["complete"] = True
        code, verdict = self.check("replay", trace)
        self.assertEqual((code, verdict["status"]), (2, "invalid_input"))

    def test_expected_event_count_detects_a_renumbered_or_truncated_suffix(self):
        trace = fixture("lease-retry.json")
        trace["capture"]["expectedEvents"] = len(trace["events"])
        trace["events"].pop()
        code, verdict = self.check("replay", trace)
        self.assertEqual((code, verdict["reason"]), (3, "event_count_mismatch"))
        self.assertEqual((verdict["details"]["expectedEvents"], verdict["details"]["recordedEvents"]), (5, 4))

    def test_batch_reports_mixed_outcomes_at_their_original_line_numbers(self):
        good = fixture("lease-retry.json")
        rejected = fixture("lease-retry.json")
        rejected["events"][-1]["bookingAfter"] = None
        incomplete = fixture("lease-retry.json")
        incomplete["capture"]["complete"] = False
        records = (json.dumps(good), "{", json.dumps(rejected), json.dumps(incomplete))
        code, verdict = self.check("replay-batch", "\r\n".join(records) + "\r\n")
        self.assertEqual((code, verdict["reason"], verdict["reward"]), (2, "batch_checked", None))
        self.assertEqual(verdict["details"]["counts"], {
            "accepted": 1, "invalid_input": 1, "rejected": 1, "inconclusive": 1,
        })
        self.assertEqual([(row["line"], row["verdict"]["status"]) for row in verdict["details"]["results"]],
                         [(1, "accepted"), (2, "invalid_input"), (3, "rejected"), (4, "inconclusive")])

    def test_missing_observation_is_not_an_explicit_null(self):
        trace = fixture("lease-retry.json")
        del trace["events"][2]["bookingAfter"]
        code, verdict = self.check("replay", trace)
        self.assertEqual((code, verdict["status"], verdict["reward"]), (2, "invalid_input", None))
        self.assertIn("events[2]: bookingAfter", verdict["details"]["message"])

    def test_unsupported_version_does_not_reach_the_model(self):
        trace = fixture("lease-retry.json")
        trace["schemaVersion"] = 2
        code, verdict = self.check("replay", trace)
        self.assertEqual((code, verdict["status"]), (2, "invalid_input"))
        self.assertIn("unsupported schemaVersion", verdict["details"]["message"])

    def test_expiry_checks_replica_publication(self):
        trace = expiry_trace()
        code, verdict = self.check("replay", trace)
        self.assertEqual((code, verdict["reason"], verdict["details"]["publishedFreeCount"]),
                         (0, "trace_conforms", 1))
        trace["events"][1]["publishedFreeCount"] = 1
        code, verdict = self.check("replay", trace)
        self.assertEqual((code, verdict["reason"], verdict["details"]["sequence"]),
                         (1, "expiry_snapshot_mismatch", 1))
        self.assertEqual(verdict["details"]["predicted"]["publishedFreeCount"], 0)

    def test_expiry_checks_stale_mutation_result(self):
        trace = expiry_trace()
        trace["events"][3]["outcome"] = "applied"
        code, verdict = self.check("replay", trace)
        self.assertEqual((code, verdict["reason"], verdict["details"]["sequence"]),
                         (1, "expiry_snapshot_mismatch", 3))
        self.assertEqual(verdict["details"]["predicted"]["outcome"], "no_change")

    def test_schedule_earns_reward_at_the_proven_model_bound(self):
        code, verdict = self.check("check-schedule", fixture("pipeline-workload.json"),
                                   fixture("pipeline-schedule.json"))
        self.assertEqual((code, verdict["status"], verdict["reward"]), (0, "accepted", 1))
        self.assertEqual(verdict["details"]["completions"], 2)
        self.assertEqual(verdict["details"]["upperBound"], 2)

    def test_candidate_cannot_lower_the_trusted_target(self):
        candidate = fixture("pipeline-schedule.json")
        candidate["jobs"] = []
        candidate["minCompletions"] = 0
        code, verdict = self.check("check-schedule", fixture("pipeline-workload.json"), candidate)
        self.assertEqual((code, verdict["reason"], verdict["reward"]), (1, "below_target", 0))

    def test_schedule_rejects_resource_overlap(self):
        candidate = fixture("pipeline-schedule.json")
        candidate["jobs"][1]["decodeWorker"] = 0
        code, verdict = self.check("check-schedule", fixture("pipeline-workload.json"), candidate)
        self.assertEqual((code, verdict["reason"], verdict["reward"]), (1, "schedule_infeasible", 0))
        self.assertEqual(verdict["details"]["constraint"], "decode_overlap")
        self.assertEqual(verdict["details"]["requests"], [0, 1])

    def test_resource_floor_checks_claim_and_elapsed_budget(self):
        artifact = {"schemaVersion": 1, "kind": "resource-floor", "bytes": 5,
                    "peakBytesPerSecond": 2_000_000_000, "claimedFloorNs": 2, "elapsedNs": 3}
        for update, expected in (({}, "resource_floor_conforms"),
                                 ({"claimedFloorNs": 1}, "resource_floor_mismatch"),
                                 ({"elapsedNs": 2}, "observation_exceeds_rate_ceiling")):
            with self.subTest(update=update):
                code, verdict = self.check("check-resource-floor", {**artifact, **update})
                self.assertEqual((code, verdict["reason"]), (int(bool(update)), expected))

    def test_codesign_accounts_for_failures_and_checks_factor_assignment(self):
        offers = [{"id": name, "arrivalUs": 0, "inputTokens": 2, "outputTokens": 2} for name in ("a", "b")]
        workload = {"schemaVersion": 1, "kind": "codesign-workload", "requests": offers,
                    "ttftUs": 10, "meanItlUs": 10, "responseUs": 30, "windowUs": 100, "gpuCount": 2,
                    "routerBaseline": "r0", "routerCandidate": "r1", "engineBaseline": "e0", "engineCandidate": "e1"}
        good = [{**offer, "status": "completed", "emittedTokens": 2, "firstTokenUs": 8,
                 "lastTokenUs": 12, "terminalUs": 13} for offer in offers]
        failed = [{**offer, "status": "failed", "emittedTokens": 0, "firstTokenUs": None,
                   "lastTokenUs": None, "terminalUs": 13} for offer in offers]
        observations = {"schemaVersion": 1, "kind": "codesign-observations",
                        "baseline": {"router": "r0", "engine": "e0", "outcomes": [good[0], failed[1]]},
                        "routerOnly": {"router": "r1", "engine": "e0", "outcomes": failed},
                        "engineOnly": {"router": "r0", "engine": "e1", "outcomes": good},
                        "joint": {"router": "r1", "engine": "e1", "outcomes": good}}
        code, verdict = self.check("check-codesign", workload, observations)
        self.assertEqual((code, verdict["reason"]), (0, "codesign_ledgers_conform"))
        details = verdict["details"]
        self.assertEqual(details["arms"]["baseline"], {"qualified": 1, "failed": 1})
        self.assertEqual(details["gpuMicrosecondsPerArm"], 200)
        self.assertEqual((details["routerEffect"], details["engineEffect"], details["jointEffect"],
                          details["interaction"]), (-1, 1, 1, 1))

        streamed = json.loads(json.dumps(observations))
        for arm in ("baseline", "routerOnly", "engineOnly", "joint"):
            for row in streamed[arm]["outcomes"]:
                row["tokenChunks"] = ([{"atUs": 8, "count": 1}, {"atUs": 12, "count": 1}]
                                      if row["status"] == "completed" else [])
        workload_with_chunks = {**workload, "captureStreamDetails": True}
        code, verdict = self.check("check-codesign", workload_with_chunks, streamed)
        self.assertEqual(code, 0)
        self.assertEqual(verdict["details"]["arms"]["baseline"]["streamObservationsChecked"], 2)
        bad_row = streamed["baseline"]["outcomes"][0]
        for chunks in ([{"atUs": 8, "count": 1}, {"atUs": 12, "count": 2}],
                       [{"atUs": 8, "count": 0}, {"atUs": 12, "count": 2}],
                       [{"atUs": 12, "count": 1}, {"atUs": 8, "count": 1}]):
            bad_row["tokenChunks"] = chunks
            code, verdict = self.check("check-codesign", workload_with_chunks, streamed)
            self.assertEqual((code, verdict["reason"]), (1, "codesign_invalid_stream_chunks"))
        bad_row.update(tokenChunks=[{"atUs": 8, "count": 2}], lastTokenUs=8)
        code, verdict = self.check("check-codesign", workload_with_chunks, streamed)
        self.assertEqual((code, verdict["reason"]), (0, "codesign_ledgers_conform"))

        for override, reason in (({"engine": "e1"}, "codesign_arm_mismatch"),
                                 ({"outcomes": [good[0]]}, "codesign_invalid_ledger"),
                                 ({"outcomes": [good[0], good[0]]}, "codesign_invalid_ledger")):
            with self.subTest(override=override):
                changed = {**observations, "baseline": {**observations["baseline"], **override}}
                code, verdict = self.check("check-codesign", workload, changed)
                self.assertEqual((code, verdict["reason"], verdict["details"]["arm"]), (1, reason, "baseline"))

    def test_engine_replay_checks_queue_residence_on_the_request_timeline(self):
        offer = {"id": "offer", "arrivalUs": 10, "inputTokens": 8, "outputTokens": 2}
        workload = {"schemaVersion": 1, "kind": "engine-replay-workload", "ttftUs": 20, "meanItlUs": 20,
                    "requests": [offer]}
        interval = {"enteredUs": 10, "releasedUs": 17, "reportedWaitUs": 7}
        row = {**offer, "firstTokenUs": 20, "lastTokenUs": 25, "terminalUs": 25, "queue": interval}
        artifact = {"schemaVersion": 1, "kind": "engine-replay-queue-completions", "requests": [row]}
        code, verdict = self.check("check-engine-replay", workload, artifact)
        self.assertEqual((code, verdict["reason"]), (0, "completion_and_queue_ledger_checked"))
        self.assertEqual(verdict["details"], {"offered": 1, "completed": 1, "qualifying": 1, "queued": 1,
                                              "queueWaitUs": 7})

        for corruption in ({"reportedWaitUs": 1}, {"enteredUs": 9, "reportedWaitUs": 8},
                           {"releasedUs": 21, "reportedWaitUs": 11}):
            with self.subTest(corruption=corruption):
                observed = {**artifact, "requests": [{**row, "queue": {**interval, **corruption}}]}
                code, verdict = self.check("check-engine-replay", workload, observed)
                self.assertEqual((code, verdict["reason"], verdict["details"]["requestId"]),
                                 (1, "invalid_queue_ledger", "offer"))

        del row["queue"]
        code, verdict = self.check("check-engine-replay", workload, artifact)
        self.assertEqual((code, verdict["status"]), (2, "invalid_input"))
        code, verdict = self.check("check-engine-replay", workload, {**artifact, "kind": "engine-replay-completions"})
        self.assertEqual((code, verdict["details"]), (0, {"offered": 1, "completed": 1, "qualifying": 1}))

    def test_engine_replay_checks_readmissions_joined_to_router_release(self):
        offer = {"id": "offer", "arrivalUs": 10, "inputTokens": 8, "outputTokens": 2}
        workload = {"schemaVersion": 1, "kind": "engine-replay-workload", "ttftUs": 20, "meanItlUs": 20,
                    "requests": [offer]}
        admissions = [{"ordinal": 0, "atUs": 19, "isReadmission": False},
                      {"ordinal": 1, "atUs": 22, "isReadmission": True}]
        row = {**offer, "firstTokenUs": 20, "lastTokenUs": 25, "terminalUs": 25,
               "queue": {"enteredUs": 10, "releasedUs": 17, "reportedWaitUs": 7},
               "firstAdmittedUs": 19, "admissionCount": 2, "readmissionCount": 1, "admissions": admissions}
        artifact = {"schemaVersion": 1, "kind": "engine-replay-admission-completions", "requests": [row]}
        code, verdict = self.check("check-engine-replay", workload, artifact)
        self.assertEqual((code, verdict["reason"]), (0, "completion_queue_and_admissions_checked"))
        self.assertEqual((verdict["details"]["readmittedRequests"], verdict["details"]["readmissions"]), (1, 1))
        for invalid in ({"readmissionCount": 0}, {"admissions": list(reversed(admissions))},
                        {"firstAdmittedUs": 16, "admissions": [{**admissions[0], "atUs": 16}, admissions[1]]},
                        {"admissions": [admissions[0], {**admissions[1], "atUs": 26}]}):
            with self.subTest(invalid=invalid):
                changed = {**artifact, "requests": [{**row, **invalid}]}
                code, verdict = self.check("check-engine-replay", workload, changed)
                self.assertEqual((code, verdict["reason"], verdict["details"]["requestId"]),
                                 (1, "invalid_admission_ledger", "offer"))

    def test_handoff_checks_request_join_and_attempt_cleanup(self):
        workload = {"schemaVersion": 1, "kind": "handoff-workload",
                    "requests": [{"id": "r1", "expectedBlockKeys": ["p0", "p1"], "maxReservations": 2}]}
        events = [
            ("reserve", 0, {}), ("issue", 0, {"block": 0}), ("cancel", 0, {}),
            ("reserve", 1, {}), ("issue", 1, {"block": 0}), ("issue", 1, {"block": 1}),
            ("complete", 1, {"block": 1, "blockKey": "p1"}),
            ("complete", 0, {"block": 0, "blockKey": "p0"}), ("release", 0, {}),
            ("complete", 1, {"block": 0, "blockKey": "p0"}),
            ("launchDecode", 1, {}), ("finishDecode", 1, {}), ("retire", 1, {}), ("release", 1, {}),
        ]
        trace = [{"timeNs": index, "event": event, "attempt": attempt, **fields}
                 for index, (event, attempt, fields) in enumerate(events)]
        mixed = trace[:5] + [{**trace[6], "event": "localReady"}] + trace[7:]
        for request_id, complete, observed, expected_code, expected in (
            ("r1", True, trace, 0, "handoff_ledger_conforms"),
            ("r1", True, mixed, 0, "handoff_ledger_conforms"),
            ("other", True, trace, 1, "handoff_request_ledger_mismatch"),
            ("r1", True, trace[:-1], 1, "handoff_open_reservation"),
            ("r1", False, trace[:-1], 3, "handoff_incomplete_capture"),
            ("r1", True, trace[:9] + [{**trace[9], "blockKey": "old"}] + trace[10:], 1,
             "handoff_invalid_transition"),
            ("r1", True, trace[:2] + [{**trace[2], "timeNs": 0}] + trace[3:], 1,
             "handoff_timestamp_regressed"),
        ):
            with self.subTest(expected=expected):
                artifact = {"schemaVersion": 1, "kind": "handoff-observations",
                            "requests": [{"id": request_id, "captureComplete": complete, "events": observed}]}
                code, verdict = self.check("check-handoff", workload, artifact)
                self.assertEqual((code, verdict["reason"]), (expected_code, expected))
                if expected == "handoff_ledger_conforms":
                    self.assertEqual((verdict["details"]["attempts"], verdict["details"]["retired"]), (2, 1))
                    self.assertEqual(verdict["details"]["dmaIssues"], 2 if observed is mixed else 3)
                self.assertIsNone(verdict["reward"])

    def test_envelope_identifies_the_link_as_limiting_even_with_decode_headroom(self):
        from experiments.transfer_envelope import check_profile

        baseline = check_profile(BIN, 7, 1, 2, [0, 1, 2, 3])["checked"]
        slow_link = check_profile(BIN, 7, 2, 4, [0, 1, 2, 3])["checked"]
        self.assertTrue(baseline["boundTight"])
        self.assertEqual(baseline["completions"], 4)
        self.assertTrue(slow_link["boundTight"])
        self.assertEqual((slow_link["completions"], slow_link["limitingBounds"]), (2, ["handoff"]))

    def test_envelope_disables_a_zero_duration_handoff_resource(self):
        from experiments.transfer_envelope import check_profile

        result = check_profile(BIN, 5, 0, 2, [0, 1, 2, 3])["checked"]
        self.assertEqual((result["upperBound"], result["completions"], result["limitingBounds"]),
                         (3, 3, ["prefill"]))
        self.assertNotIn("handoff", result["bounds"])

    def test_envelope_rejects_overlapping_transfer_with_request_ids(self):
        from experiments.transfer_envelope import check_profile

        example = check_profile(BIN, 7, 2, 2, [0, 1, 2, 3])
        candidate = example["witness"]
        candidate["jobs"][1]["transfer"] = 2
        code, verdict = self.check("check-schedule", example["profile"], candidate)
        self.assertEqual((code, verdict["reason"], verdict["details"]["constraint"]),
                         (1, "schedule_infeasible", "transfer_overlap"))
        self.assertEqual(verdict["details"]["requests"], [0, 1])

    def test_schedule_rejects_unknown_and_duplicate_requests(self):
        for request in (0, 99):
            with self.subTest(request=request):
                candidate = fixture("pipeline-schedule.json")
                candidate["jobs"][1]["request"] = request
                code, verdict = self.check("check-schedule", fixture("pipeline-workload.json"), candidate)
                self.assertEqual((code, verdict["reason"], verdict["reward"]), (1, "schedule_infeasible", 0))

    def test_horizon_floor_and_late_arrivals(self):
        challenge = fixture("pipeline-workload.json")
        challenge["minCompletions"] = 0
        candidate = fixture("pipeline-schedule.json")
        candidate["jobs"] = candidate["jobs"][:1]
        challenge["horizon"] = 3
        code, verdict = self.check("check-schedule", challenge, candidate)
        self.assertEqual((code, verdict["reason"], verdict["details"]["upperBound"]), (1, "schedule_infeasible", 0))
        challenge["horizon"] = 4
        code, verdict = self.check("check-schedule", challenge, candidate)
        self.assertEqual((code, verdict["reason"], verdict["details"]["upperBound"]), (0, "schedule_qualifies", 1))
        challenge["arrivals"][0]["arrival"] = 1
        candidate["jobs"][0]["arrival"] = 1
        code, verdict = self.check("check-schedule", challenge, candidate)
        self.assertEqual((code, verdict["reason"]), (1, "schedule_infeasible"))

    def test_malformed_candidate_earns_zero_under_a_valid_challenge(self):
        for candidate in ("{", {"schemaVersion": 1, "kind": "pipeline-schedule"}):
            with self.subTest(candidate=candidate):
                code, verdict = self.check("check-schedule", fixture("pipeline-workload.json"), candidate)
                self.assertEqual((code, verdict["reason"], verdict["reward"]), (1, "invalid_candidate", 0))

    def test_impossible_trusted_target_is_a_configuration_error(self):
        challenge = fixture("pipeline-workload.json")
        challenge["minCompletions"] = 3
        code, verdict = self.check("check-schedule", challenge, fixture("pipeline-schedule.json"))
        self.assertEqual((code, verdict["status"], verdict["reward"]), (2, "invalid_input", None))
