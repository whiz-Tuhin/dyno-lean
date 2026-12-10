from copy import deepcopy
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.audit_glm_c640 import check
from experiments.check_glm_c640_prefill_attribution import (
    IMPORT_MARKER, MODULES, RANK_MODULES, RPC_MODULES, attach_device_issues, checked_events, link_ranks,
    prefill_capture_sessions,
)
from experiments.check_glm_pair_witness import LEAN
from experiments.check_glm_prefill_trace import MARKER, join, verify
from experiments.glm_c640_profile_window import NS, check_profile_window
from experiments.glm_c640_tail_coverage import crossing_window, maximum_intersections
from experiments.glm_graph_launch_marker import (
    GRAPH_STREAM_PREFIX, ORDERING_WAIT_PREFIX, TORCH_CANARY_VERSION, mark_graph_replays,
)
from experiments.glm_nsys_prefill import PREFIX, Timeline, collect_by_marker, ranges
from experiments.glm_phase_profile_control import checked_window, seconds_ns
from experiments.qualify_glm_kv_reader import MARKER as GRAPH_FIXTURE_MARKER, SYMBOL as GRAPH_FIXTURE_SYMBOL
from experiments.qualify_glm_kv_reader import qualify as qualify_kv_reader, write_reader_fixture
from experiments.qualify_glm_c640_transfer_replay import clock_controls, simulated_ranks
from experiments.qualify_glm_nsys_prefill import write_fixture
from experiments.stage_glm_prefill_trace import MOVER


HOST = "node1"
TRACE = "e" * 32


def sample_events(trace_id, span_id="f" * 16):
    common = {"schemaVersion": 1, "scope": f"glm-c640/501/{HOST}", "hostname": HOST, "processEpoch": 3}
    yield {**common, "pid": 50, "sequence": 1, "event": "rpc", "requestId": "dynamo-a", "clientId": 91,
           "traceparent": f"00-{trace_id}-{span_id}-01"}
    for rank in range(4):
        process = {**common, "pid": rank + 70, "rank": rank}
        request = {"nativeId": 33, "clientId": 91}
        yield {**process, "sequence": 1, "event": "poolLoad", "nativeId": 33, "failed": False, "bytes": 8,
               "prefillMonotonicClock": f"{HOST}/fixture-boot/time:[42]",
               "queuedNs": 5, "dequeuedNs": 7, "slotReadyNs": 12, "readFinishedNs": 32, "timestampNs": 33,
               "localPeer": 0, "peerGroups": [{"peer": 1, "tier": "gpu", "bytes": 4, "startNs": 12, "endNs": 20},
                                             {"peer": 2, "tier": "gpu", "bytes": 4, "startNs": 20, "endNs": 32}]}
        yield {**process, "sequence": 2, "event": "poolPolled", "nativeId": 33, "failed": False, "timestampNs": 35}
        yield {**process, "sequence": 3, "event": "scheduled", "requests": [request], "iteration": 4, "timestampNs": 37}
        yield {**process, "sequence": 4, "event": "forward", "requests": [request], "iteration": 4, "timestampNs": 42}


class GlmPrefillAttributionTest(unittest.TestCase):
    def setUp(self):
        self.outcomes = {"offer-a": {"clientTtftNs": 100, "stages": {"serverTtftNs": 100, "prefillGenerateNs": 60,
                                                                   "decodeGenerateNs": 12, "decodeAdmissionNs": 2}},
                         "offer-cold": {"clientTtftNs": 90, "stages": None}}
        self.attempts = {(TRACE, "dynamo-a"): {"externalId": "offer-a", "host": HOST, "prefillSpanId": "f" * 16}}

    def test_profile_delay_must_cover_measurement_for_each_worker_launch(self):
        plan = {"kind": "glm-c640-profile-window", "archivedJobId": "48819", "concurrency": 640,
                "slurmStartUnixNs": 10 * NS, "measuredStartUnixNs": 80 * NS, "measuredEndUnixNs": 140 * NS,
                "firstEngineInitUnixNs": {str(worker): (20 + worker) * NS for worker in range(4)},
                "delaySecs": 75, "durationSecs": 15}
        self.assertEqual(check_profile_window(plan, 75, 15)["3"], [5 * NS, 33 * NS])
        for delay in (60, 104):
            with self.subTest(delay=delay), self.assertRaisesRegex(ValueError, "does not fit entirely"):
                check_profile_window({**plan, "delaySecs": delay}, delay, 15)

    def test_profile_coverage_counts_intersection_at_window_edges(self):
        spans = [(10, 20), (22, 30), (25, 27), (32, 40)]
        self.assertEqual(maximum_intersections(spans, 2), 2)
        self.assertEqual(maximum_intersections(spans, 5), 3)
        self.assertEqual(maximum_intersections([], 15), 0)

    def test_candidate_window_requires_enough_available_prefill_time(self):
        targets = [(10, 20, 12), (22, 36, 4), (25, 32, 3), (31, 34, 1)]
        measured = (0, 40)
        self.assertEqual(crossing_window(targets, 7, measured), {"offers": 3, "startRelativeToMeasuredNs": 25})
        self.assertEqual(crossing_window(targets, 7, measured, contain=True),
                         {"offers": 1, "startRelativeToMeasuredNs": 25})
        self.assertEqual(crossing_window(targets, 3, (0, 24)), {"offers": 0, "startRelativeToMeasuredNs": None})

    def test_direct_advance_screen_keeps_uncovered_offers_and_clamps_credit(self):
        rows = [{"clientTtftNs": 90, "joinedCohortBudgetNs": 0, "captureWindowBudgetNs": 0} for _ in range(8)]
        rows.extend([{"clientTtftNs": 120, "joinedCohortBudgetNs": 20, "captureWindowBudgetNs": 10},
                     {"clientTtftNs": 150, "joinedCohortBudgetNs": 50, "captureWindowBudgetNs": 50}])
        payload = {"schemaVersion": 1, "kind": "serving-advance-screen", "targetNs": 100,
                   "capsNs": [20, 50], "offers": rows}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "screen.json"

            def verdict():
                path.write_text(json.dumps(payload))
                run = subprocess.run([LEAN, "check-serving-advance-screen", path], capture_output=True, text=True, timeout=10)
                return json.loads(run.stdout)

            screen = verdict()["details"]["screen"]
            self.assertEqual((screen["offers"], screen["additionalCrossingsRequired"]), (10, 1))
            self.assertEqual(screen["joinedLongCacheRichCohort"]["minimumCapForTargetNs"], 20)
            window = screen["selectedCommonCaptureWindow"]
            self.assertEqual(window["minimumCapForTargetNs"], 50)
            self.assertEqual([(row["additionalCrossings"], row["optimisticP90Ns"]) for row in window["caps"]], [(0, 110), (1, 100)])
            rows[-1]["captureWindowBudgetNs"] += 1
            self.assertEqual(verdict()["reason"], "invalid_serving_advance_screen")

    def test_phase_relative_capture_does_not_credit_startup_or_unacknowledged_time(self):
        record = {"schemaVersion": 1, "kind": "glm-phase-profile-window", "jobId": "123", "participants": 4,
                  "acknowledgedSessions": [f"srtctl-test-{i}" for i in range(4)],
                  "phaseOriginUnixNs": 100 * NS, "startRequestedUnixNs": 400 * NS,
                  "startAcknowledgedUnixNs": 401 * NS, "stopRequestedUnixNs": 581 * NS,
                  "stopAcknowledgedUnixNs": 582 * NS, "commonMonotonicCaptureNs": 180 * NS}
        self.assertEqual(checked_window(record, "123", 300 * NS, 180 * NS, measured=(101 * NS, 700 * NS)), record)
        offset = seconds_ns("300.615316540")
        self.assertEqual(offset, 300_615_316_540)
        with self.assertRaisesRegex(ValueError, "acknowledged capture"):
            checked_window(record, "123", offset, 180 * NS)
        start = record["phaseOriginUnixNs"] + offset
        exact = {**record, "startRequestedUnixNs": start}
        self.assertEqual(checked_window(exact, "123", offset, 180 * NS), exact)
        with self.assertRaisesRegex(ValueError, "whole nanoseconds"):
            seconds_ns("300.6153165401")
        for key, value in (("jobId", "122"), ("stopRequestedUnixNs", 580 * NS),
                           ("startAcknowledgedUnixNs", 406 * NS), ("commonMonotonicCaptureNs", 181 * NS)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                checked_window({**record, key: value}, "123", 300 * NS, 180 * NS)
        with self.assertRaisesRegex(ValueError, "outside measured"):
            checked_window(record, "123", 300 * NS, 180 * NS, measured=(101 * NS, 580 * NS))

    def test_prefill_trace_requires_the_cuda_wrapper_on_each_host(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            hosts = {f"prefillWorker{i}": f"host{i}" for i in range(4)}
            workers = {worker: root / f"{host}.out" for worker, host in hosts.items()}
            for worker, host in hosts.items():
                workers[worker].write_text(f"DYNO_LEAN_GLM_CUDA_PROFILE 123 {host} --session-new=srtctl-{host}-0\n")
            self.assertEqual(prefill_capture_sessions(workers, hosts, "123"), {f"srtctl-host{i}-0" for i in range(4)})
            workers["prefillWorker2"].write_text("DYNO_LEAN_GLM_CUDA_PROFILE 123 host1 --session-new=srtctl-host1-0\n")
            with self.assertRaisesRegex(ValueError, "another worker"):
                prefill_capture_sessions(workers, hosts, "123")

    def test_marker_selection_preserves_external_predecessors_and_launch_aliases(self):
        first, second = PREFIX + "first", PREFIX + "second"
        markers = {first: (HOST, 71, 13), second: (HOST, 71, 13)}
        with TemporaryDirectory() as directory:
            export = Path(directory) / "capture.sqlite"
            write_fixture(export, markers, graph_first=False)
            with closing(sqlite3.connect(export)) as db, db:
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (900,980,71<<24,9,0,1,7)")
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1805,1820,71<<24|14,2,11,0)")
            found, reasons = collect_by_marker([(HOST, export)], markers)
            self.assertEqual(found[first]["sameStreamPredecessor"], {"startNs": 900, "endNs": 980})
            self.assertNotIn(second, found)
            self.assertEqual(reasons["ambiguous_launch_correlation"], 1)
            with closing(sqlite3.connect(export)) as db, db:
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (3900,3990,71<<24,10,0,1,7)")
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (3980,3995,71<<24,11,0,1,7)")
            found, _ = collect_by_marker([(HOST, export)], markers)
            self.assertNotIn("sameStreamPredecessor", found[first])

    def test_ambiguous_or_unrelated_attempt_cannot_contribute_a_rank_wait(self):
        for trace_id, span_id, host in (("c" * 32, "f" * 16, HOST), (TRACE, "c" * 16, HOST),
                                        (TRACE, "f" * 16, "wrong-node")):
            self.attempts[(TRACE, "dynamo-a")]["host"] = host
            linked = []
            _, coverage = join(sample_events(trace_id, span_id), attempts=self.attempts, linked_rows=linked)
            self.assertEqual(linked, [])
            self.assertEqual(coverage["rankLoadCoverage"]["independentAttemptUnavailable"], 4)

    def test_only_unique_four_rank_coverage_counts(self):
        linked = []
        join(sample_events(TRACE), attempts=self.attempts, linked_rows=linked)
        for failed_link in (linked[:-1], [*linked, linked[0]]):
            self.assertEqual(link_ranks(self.outcomes, failed_link)["missingOrRepeatedRank"], 1)
            self.assertNotIn("prefillNative", self.outcomes["offer-a"])

    def test_native_events_require_the_sealed_rank_and_rpc_imports(self):
        events = list(sample_events(TRACE))
        overlay = {path: f"digest:{path}" for path in MODULES}
        digests = {module: overlay[path] for path, module in MODULES.items()}
        imports = [{"module": module, "sha256": digests[module], "scope": event["scope"], "pid": event["pid"]}
                   for event in events if event["sequence"] == 1
                   for module in sorted(RPC_MODULES if event["event"] == "rpc" else RANK_MODULES)]
        with TemporaryDirectory() as directory:
            log = Path(directory) / "prefill.out"
            event_lines = [MARKER + json.dumps(row) for row in events]
            log.write_text("\n".join([*(IMPORT_MARKER + json.dumps(row) for row in imports), *event_lines]))
            self.assertEqual(list(checked_events(log, HOST, "501", overlay)), events)
            imports.pop(0)
            log.write_text("\n".join([*(IMPORT_MARKER + json.dumps(row) for row in imports), *event_lines]))
            with self.assertRaisesRegex(ValueError, "lacks a verified worker import"):
                list(checked_events(log, HOST, "501", overlay))

    def test_stock_transfer_capture_requires_mover_identity_and_remote_windows(self):
        event = next(row for row in sample_events(TRACE) if row["event"] == "poolLoad")
        overlay = {path: f"digest:{path}" for path in (*MODULES, MOVER)}
        imports = [{"module": module, "sha256": overlay[path], "scope": event["scope"], "pid": event["pid"]}
                   for path, module in MODULES.items() if module in RANK_MODULES]
        mover = {"module": "kv_pool.mover.nixl", "sha256": overlay[MOVER],
                 "scope": event["scope"], "pid": event["pid"]}
        with TemporaryDirectory() as directory:
            log = Path(directory) / "prefill.out"

            def write(rows):
                log.write_text("\n".join([*(IMPORT_MARKER + json.dumps(row) for row in rows),
                                           MARKER + json.dumps(event)]))

            write([*imports, mover])
            with self.assertRaisesRegex(ValueError, "missing its native transfer windows"):
                list(checked_events(log, HOST, "501", overlay))
            for group in event["peerGroups"]:
                group["observedTransfers"] = [{"bytes": group["bytes"], "submitBeforeNs": group["startNs"],
                                               "submitAfterNs": group["startNs"] + 1,
                                               "terminalObservedNs": group["endNs"]}]
            write([*imports, {**mover, "pid": event["pid"] + 1}])
            with self.assertRaisesRegex(ValueError, "lacks a verified worker import"):
                list(checked_events(log, HOST, "501", overlay))
            write([*imports, mover])
            self.assertEqual(list(checked_events(log, HOST, "501", overlay)), [event])

    @unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
    def test_checked_replay_retains_uncovered_offers_and_rejects_invalid_rank_budget(self):
        linked = []
        join(sample_events(TRACE), attempts=self.attempts, linked_rows=linked)
        self.assertEqual(link_ranks(self.outcomes, linked)["offersWithAllFourRanks"], 1)
        payload = {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": list(self.outcomes.values())}
        result = check(LEAN, payload, "accepted")["details"]
        self.assertEqual(result["clientP90Ns"], 100)
        native = result["nativePrefill"]
        self.assertEqual(native["offersWithoutAllFourRanks"], 1)
        self.assertEqual(native["p90ApplyingIdealPeerOverlapToLatestPollNs"], 92)
        self.assertEqual(native["p90RemovingObservedHostReadyToForwardNs"], 93)

        modified = deepcopy(payload)
        modified["rows"][0]["prefillNative"][0]["forwardNs"] = 70
        check(LEAN, modified, "rejected")
        modified = deepcopy(payload)
        modified["rows"][0]["prefillNative"][1]["rank"] = 0
        check(LEAN, modified, "rejected")

        last = payload["rows"][0]["prefillNative"][3]
        last["polledNs"] = 40
        last["peerReads"]["groups"][1].update(peer=1, tier="host")
        blocked = check(LEAN, payload, "accepted")["details"]["nativePrefill"]
        self.assertEqual(blocked["maxRankIdealPeerOverlapNs"]["p90Ns"], 8)
        self.assertEqual(blocked["latestPollAdvanceWithIdealPeerOverlapNs"]["p90Ns"], 0)
        self.assertEqual(blocked["p90ApplyingIdealPeerOverlapToLatestPollNs"], 100)

    @unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
    def test_native_transfer_replay_bounds_fixed_schedule_and_stream_dependencies(self):
        linked = []
        join(sample_events(TRACE), attempts=self.attempts, linked_rows=linked)
        for _, _, timing in linked:
            first, second = timing["peerReads"]["groups"]
            first["observedTransfers"] = [
                {"bytes": 2, "submitBeforeNs": 12, "submitAfterNs": 13, "terminalObservedNs": 19},
                {"bytes": 2, "submitBeforeNs": 14, "submitAfterNs": 15, "terminalObservedNs": 20},
            ]
            second["observedTransfers"] = [
                {"bytes": 4, "submitBeforeNs": 22, "submitAfterNs": 23, "terminalObservedNs": 30},
            ]
            timing["gpuIssue"] = {"markerPushedNs": 44, "profiler": {
                "markerStartNs": 1000, "markerEndNs": 1010, "apiStartNs": 1001, "apiEndNs": 1004,
                "kernelStartNs": 1005, "kernelEndNs": 1012, "graphLaunch": False,
                "sameStreamPredecessor": {"startNs": 900, "endNs": 978}}}
        link_ranks(self.outcomes, linked)
        payload = {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": list(self.outcomes.values())}
        ranks = payload["rows"][0]["prefillNative"]

        def native():
            return check(LEAN, payload, "accepted")["details"]["nativePrefill"]

        for scheduled, prior_end, expected in ((20, 978, (8, 8)), (38, 978, (0, 0)), (20, 991, (0, 2))):
            with self.subTest(scheduled=scheduled, prior_end=prior_end):
                for rank in ranks:
                    rank["scheduledNs"] = scheduled
                    rank["gpuIssue"]["profiler"]["sameStreamPredecessor"]["endNs"] = prior_end
                replay = native()["nativeTransferDependencyReplay"]
                self.assertEqual(replay["offersWithCompleteFourRankTransferCoverage"], 1)
                self.assertEqual(replay["tailOffersWithAllFourStreamPredecessors"], 1)
                self.assertEqual(replay["p90IfScheduleMovesWithReadinessNs"], 92)
                low, high = expected
                self.assertEqual(replay["advanceLowerWithFixedScheduleAndStreamNs"]["p90Ns"], low)
                self.assertEqual(replay["advanceUpperWithFixedScheduleAndStreamNs"]["p90Ns"], high)
                self.assertEqual(replay["p90LowerWithFixedScheduleAndStreamNs"], 100 - high)
                self.assertEqual(replay["p90UpperWithFixedScheduleAndStreamNs"], 100 - low)

        for rank in ranks:
            rank["scheduledNs"] = 20
            profiler = rank["gpuIssue"]["profiler"]
            profiler.pop("sameStreamPredecessor")
            profiler.update({"graphLaunch": True, "kernelStartNs": 1010, "kernelEndNs": 1012,
                             "kvReader": {"symbol": "attested_reader", "graphId": 1, "graphNodeId": 2,
                                          "externalEvent": {"enqueueEndNs": 1000, "readyNs": 1007,
                                                            "launchStream": 2, "sourceStream": 1,
                                                            "eventId": 73, "eventSyncId": 43}}})
        replay = native()["nativeTransferDependencyReplay"]
        self.assertEqual(replay["offersWithAllFourObservedReaderDependencies"], 1)
        self.assertEqual(replay["advanceOfLatestPollNs"]["p90Ns"], 8)
        self.assertEqual(replay["advanceUpperWithFixedReaderDependenciesNs"]["p90Ns"], 0)
        self.assertEqual(replay["p90LowerWithFixedReaderDependenciesNs"], 100)
        del ranks[-1]["gpuIssue"]["profiler"]["kvReader"]["externalEvent"]
        unproven = native()["nativeTransferDependencyReplay"]
        self.assertEqual(unproven["offersWithAllFourAttestedKvReaders"], 1)
        self.assertEqual(unproven["offersWithAllFourObservedReaderDependencies"], 0)
        self.assertNotIn("p90LowerWithFixedReaderDependenciesNs", unproven)

        last = ranks[-1]
        last["peerReads"]["groups"][1].update(peer=1, tier="host")
        replay = native()["nativeTransferDependencyReplay"]
        self.assertEqual(replay["p90IfScheduleMovesWithReadinessNs"], 100)
        replay = native()["nativeTransferDependencyReplay"]
        self.assertEqual(replay["offersWithAllFourStreamPredecessors"], 0)
        self.assertNotIn("p90LowerWithFixedScheduleAndStreamNs", replay)
        del last["peerReads"]["groups"][1]["observedTransfers"]
        self.assertNotIn("nativeTransferDependencyReplay", native())

    @unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
    def test_graph_reader_does_not_inherit_the_setup_kernels_advance(self):
        result = qualify_kv_reader(LEAN)
        self.assertEqual(result["earliestGraphChildAdvanceNs"], 15)
        self.assertEqual(result["attestedKvReaderAdvanceNs"], 0)

    def test_only_an_explicit_graph_launch_stream_can_link_a_wait_without_graph_activity(self):
        with TemporaryDirectory() as directory:
            profile = Path(directory) / "graph.sqlite"
            write_reader_fixture(profile)
            with closing(sqlite3.connect(profile)) as db, db:
                db.execute("DROP TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
                db.execute("UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET start=1001 WHERE correlationId=91")
                db.execute("""INSERT INTO NVTX_EVENTS VALUES
                            (?, NULL, 1004, 1024, (71<<24)|13, (71<<24)|13, 59)""",
                           (GRAPH_STREAM_PREFIX + "1/7",))
                marker, = ranges(db, GRAPH_FIXTURE_MARKER)

                def read(enabled=True):
                    timeline = Timeline(db, consumer_symbols={GRAPH_FIXTURE_SYMBOL}, markers=[marker],
                                        graph_launch_stream_markers=enabled)
                    row, reason = timeline.first_kernel(marker, consumer=True)
                    self.assertEqual(reason, "joined")
                    return row["kvReader"]

                baseline = read(False)
                self.assertNotIn("launchStreamMarker", baseline)
                self.assertIsNone(baseline["externalEvent"])
                checked = read()
                self.assertEqual(checked["launchStreamMarker"]["streamId"], 7)
                self.assertEqual(checked["externalEvent"]["eventSyncId"], 43)
                self.assertEqual(checked["externalEvent"]["enqueueStartNs"], 1001)

                db.execute("UPDATE NVTX_EVENTS SET text=? WHERE start=1004", (GRAPH_STREAM_PREFIX + "1/8",))
                self.assertIsNone(read()["externalEvent"])
                db.execute("UPDATE NVTX_EVENTS SET text=? WHERE start=1004", (GRAPH_STREAM_PREFIX + "9/7",))
                self.assertNotIn("launchStreamMarker", read())
                db.execute("UPDATE NVTX_EVENTS SET text=? WHERE start=1004", (GRAPH_STREAM_PREFIX + "1/7",))
                db.execute("UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET start=999 WHERE correlationId=91")
                self.assertIsNone(read()["externalEvent"])
                db.execute("INSERT INTO NVTX_EVENTS SELECT * FROM NVTX_EVENTS WHERE start=1004")
                self.assertNotIn("launchStreamMarker", read())

    @unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
    def test_only_the_wait_marked_for_this_forward_can_precede_the_forward_range(self):
        with TemporaryDirectory() as directory:
            profile = Path(directory) / "ordering-wait.sqlite"
            write_reader_fixture(profile)
            with closing(sqlite3.connect(profile)) as db, db:
                db.executescript("""
                    UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET end=998 WHERE correlationId=91;
                    INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (989,990,(71<<24)|13,92,22,0);
                    INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (71<<24,92,0,1,7,44,74);
                    INSERT INTO CUPTI_ACTIVITY_KIND_CUDA_EVENT VALUES (71<<24,0,1,3,44,74,1029);
                """)
                db.executemany("INSERT INTO NVTX_EVENTS VALUES (?,NULL,?,?,(71<<24)|13,(71<<24)|13,59)", [
                    (GRAPH_STREAM_PREFIX + "1/7", 1004, 1024),
                    (ORDERING_WAIT_PREFIX + GRAPH_FIXTURE_MARKER, 995, 999),
                    (ORDERING_WAIT_PREFIX + GRAPH_FIXTURE_MARKER + "/prior", 988, 991),
                ])
                marker, = ranges(db, GRAPH_FIXTURE_MARKER)

                def read():
                    timeline = Timeline(db, consumer_symbols={GRAPH_FIXTURE_SYMBOL}, markers=[marker],
                                        graph_launch_stream_markers=True)
                    row, reason = timeline.first_kernel(marker, consumer=True)
                    self.assertEqual(reason, "joined")
                    return row

                row = read()
                event = row["kvReader"]["externalEvent"]
                self.assertEqual(event["eventSyncId"], 43)
                self.assertEqual(event["orderingWaitMarker"], {"startNs": 995, "endNs": 999,
                                 "threadId": marker.thread, "forwardMarkerId": marker.text})
                verify(LEAN, [row], kind="prefill-gpu-timing")
                row["forwardMarkerId"] += "/wrong-forward"
                verify(LEAN, [row], "rejected", kind="prefill-gpu-timing")
                row["forwardMarkerId"] = marker.text
                del event["orderingWaitMarker"]
                verify(LEAN, [row], "rejected", kind="prefill-gpu-timing")

                db.execute("UPDATE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION SET streamId=6 WHERE correlationId=91")
                self.assertIsNone(read()["kvReader"]["externalEvent"])
                db.execute("UPDATE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION SET streamId=7 WHERE correlationId=91")
                db.execute("UPDATE NVTX_EVENTS SET endGlobalTid=(71<<24)|19 WHERE start=995")
                self.assertIsNone(read()["kvReader"]["externalEvent"])
                db.execute("UPDATE NVTX_EVENTS SET endGlobalTid=(71<<24)|13 WHERE start=995")
                db.execute("INSERT INTO NVTX_EVENTS SELECT * FROM NVTX_EVENTS WHERE start=995")
                self.assertIsNone(read()["kvReader"]["externalEvent"])
                db.execute("DELETE FROM NVTX_EVENTS WHERE start=1004")
                self.assertIsNone(read()["kvReader"]["externalEvent"])

    def test_graph_replay_hooks_leave_no_range_or_registration_after_a_sampled_forward(self):
        hooks, events = {}, []

        def register(action, callback):
            hooks[action] = callback
            return SimpleNamespace(remove=lambda: hooks.pop(action))

        graphs = SimpleNamespace(register_graph_replay_start_hook=lambda fn: register("start", fn),
                                 register_graph_replay_end_hook=lambda fn: register("end", fn))
        nvtx = SimpleNamespace(range_push=events.append, range_pop=lambda: events.append("pop"))
        cuda = SimpleNamespace(graphs=graphs, nvtx=nvtx, current_stream=lambda: SimpleNamespace(cuda_stream=100))
        torch = SimpleNamespace(__version__=TORCH_CANARY_VERSION, cuda=cuda)
        with patch("experiments.glm_graph_launch_marker.bindings"), patch(
            "experiments.glm_graph_launch_marker.stream_identity", side_effect=[(1, 20), ValueError("no stream ID")],
        ):
            with mark_graph_replays(torch):
                hooks["start"](None)
                hooks["end"](None)
                # The PyTorch global hook runner catches the failed start and still calls end.
                with self.assertRaises(ValueError):
                    hooks["start"](None)
                hooks["end"](None)
        self.assertEqual(events, [GRAPH_STREAM_PREFIX + "1/20", "pop"])
        self.assertEqual(hooks, {})

    @unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
    def test_p90_target_does_not_treat_uncovered_or_unknown_offers_as_zero_opportunity(self):
        ms = 1_000_000
        stages = {"serverTtftNs": 105 * ms, "prefillGenerateNs": 60 * ms,
                  "decodeGenerateNs": 12 * ms, "decodeAdmissionNs": 2 * ms}
        known = {"clientTtftNs": 105 * ms, "stages": stages,
                 "reportedPrompt": {"tokens": 65536, "cacheReadTokens": 32768},
                 "prefillNative": simulated_ranks(20, single_descriptor=True)}
        fast = {"clientTtftNs": 80 * ms, "stages": None}
        unknown = {"clientTtftNs": 108 * ms, "stages": None}
        short = {**unknown, "reportedPrompt": {"tokens": 65535, "cacheReadTokens": 32768}}

        def decision(target, rows):
            payload = {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": rows,
                       "p90TargetNs": target * ms}
            return check(LEAN, payload, "accepted")["details"]["peerOverlapP90Decision"]

        covered = decision(100, [known, fast])
        self.assertEqual(covered["classification"], "covered_model_reaches_target")
        self.assertEqual(covered["additionalCrossingsRequired"], 1)
        self.assertEqual(covered["coveredConservativeP90Ns"], 97 * ms)

        unresolved = decision(100, [known, fast, unknown])
        self.assertEqual(unresolved["classification"], "unresolved_by_capture")
        self.assertEqual(unresolved["additionalCrossingsRequired"], 2)
        self.assertEqual(unresolved["coveredCrossingsAtConservativeEstimate"], 1)
        self.assertEqual(unresolved["additionalCrossingsAllowedForUncoveredOffers"], 1)
        self.assertEqual(unresolved["optimisticP90WithUncoveredAllowanceNs"], 97 * ms)

        infeasible = decision(100, [known, fast, short])
        self.assertEqual(infeasible["classification"], "optimistic_ceiling_misses_target")
        self.assertEqual(infeasible["optimisticP90WithUncoveredAllowanceNs"], 108 * ms)
        self.assertEqual(decision(105, [known, fast])["classification"], "baseline_meets_target")

        partial = deepcopy(known)
        del partial["prefillNative"][-1]["gpuIssue"]["profiler"]["sameStreamPredecessor"]
        no_credit = decision(100, [partial, fast])
        self.assertEqual(no_credit["coveredEligibleOffers"], 0)
        self.assertEqual(no_credit["coveredConservativeP90Ns"], 105 * ms)
        self.assertEqual(no_credit["classification"], "unresolved_by_capture")

        no_lease = deepcopy(known)
        del no_lease["prefillNative"][-1]["leaseDeadlineNs"]
        unqualified = decision(100, [no_lease, fast])
        self.assertEqual(unqualified["coveredEligibleOffers"], 1)
        self.assertEqual(unqualified["coveredOffersWithLeaseAndEligibility"], 0)
        self.assertEqual(unqualified["coveredConservativeP90Ns"], 105 * ms)
        self.assertEqual(unqualified["coveredOptimisticP90Ns"], 97 * ms)
        self.assertEqual(unqualified["classification"], "unresolved_by_capture")

    @unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
    def test_host_ceiling_distinguishes_an_observed_zero_from_missing_rank_evidence(self):
        ms = 1_000_000
        offer = {"clientTtftNs": 105 * ms,
                 "stages": {"serverTtftNs": 105 * ms, "prefillGenerateNs": 60 * ms,
                            "decodeGenerateNs": 12 * ms, "decodeAdmissionNs": 2 * ms},
                 "reportedPrompt": {"tokens": 65536, "cacheReadTokens": 32768},
                 "prefillNative": simulated_ranks(38)}
        for rank in offer["prefillNative"]:
            del rank["gpuIssue"]
        fast = {"clientTtftNs": 80 * ms}

        def ceiling():
            payload = {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": [offer, fast],
                       "hostPeerOverlapTargetNs": 100 * ms}
            return check(LEAN, payload, "accepted")["details"]["hostPeerOverlapCeiling"]

        split = ceiling()
        self.assertEqual(split["classification"], "host_pair_ceiling_misses_target")
        self.assertEqual(split["optimisticP90Ns"], 105 * ms)
        self.assertEqual(split["offersWithCompleteHostPairEvidence"], 1)

        # One pairable rank suffices for the optimistic bound. Scheduling is allowed to advance.
        offer["prefillNative"][0] = simulated_ranks(38, single_descriptor=True)[0]
        del offer["prefillNative"][0]["gpuIssue"]
        pair = ceiling()
        self.assertEqual(pair["classification"], "target_remains_possible_under_host_ceiling")
        self.assertEqual(pair["optimisticP90Ns"], 97 * ms)

        del offer["prefillNative"][-1]["peerReads"]["groups"][-1]["observedTransfers"]
        partial = ceiling()
        self.assertEqual(partial["additionalCrossingsPossible"], 1)
        self.assertEqual(partial["offersWithCompleteHostPairEvidence"], 0)
        self.assertEqual(partial["offersWithUnobservedHostAllowance"], 2)

    @unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
    def test_joint_host_ceiling_binds_both_advances_to_one_offer(self):
        ms = 1_000_000
        timing = {"clientTtftNs": 111 * ms,
                  "stages": {"serverTtftNs": 110 * ms, "prefillGenerateNs": 60 * ms,
                             "decodeGenerateNs": 12 * ms, "decodeAdmissionNs": 2 * ms},
                  "reportedPrompt": {"tokens": 65536, "cacheReadTokens": 32768},
                  "prefillNative": simulated_ranks(38, single_descriptor=True)}
        for rank in timing["prefillNative"]:
            del rank["gpuIssue"]
        chain = {"offerId": "slow", "traceId": "trace", "internalRequestId": "native", "prefillSpanId": "a",
                 "decodeSpanId": "b", "contextId": "context", "tokenIds": [8] * 7,
                 "prefillClock": "prefill", "decodeClock": "decode", "prefillResultNs": 100, "prefillHandoffNs": 200,
                 "decodeReceiveNs": 100 * ms, "decodeImportNs": 101 * ms,
                 "engineResultNs": 103 * ms, "rpcYieldNs": 105 * ms,
                 "formatter": {"inputNs": 103 * ms, "doneNs": 104 * ms, "laterEngineUpdates": 0}}
        slow = {"offerId": "slow", "timing": timing, "firstToken": chain}
        fast = {"offerId": "fast", "timing": {"clientTtftNs": 80 * ms}}

        def screen(offers, expected="accepted"):
            payload = {"schemaVersion": 1, "kind": "serving-joint-host-ceiling", "targetNs": 100 * ms,
                       "offers": offers}
            return check(LEAN, payload, expected, command="check-serving-joint-host-ceiling")

        result = screen([slow, fast])["details"]
        self.assertEqual(result["offersWithBothObservedPaths"], 1)
        self.assertEqual(result["observedPrefillOnly"]["additionalCrossings"], 0)
        self.assertEqual(result["observedDecodeOnly"]["additionalCrossings"], 0)
        self.assertEqual(result["jointWithObservedPaths"], {"additionalCrossings": 1, "optimisticP90Ns": 99 * ms})
        self.assertEqual(result["jointPrefillAndPostFormatter"], {"additionalCrossings": 0, "optimisticP90Ns": 102 * ms})
        self.assertEqual(result["classification"], "target_possible_with_observed_headroom")

        missing = screen([dict(slow, firstToken=None), fast])["details"]
        self.assertEqual(missing["offers"], 2)
        self.assertEqual(missing["classification"], "unobserved_paths_can_change_target_decision")
        self.assertEqual(missing["jointWithObservedPaths"]["additionalCrossings"], 0)
        self.assertEqual(missing["jointWithUnobservedAllowance"]["additionalCrossings"], 1)
        screen([dict(slow, firstToken=dict(chain, offerId="fast")), fast], "rejected")
        wrong_order = dict(chain, formatter=dict(chain["formatter"], doneNs=106 * ms))
        screen([dict(slow, firstToken=wrong_order), fast], "rejected")
        screen([slow, slow], "rejected")

    @unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
    def test_clock_shift_cannot_be_scored_as_prefill_progress(self):
        ms = 1_000_000
        offer = {"clientTtftNs": 105 * ms,
                 "stages": {"serverTtftNs": 105 * ms, "prefillGenerateNs": 60 * ms,
                            "decodeGenerateNs": 12 * ms, "decodeAdmissionNs": 2 * ms},
                 "reportedPrompt": {"tokens": 65536, "cacheReadTokens": 32768}}
        payload = {"schemaVersion": 1, "kind": "serving-trace-tail",
                   "rows": [offer, {"clientTtftNs": 80 * ms}],
                   "p90TargetNs": 100 * ms, "hostPeerOverlapTargetNs": 100 * ms}
        cases = clock_controls(payload, offer, LEAN)["cases"]
        self.assertEqual(cases["shiftMislabeledAsSameClock"]["coveredP90Ns"], 97 * ms)
        self.assertEqual(cases["shiftWithDifferentClock"]["coveredP90Ns"], 105 * ms)

    @unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
    def test_p90_target_respects_the_staged_candidates_pairing_constraints(self):
        ms = 1_000_000
        stages = {"serverTtftNs": 105 * ms, "prefillGenerateNs": 60 * ms,
                  "decodeGenerateNs": 12 * ms, "decodeAdmissionNs": 2 * ms}

        def decision(ranks):
            rows = [{"clientTtftNs": 105 * ms, "stages": stages,
                     "reportedPrompt": {"tokens": 65536, "cacheReadTokens": 32768},
                     "prefillNative": ranks}, {"clientTtftNs": 80 * ms}]
            payload = {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": rows,
                       "p90TargetNs": 100 * ms}
            return check(LEAN, payload, "accepted")["details"]["peerOverlapP90Decision"]

        split = decision(simulated_ranks(20))
        self.assertEqual(split["classification"], "optimistic_ceiling_misses_target")
        self.assertEqual(split["coveredOptimisticP90Ns"], 105 * ms)

        local_barrier = simulated_ranks(20, single_descriptor=True)
        for row in local_barrier:
            reads = row["peerReads"]
            reads["localPeer"] = 2
            reads["bytes"] += 1024
            reads["groups"][0]["nextPairEligible"] = False
            reads["groups"][1]["peer"] = 3
            reads["groups"][1]["startNs"] = 22 * ms
            reads["groups"].insert(1, {"peer": 2, "tier": "gpu", "bytes": 1024,
                                        "startNs": 20 * ms, "endNs": 22 * ms})
        self.assertEqual(decision(local_barrier)["coveredOptimisticP90Ns"], 105 * ms)

        rivals = simulated_ranks(20, single_descriptor=True)
        for row in rivals:
            groups = []
            start = 12 * ms
            for peer, duration in enumerate((1, 5, 5, 1), 1):
                end = start + duration * ms
                groups.append({"peer": peer, "tier": "gpu", "bytes": 1024, "startNs": start, "endNs": end,
                               "observedTransfers": [{"bytes": 1024, "submitBeforeNs": start,
                                                      "submitAfterNs": start, "terminalObservedNs": end}]})
                start = end
            row["peerReads"] = {"localPeer": 0, "bytes": 4096, "groups": groups}
        best_pair = decision(rivals)
        self.assertEqual(best_pair["classification"], "unresolved_by_capture")
        self.assertEqual(best_pair["coveredOptimisticP90Ns"], 100 * ms)
        self.assertEqual(best_pair["coveredConservativeP90Ns"], 105 * ms)

        for row in rivals:
            groups = row["peerReads"]["groups"]
            for group in groups:
                group["nextPairEligible"] = group is not groups[-1]
        greedy = decision(rivals)
        self.assertEqual(greedy["coveredOffersWithLeaseAndEligibility"], 1)
        self.assertEqual(greedy["coveredConservativeP90Ns"], 103 * ms)
        self.assertEqual(greedy["coveredOptimisticP90Ns"], 100 * ms)

    @unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
    def test_only_correlated_nsys_forward_markers_contribute_device_issue_bounds(self):
        linked, anchors = self.device_anchors()
        with TemporaryDirectory() as directory:
            profiler = Path(directory) / "nsys.sqlite"
            write_fixture(profiler, {marker: identity[:3] for marker, identity in list(anchors.items())[:-1]})
            coverage = attach_device_issues([(HOST, profiler)], anchors, linked)
        self.assertEqual(coverage, {"joined": 3, "missing_nvtx_marker": 1})
        link_ranks(self.outcomes, linked)
        payload = {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": list(self.outcomes.values())}
        native = check(LEAN, payload, "accepted")["details"]["nativePrefill"]
        self.assertEqual(native["offersWithAllFourDeviceIssues"], 0)
        self.assertEqual(native["rankLoadsWithDeviceIssue"], 3)
        self.assertEqual(native["pollToFirstKernelLowerNs"]["p90Ns"], 67)
        self.assertEqual(native["pollToFirstKernelUpperNs"]["p90Ns"], 69)
        self.assertEqual(native["markerHostBracketWidthNs"]["p90Ns"], 2)

        payload["rows"][0]["prefillNative"][0]["gpuIssue"]["markerPushedNs"] = 41
        check(LEAN, payload, "rejected")

    def device_anchors(self):
        events = list(sample_events(TRACE))
        for row in events:
            if row["event"] == "forward":
                row.update(marker=f"dyno_lean.glm_prefill/{row['scope']}/{row['pid']}/4",
                           markerPushedNs=44, threadId=row["pid"] + 100)
        linked, anchors = [], {}
        join(events, attempts=self.attempts, linked_rows=linked, device_anchors=anchors)
        return linked, anchors

    @unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
    def test_only_an_observed_predecessor_on_the_same_stream_can_hide_the_modeled_gain(self):
        for stream, expected_gain in ((7, 0), (8, 8)):
            with self.subTest(stream=stream), TemporaryDirectory() as directory:
                linked, anchors = self.device_anchors()
                profiler = Path(directory) / "nsys.sqlite"
                write_fixture(profiler, {marker: timing[:3] for marker, timing in anchors.items()}, graph_first=False)
                first_pid = next(iter(anchors.values()))[1]
                with closing(sqlite3.connect(profiler)) as db:
                    # One early predecessor on stream 7. A later one moves between streams 7 and 8.
                    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, 0, 1, ?)", [
                        (970, 978, first_pid << 24, 40, 7), (990, 1010, first_pid << 24, 41, stream),
                    ])
                    db.commit()
                self.assertEqual(attach_device_issues([(HOST, profiler)], anchors, linked)["joined"], 4)
                outcomes = deepcopy(self.outcomes)
                link_ranks(outcomes, linked)
                payload = {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": list(outcomes.values())}
                native = check(LEAN, payload, "accepted")["details"]["nativePrefill"]
                self.assertEqual(native["tailOffersWithObservedSameStreamWork"], 1)
                self.assertEqual(native["advanceAfterObservedSameStreamWorkNs"]["p90Ns"], expected_gain)
                self.assertEqual(native["p90ApplyingIdealOverlapAfterSameStreamWorkNs"], 100 - expected_gain)

                lower_rank = payload["rows"][0]["prefillNative"][0]
                lower_rank["gpuIssue"]["profiler"]["sameStreamPredecessor"]["endNs"] = 1061
                check(LEAN, payload, "rejected")
