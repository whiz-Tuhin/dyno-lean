import json
from contextlib import nullcontext
from pathlib import Path
from sys import modules
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import call, patch

from experiments import capture_ranked_first_decode as capture
from experiments import check_ranked_first_decode as check
from experiments import vllm_ranked_first_decode as trace
from experiments.vllm_decode_gpu_trace import encode_marker
from experiments.audit_decode_device_activity import activity_windows


CHECKER = Path(".lake/build/bin/dyno-lean").resolve()


class FakeCudaStream:
    def __init__(self):
        self.tick = 0
        self.synchronizations = 0

    def synchronize(self):
        self.synchronizations += 1


class FakeCudaEvent:
    def __init__(self, *, enable_timing):
        assert enable_timing

    def record(self, stream):
        self.tick = stream.tick
        stream.tick += 1

    def elapsed_time(self, other):
        return other.tick - self.tick


def native_profile_receipt(directory, scope, rank):
    stream = FakeCudaStream()
    cuda = SimpleNamespace(Event=FakeCudaEvent, current_stream=lambda _: stream,
                           device=lambda _: nullcontext())
    worker = SimpleNamespace(device=0, model_runner=SimpleNamespace(dp_rank=3), rank=rank,
                             profiler_config=SimpleNamespace(profiler=None))
    sent = {
        "decodeScope": scope, "schedulerClock": trace.clock_domain(),
        "epoch": f"{scope}-epoch", "batch": 11, "preparedNs": 1200,
        "members": [["frontend-17", "engine-17", 1000, 2, 6]],
    }
    with (patch.dict(modules, {"torch": SimpleNamespace(cuda=cuda)}),
          patch.object(trace, "NATIVE_EVENTS_DIR", str(directory)),
          patch.object(trace, "ENABLED", True), patch.object(trace, "DECODE_SCOPE", scope),
          patch.object(trace, "native_capture", None)):
        trace.native_profile_control(worker, True, "probe", 2, None)
        capture = trace.native_capture[0]
        capture.clock = iter((1300, 1400, 1600, 1700)).__next__
        for dispatch in (sent, None, None):
            output = SimpleNamespace(dyno_lean_first_decode=dispatch)
            with trace.forward_marker(output, SimpleNamespace(req_ids=["engine-17"]), worker, "full"):
                stream.tick += 2
        assert stream.synchronizations == 1
        trace.native_profile_control(worker, False, None, None, None)
        assert stream.synchronizations == 2
    return directory / f"probe-{scope}-dp3-rank{rank}.json"


def worker_profile(row, rank, same_clock):
    pid = 20 + rank
    worker_clock = row["schedulerClock"] if same_clock else "other-boot"
    forward = row["preparedNs"] + 400 if same_clock else 12
    payload = {**row, "dpRank": 3, "workerRank": rank, "pid": pid, "workerClock": worker_clock,
               "forwardNs": forward, "mode": "full" if same_clock else "piecewise"}

    def event(name, category, start, duration, **args):
        return {"name": name, "cat": category, "ph": "X", "ts": start, "dur": duration,
                "pid": pid, "tid": 90, "args": args}

    return [event(trace.MARKER + encode_marker(payload), "user_annotation", 100, 10),
            event("cudaLaunchKernel", "cuda_runtime", 101, 1, correlation=7),
            event("cudaGraphLaunch", "cuda_runtime", 102, 1, correlation=8),
            event("setup", "kernel", 103, 1, correlation=7, device=0),
            event("model", "kernel", 105, 4, correlation=8, device=0)]


def receive_events(attempt, rank, notifications, ready):
    return [
        {"name": trace.RECEIVE_MARKER + encode_marker({
            "boundary": boundary, "attempts": [attempt], "observedNs": time,
        }), "cat": "user_annotation", "ph": "X", "pid": 20 + rank}
        for boundary, time in (("push-notifications", notifications), ("connector-ready", ready))
    ]


class RankedFirstDecodeTest(TestCase):
    @skipUnless(CHECKER.is_file(), "build the Lean checker first")
    def test_bounded_native_events_join_each_rank_without_waiting_in_forward(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scope = "decode-a"
            left = native_profile_receipt(root, scope, 0)
            right = native_profile_receipt(root, scope, 1)
            workload = root / "offers.json"
            workload.write_text(json.dumps({"schemaVersion": 1, "kind": "ranked-first-decode-workload",
                                            "offers": [{"offerId": "offer-17", "frontendId": "frontend-17",
                                                        "ranks": [{"dpRank": 3, "workerRank": rank, "decodeScope": scope}
                                                                  for rank in (0, 1)]}]}))
            receipt = check.check_native_events(workload, [left, right], CHECKER)
            self.assertTrue(all(source["clipped"] for source in receipt["sources"]))
            self.assertEqual(receipt["leanVerdict"]["status"], "accepted")
            stats = receipt["leanVerdict"]["details"]
            self.assertEqual((stats["checkedOfferRanks"], stats["forwardWindows"]), (2, 4))
            self.assertEqual(stats["hostForwardCall"]["p50Ns"], 100)
            self.assertEqual(stats["deviceForwardSpan"]["p50Ns"], 3_000_000)
            self.assertEqual(stats["betweenDeviceForwards"]["p50Ns"], 1_000_000)
            self.assertEqual(check.check_native_events(workload, [left], CHECKER)["leanVerdict"]["status"], "rejected")

            observed = json.loads(right.read_text())
            observed["batches"][0]["dispatch"]["members"][0][1] = "other-attempt"
            right.write_text(json.dumps(observed))
            self.assertEqual(check.check_native_events(workload, [left, right], CHECKER)["leanVerdict"]["status"], "rejected")

    def test_device_activity_uses_the_ranked_model_scope(self):
        row = {"epoch": "fixture", "batch": 11, "schedulerClock": "same-boot", "preparedNs": 1200,
               "members": [["frontend-17", "engine-17", 1000, 2, 6]]}
        scope, count, windows = activity_windows(worker_profile(row, 0, True))
        self.assertEqual((scope, count), ("ranked-model-forward", 1))
        self.assertEqual(windows[0]["correlatedKernels"], [{"startNs": 0, "endNs": 4000}])

    def test_failed_repeated_or_preempted_receiver_does_not_claim_readiness(self):
        def produce(failed=(), repeats=False, preemptions=0):
            request = SimpleNamespace(request_id="engine-17", num_preemptions=preemptions)
            trace.remember_request(request, SimpleNamespace(external_req_id="frontend-17", resumable=False))
            connector = SimpleNamespace(expected_finished_count=2, failed_recving=failed, invalid_block_ids=set())
            trace.reported_ready(request, connector)
            if repeats:
                trace.reported_ready(request, connector)
            entry = SimpleNamespace(req_id=request.request_id)
            output = SimpleNamespace(scheduled_new_reqs=[entry], num_scheduled_tokens={entry.req_id: 6})
            trace.attach_batch(SimpleNamespace(requests={entry.req_id: request}), output)
            return getattr(output, "dyno_lean_first_decode", None)

        self.assertEqual(produce()["members"][0][:2], ["frontend-17", "engine-17"])
        self.assertIsNone(produce(failed={"engine-17"}))
        self.assertIsNone(produce(repeats=True))
        self.assertIsNone(produce(preemptions=1))

    @skipUnless(CHECKER.is_file(), "build the Lean checker first")
    def test_rank_reduction_checks_all_expected_ranks_without_subtracting_other_clocks(self):
        plan = {"schemaVersion": 1, "kind": "ranked-first-decode-workload", "offers": [
            {"offerId": "offer", "frontendId": "frontend-17",
             "ranks": [{"dpRank": 3, "workerRank": rank} for rank in range(2)]}]}
        row = {"epoch": "scheduler-a", "batch": 11, "schedulerClock": "same-boot", "preparedNs": 1200,
               "members": [["frontend-17", "engine-17", 1000, 2, 6]]}
        with TemporaryDirectory() as path:
            root = Path(path)
            workload = root / "workload.json"
            workload.write_text(json.dumps(plan))
            traces = [root / f"rank-{rank}.json" for rank in range(2)]
            for rank, path in enumerate(traces):
                path.write_text(json.dumps({"traceEvents": worker_profile(row, rank, same_clock=(rank == 0))}))

            receipt = check.check(workload, traces, CHECKER)
            self.assertEqual(receipt["leanVerdict"]["status"], "accepted")
            details = receipt["leanVerdict"]["details"]
            self.assertEqual(details["rankObservations"], 2)
            self.assertEqual(details["sameHostClockObservations"], 1)
            self.assertEqual(details["schedulerPreparedToWorkerForward"]["p90Ns"], 400)
            self.assertEqual(details["workerForwardToLaunch"]["p90Ns"], 2000)
            self.assertEqual(check.check(workload, traces[:1], CHECKER)["leanVerdict"]["status"], "rejected")

            traces[1].write_text(json.dumps({"traceEvents": worker_profile({**row, "epoch": "other"}, 1, False)}))
            self.assertEqual(check.check(workload, traces, CHECKER)["leanVerdict"]["status"], "rejected")

    def test_later_attempt_cannot_replace_a_marker_with_no_device_evidence(self):
        row = {"epoch": "scheduler-a", "batch": 11, "schedulerClock": "same-boot", "preparedNs": 1200,
               "members": [["frontend-17", "engine-17", 1000, 2, 6]]}
        lost, *_ = worker_profile(row, 0, True)
        lost["ts"] = 50
        later = worker_profile({**row, "batch": 12}, 0, True)
        with self.assertRaisesRegex(ValueError, "more than one marked attempt"):
            check.rank_samples([lost, *later])

    @skipUnless(CHECKER.is_file(), "build the Lean checker first")
    def test_nixl_push_times_use_the_latest_rank_and_require_exact_attempts(self):
        plan = {"schemaVersion": 1, "kind": "ranked-first-decode-workload", "offers": [
            {"offerId": "offer", "frontendId": "frontend-17",
             "ranks": [{"dpRank": 3, "workerRank": rank} for rank in range(2)]}]}
        row = {"epoch": "scheduler-a", "batch": 11, "schedulerClock": "same-boot", "preparedNs": 1200,
               "members": [["frontend-17", "engine-17", 1000, 2, 6]]}
        with TemporaryDirectory() as path:
            root = Path(path)
            workload = root / "workload.json"
            workload.write_text(json.dumps(plan))
            traces = [root / f"rank-{rank}.json" for rank in range(2)]

            def write_trace(rank, markers, same_clock=True):
                events = worker_profile(row, rank, same_clock) + markers
                traces[rank].write_text(json.dumps({"traceEvents": events}))

            write_trace(0, receive_events("engine-17", 0, 600, 700))
            write_trace(1, receive_events("engine-17", 1, 700, 900))
            verdict = check.check(workload, traces, CHECKER, require_push_receive=True)["leanVerdict"]
            self.assertEqual(verdict["status"], "accepted")
            self.assertEqual(verdict["details"]["pushReceiveRankObservations"], 2)
            self.assertEqual(verdict["details"]["nixlNotificationsToConnectorReady"]["p90Ns"], 200)
            self.assertEqual(verdict["details"]["lastRankReadyToSchedulerReport"]["p90Ns"], 100)

            write_trace(1, receive_events("engine-17", 1, 5, 10), same_clock=False)
            verdict = check.check(workload, traces, CHECKER, require_push_receive=True)["leanVerdict"]
            self.assertEqual(verdict["status"], "accepted")
            self.assertEqual(verdict["details"]["lastRankReadyToReportComparableOffers"], 0)
            self.assertIsNone(verdict["details"]["lastRankReadyToSchedulerReport"]["p90Ns"])

            write_trace(1, receive_events("different-attempt", 1, 700, 900))
            verdict = check.check(workload, traces, CHECKER, require_push_receive=True)["leanVerdict"]
            self.assertEqual(verdict["reason"], "missing_ranked_nixl_push_receive")

            write_trace(1, receive_events("engine-17", 1, 900, 1100))
            verdict = check.check(workload, traces, CHECKER, require_push_receive=True)["leanVerdict"]
            self.assertEqual(verdict["status"], "rejected")

            write_trace(1, receive_events("engine-17", 1, 900, 800))
            verdict = check.check(workload, traces, CHECKER, require_push_receive=True)["leanVerdict"]
            self.assertEqual(verdict["status"], "rejected")

            repeated = receive_events("engine-17", 1, 700, 900)
            write_trace(1, repeated + repeated[:1])
            with self.assertRaisesRegex(ValueError, "ambiguous NIXL push receive"):
                check.check(workload, traces, CHECKER, require_push_receive=True)

    def test_partial_start_resets_attempted_profilers_before_any_offers(self):
        with (patch.object(capture, "profile_control", side_effect=[None, TimeoutError("start"), None, None]) as profile,
              patch.object(capture.subprocess, "run") as client):
            with self.assertRaisesRegex(TimeoutError, "start"):
                capture.capture([("server-a", 9000), ("server-b", 9000)], ["client"], "run-1", 10)
        client.assert_not_called()
        self.assertEqual(profile.call_args_list, [
            call(9000, start=True, host="server-a", prefix="run-1"),
            call(9000, start=True, host="server-b", prefix="run-1"),
            call(9000, start=False, host="server-b"),
            call(9000, start=False, host="server-a"),
        ])

    @skipUnless(CHECKER.is_file(), "build the Lean checker first")
    def test_same_local_rank_in_two_dynamo_workers_has_distinct_scope(self):
        offers, paths = [], []
        with TemporaryDirectory() as path:
            root = Path(path)
            for scope in ("worker-a", "worker-b"):
                frontend = f"frontend-{scope}"
                rank = {"decodeScope": scope, "dpRank": 3, "workerRank": 0}
                offers.append({"offerId": scope, "frontendId": frontend, "ranks": [rank]})
                row = {"epoch": scope, "batch": 11, "decodeScope": scope, "schedulerClock": "same-boot",
                       "preparedNs": 1200, "members": [[frontend, "engine-17", 1000, 2, 6]]}
                profile = root / f"{scope}.json"
                profile.write_text(json.dumps({"traceEvents": worker_profile(row, 0, True)}))
                paths.append(profile)

            workload = root / "workload.json"
            plan = {"schemaVersion": 1, "kind": "ranked-first-decode-workload", "offers": offers}
            workload.write_text(json.dumps(plan))
            result = check.check(workload, paths, CHECKER)
            self.assertEqual(result["leanVerdict"]["status"], "accepted")
            self.assertEqual(result["leanVerdict"]["details"]["checkedOffers"], 2)
            offers[0]["ranks"][0]["decodeScope"] = "worker-b"
            workload.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "unexpected decode rank"):
                check.check(workload, paths, CHECKER)
