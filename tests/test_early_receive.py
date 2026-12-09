from collections import deque
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from queue import SimpleQueue

from experiments.check_passive_handoff import compare_pairs, forward_bounds, output_bounds
from experiments.audit_decode_device_activity import audit
from experiments.gb300_engine_codesign import flush_readiness
from experiments.live_engine_codesign import EARLY_RECEIVE_ORDERS, early_receive_enabled, early_receive_factors
from experiments.vllm_early_receive import AFTER, BEFORE, ReceiveGate, observed_delta
from experiments.vllm_decode_gpu_trace import BATCH, MODEL_FORWARD, READY, decode_batches, encode_marker
from experiments.vllm_decode_graph import DECODE_KV_BLOCKS, check_arguments, check_decode_backend, decode_arguments, paired_outputs
from experiments.vllm_passive_handoff import HandoffTrace
from experiments.vllm_first_output import FirstOutput


class EarlyReceiveTests(unittest.TestCase):
    @unittest.skipUnless(Path(".lake/build/bin/dyno-lean").is_file(), "build Lean before CLI checks")
    def test_device_coverage_merges_streams_and_retains_unobserved_time(self):
        def event(name, category, start, duration, **args):
            return {"ph": "X", "name": name, "cat": category, "ts": start, "dur": duration,
                    "pid": 7, "tid": 8, "args": args}

        events = [
            event(BATCH + encode_marker([1, 1, [["attempt", "offer", 1]]]), "user_annotation", 10, 13),
            event("cudaLaunchKernel", "cuda_runtime", 11, 1, correlation=1),
            event("first", "kernel", 12, 4, correlation=1, device=0, stream=7),
            event("cudaLaunchKernel", "cuda_runtime", 15, 1, correlation=2),
            event("second", "kernel", 18, 4, correlation=2, device=0, stream=7),
            event("copy", "gpu_memcpy", 15, 2, device=0, stream=8),
            event("other device copy", "gpu_memcpy", 17, 1, device=1, stream=7),
            event("tail copy", "gpu_memcpy", 21, 5, device=0, stream=8),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text(json.dumps({"traceEvents": events}))
            result = audit(path, Path(".lake/build/bin/dyno-lean").resolve())
        self.assertEqual(result["leanVerdict"]["status"], "accepted")
        details = result["leanVerdict"]["details"]
        self.assertEqual(details["correlatedKernel"]["p50Ns"], 8000)
        self.assertEqual(details["otherObservedActivity"]["p50Ns"], 1000)
        self.assertEqual(details["noObservedActivity"]["p50Ns"], 1000)
        self.assertEqual(details["submissionGaps"]["totalBeforeApiEntryNs"], 0)
        self.assertEqual(details["submissionGaps"]["totalAfterApiExitNs"], 1000)

    @unittest.skipUnless(Path(".lake/build/bin/dyno-lean").is_file(), "build Lean before CLI checks")
    def test_gap_is_split_at_the_next_correlated_cuda_api(self):
        def event(name, category, start, duration, **args):
            return {"ph": "X", "name": name, "cat": category, "ts": start, "dur": duration,
                    "pid": 7, "tid": 8, "args": args}

        events = [
            event(BATCH + encode_marker([1, 1, [["attempt", "offer", 1]]]), "user_annotation", 10, 26),
            event("cudaLaunchKernel", "cuda_runtime", 11, 1, correlation=1),
            event("first", "kernel", 12, 2, correlation=1, device=0),
            event("cuLaunchKernelEx", "cuda_driver", 20, 3, correlation=2),
            event("second", "kernel", 24, 2, correlation=2, device=0),
            event("cudaLaunchKernel", "cuda_runtime", 30, 1, correlation=3),
            event("third", "kernel", 30, 4, correlation=3, device=0),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            checker = Path(".lake/build/bin/dyno-lean").resolve()
            path.write_text(json.dumps({"traceEvents": events}))
            verdict = audit(path, checker)["leanVerdict"]
            self.assertEqual(verdict["status"], "accepted")
            gaps = verdict["details"]["submissionGaps"]
            self.assertEqual(gaps["matchedGapNs"], 14000)
            self.assertEqual(gaps["totalBeforeApiEntryNs"], 10000)
            self.assertEqual(gaps["totalDuringApiNs"], 3000)
            self.assertEqual(gaps["totalAfterApiExitNs"], 1000)

            events.append(event("cuLaunchKernel", "cuda_driver", 21, 1, correlation=2))
            path.write_text(json.dumps({"traceEvents": events}))
            gaps = audit(path, checker)["leanVerdict"]["details"]["submissionGaps"]
            self.assertEqual(gaps["checkedGaps"], 1)
            self.assertEqual(gaps["matchedGapNs"], 4000)

    def test_decode_graph_arms_differ_only_in_graph_mode(self):
        worker = ["python", "--model", "example", "--enforce-eager"]
        control = decode_arguments(worker, False)
        candidate = decode_arguments(worker, True)
        self.assertEqual([value.replace("FULL_DECODE_ONLY", "NONE") for value in candidate], control)
        workers = {"prefill": worker, "decode": candidate}
        check_arguments(workers, True, [DECODE_KV_BLOCKS] * 2)
        with self.assertRaisesRegex(ValueError, "sealed decode graph"):
            check_arguments(workers, False, [DECODE_KV_BLOCKS] * 2)
        with self.assertRaisesRegex(ValueError, "sealed decode graph"):
            check_arguments(workers, True, [DECODE_KV_BLOCKS, DECODE_KV_BLOCKS - 1])

    def test_native_flashinfer_requires_both_the_flag_and_the_observed_backend(self):
        prefill = ["python", "--enforce-eager"]
        decode = decode_arguments(prefill, True, native_attention=True)
        check_arguments({"prefill": prefill, "decode": decode}, True, [DECODE_KV_BLOCKS] * 2, native_attention=True)
        with self.assertRaisesRegex(ValueError, "sealed decode graph"):
            check_arguments({"prefill": prefill, "decode": decode_arguments(prefill, True)}, True,
                            [DECODE_KV_BLOCKS] * 2, native_attention=True)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "decode.log"
            path.write_text("FlashInfer resolved query dtypes: prefill=bf16, decode=bf16, decode_backend=flashinfer-native, arch=sm103\n")
            self.assertEqual(check_decode_backend(path, "flashinfer-native"), "flashinfer-native")
            with path.open("a") as stream:
                stream.write("FlashInfer resolved query dtypes: prefill=bf16, decode=bf16, decode_backend=trtllm-gen, arch=sm103\n")
            with self.assertRaisesRegex(ValueError, "expected flashinfer-native FlashInfer"):
                check_decode_backend(path, "flashinfer-native")

    def test_decode_graph_context_is_changed_only_in_the_decode_process(self):
        worker = ["python", "--enforce-eager", "--max-model-len", "4096"]
        decode = decode_arguments(worker, True, context_cap=272)
        self.assertEqual(worker[-1], "4096")
        check_arguments({"prefill": worker, "decode": decode}, True, [DECODE_KV_BLOCKS] * 2, context_cap=272)
        with TemporaryDirectory() as folder:
            log = Path(folder) / "decode.log"
            log.write_text("Initializing a V1 LLM engine with config: max_seq_len=272, device=cuda\n"
                           "FlashInfer resolved query dtypes: prefill=bf16, decode=bf16, decode_backend=trtllm-gen, arch=sm103\n")
            self.assertEqual(check_decode_backend(log, "trtllm-gen", 272), "trtllm-gen")
            with self.assertRaisesRegex(ValueError, "expected decode context limit"):
                check_decode_backend(log, "trtllm-gen", 4096)

    def test_isolated_graph_holdout_disables_early_receive_in_both_orders(self):
        options = {"graph_trial": True, "graph_without_early_receive": True}
        for order in EARLY_RECEIVE_ORDERS.values():
            for arm in order:
                self.assertTrue(early_receive_enabled(arm, graph_trial=True))
                self.assertFalse(early_receive_enabled(arm, **options))
                _, engine = early_receive_factors(arm, **options, graph_context_cap=272)
                mode = "full-decode-only" if arm in {"engineOnly", "joint"} else "none"
                self.assertTrue(engine.endswith(f"/early-receive:off/decode-cudagraph:{mode}/decode-context:272"))

    def test_graph_quality_comparison_joins_the_same_offer_and_excludes_missing_results(self):
        old = [{"id": "first", "status": "completed", "tokenIds": [9, 7]},
               {"id": "second", "status": "completed", "tokenIds": [9, 8]}]
        new = [{"id": "second", "status": "timeout"},
               {"id": "first", "status": "completed", "tokenIds": [9, 8]}]
        self.assertEqual(paired_outputs(old, new), {"comparedOffers": 1, "changedOffers": 1})

    def test_first_token_priority_only_inspects_cpu_samples_after_the_copy_is_ready(self):
        class Output(SimpleNamespace):
            pass

        class Future(SimpleNamespace):
            pass

        gate = object.__new__(ReceiveGate)
        gate.enabled, gate.first_output_mode = True, "1"
        gate.future_type, gate.output_type, gate.running = Future, Output, "running"
        ready = Mock(return_value=False)
        samples = Mock()
        samples.__getitem__ = Mock(side_effect=[1, 0])
        output = Output(copy_event=SimpleNamespace(query=ready), pending_aux_output=None, _has_fault=None,
                        get_kv_connector_output=lambda: None, num_sampled_tokens_np=samples,
                        model_runner_output=SimpleNamespace(req_ids=("retired", "retry", "started", "masked", "stale")))
        live = SimpleNamespace(status="running", num_output_tokens=0, num_stale_output_tokens=0)
        core = SimpleNamespace(batch_queue=deque([(Future(async_output=output),)]), check_for_draft_tokens=False,
                               aborts_queue=SimpleQueue(), scheduler=SimpleNamespace(requests={"retry": live, "masked": live,
                               "stale": SimpleNamespace(status="running", num_output_tokens=0, num_stale_output_tokens=1),
                               "started": SimpleNamespace(status="running", num_output_tokens=1, num_stale_output_tokens=0)}))
        self.assertEqual(gate.ready_first_tokens(core), frozenset())
        samples.__getitem__.assert_not_called()
        ready.return_value = True
        self.assertEqual(gate.ready_first_tokens(core), frozenset({"retry"}))
        self.assertEqual([call.args for call in samples.__getitem__.call_args_list], [(1,), (3,)])
        core.aborts_queue.put("retry")
        self.assertEqual(gate.ready_first_tokens(core), frozenset())
        self.assertEqual(ready.call_count, 2)
        gate.first_output = (0, 0, 0)
        out = SimpleNamespace(outputs=[SimpleNamespace(request_id="retry", new_token_ids=[7]),
                                       SimpleNamespace(request_id="retired", new_token_ids=[5])])
        gate.record_first_output({"retry", "masked"}, {0: out})
        self.assertEqual(gate.first_output, (1, 2, 1))

    def test_output_copy_tracks_the_live_native_attempt_and_its_producer_pass(self):
        gpu = SimpleNamespace(clock_start=1, closed=False, stream=SimpleNamespace(device=0))
        output = FirstOutput(gpu)
        output.pending.update({"retry", "other"})
        copy_stream = SimpleNamespace(device=0)
        result = SimpleNamespace(req_ids=["cancelled", "retry", "other"], sampled_token_ids=[[5], [7], []])
        first = SimpleNamespace(request_id="retry", new_token_ids=[7])
        stale = SimpleNamespace(request_id="cancelled", new_token_ids=[5])
        outputs = SimpleNamespace(outputs=[stale, first])
        copy = object()
        with patch("experiments.vllm_first_output.monotonic_ns", side_effect=(11, 17, 18, 19, 20)):
            marker = output.begin(result.req_ids, 4, copy_stream)
            output.finish(marker, result, copy, 15, 16)
            output.scheduler(result, {0: outputs}, 5)
            output.boundary(outputs, "queuedNs")
            output.boundary(outputs, "socketNs")
        receipt = output.snapshot(lambda event: 10 if event is copy else None)
        self.assertEqual(set(receipt["rows"]), {"retry"})
        self.assertEqual(output.pending, {"other"})
        row = {"forwardEnd": (9, 11)}
        output_bounds(row, receipt["rows"]["retry"], lambda _: (12, 14), 7, 22)
        self.assertEqual(row["copyReady"], (12, 14))
        self.assertEqual(row["outputTiming"]["producerPass"], 4)
        self.assertEqual(row["outputTiming"]["resultPass"], 5)
        with self.assertRaisesRegex(ValueError, "first observed token"):
            output_bounds(row, receipt["rows"]["retry"], lambda _: (12, 14), 5, 22)

    def test_forward_clock_mapping_and_integer_interval_contrasts(self):
        batch = {"pass": 8, "mode": "FULL", "batchSize": 2, "attemptIds": ["retry"],
                 "startOffsetNs": 10_000_000, "endOffsetNs": 11_000_000}
        trace = {"invalid": False, "clockStartNs": [1_000_000, 1_002_000],
                 "clockEndNs": [101_000_000, 101_002_000], "deviceElapsedNs": 100_000_000, "batches": [batch]}
        pass_id, bounds = forward_bounds(trace)["retry"]
        self.assertEqual(pass_id, 8)
        self.assertEqual(bounds, {"forwardStart": (10_990_000, 11_012_000),
                                  "forwardEnd": (11_990_000, 12_012_000)})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            forward_bounds({**trace, "batches": [batch, {**batch, "pass": 9,
                "startOffsetNs": 12_000_000, "endOffsetNs": 13_000_000}]})
        with self.assertRaisesRegex(ValueError, "clock anchors"):
            forward_bounds({**trace, "clockEndNs": [110_000_000, 110_001_000]})
        baseline = {"arrivalNs": 0, "publishedNs": 1, "consumedNs": 2, "submittedNs": 3,
                    "firstTokenNs": 15_000_000, "submittedPass": 8, "publishedPass": 7,
                    "submitted": (3, 3), "firstToken": (15_000_000, 15_000_000), **bounds}
        candidate = {**baseline, "forwardStart": (8_990_000, 9_012_000), "forwardEnd": (9_990_000, 10_012_000)}
        arms = {"baseline": {"offer": baseline}, "engineOnly": {"offer": candidate}}
        result, = compare_pairs(arms, (("baseline", "engineOnly"),), 1, forward_events=True)
        self.assertEqual(result["forwardEvents"], {"commonOffers": 1, "coverageClear": True, "meanPairedBoundsMs": {
            "submitToForwardStartMs": [-2.022, -1.978], "gpuForwardMs": [-0.044, 0.044],
            "forwardEndToFirstTokenMs": [1.978, 2.022],
        }})

    def test_passive_trace_pairs_the_live_retry_and_never_replaces_its_first_submission(self):
        trace = HandoffTrace(Path("/unused"))
        trace.register("cancelled", "offer")
        trace.register("retry", "offer")
        trace.register("peer", "other")
        state = SimpleNamespace(status=SimpleNamespace(name="WAITING_FOR_REMOTE_KVS"))
        output = SimpleNamespace(kv_connector_output=SimpleNamespace(
            finished_recving={"cancelled", "retry", "peer"}, failed_recving={"peer"}))
        with patch("experiments.vllm_passive_handoff.monotonic_ns", side_effect=(10, 12, 14, 16, 18)):
            trace.pass_id = 2
            trace.publish(output.kv_connector_output.finished_recving, {"peer"})
            trace.consume(output, {"retry": state, "peer": state})
            trace.submit({"cancelled": 1, "peer": 1})
            trace.pass_id = 3
            trace.submit({"retry": 1, "peer": 1})
            trace.submit({"retry": 1})
        self.assertNotIn("submittedNs", trace.rows["cancelled"])
        self.assertNotIn("peer", trace.rows)
        self.assertEqual(trace.rows["retry"], {"dynamoId": "offer", "publishedNs": 10, "publishedPass": 2,
                         "consumedNs": 12, "consumedPass": 2, "submittedNs": 16, "submittedPass": 3})

    def test_device_trace_needs_the_same_launching_thread_and_cuda_correlation(self):
        def event(name, category, start, duration, *, pid=7, tid=8, **args):
            return {"ph":"X", "name":name, "cat":category, "ts":start, "dur":duration,
                    "pid":pid, "tid":tid, "args":args}

        events = [
            event(READY + encode_marker(["retry"]), "user_annotation", 10, 1),
            event(BATCH + encode_marker([3, 1, [["retry", "dynamo-id", 1]]]), "user_annotation", 20, 3),
            event(BATCH + encode_marker([4, 1, [["other", "other-id", 1]]]), "user_annotation", 30, 3),
            event("cudaGraphLaunch", "cuda_runtime", 21, 1, correlation=15),
            event("cudaLaunchKernel", "cuda_runtime", 31, 1, tid=9, correlation=16),
            event("actual_graph_kernel", "kernel", 25, 4, pid=0, correlation=15),
            event("other_worker_kernel", "kernel", 32, 5, pid=0, correlation=16),
        ]
        batches, ready = decode_batches(events)
        self.assertEqual(ready, {"retry": 10})
        self.assertEqual((batches[0]["batch"], batches[0]["deviceStartUs"], batches[0]["deviceEndUs"]), (3, 25, 29))
        self.assertEqual(batches[0]["launchMode"], "graph")
        self.assertNotIn("deviceStartUs", batches[1])

    def test_model_marker_excludes_preparation_and_keeps_all_replayed_kernels(self):
        def event(name, category, start, duration, **args):
            return {"ph": "X", "name": name, "cat": category, "ts": start, "dur": duration,
                    "pid": 7, "tid": 8, "args": args}

        parent = event(BATCH + encode_marker([1, 1, [["attempt", "offer", 1]]]), "user_annotation", 100, 45)
        prep = [event("cudaLaunchKernel", "cuda_runtime", 105, 1, correlation=3),
                event("workspace preparation", "kernel", 109, 1, correlation=3)]
        for kind, api in (("graph", "cudaGraphLaunch"), ("kernel", "cudaLaunchKernel")):
            marker = event(MODEL_FORWARD + kind, "user_annotation", 118, 10)
            model = [event(api, "cuda_runtime", 120, 1, correlation=4),
                     event("first model kernel", "kernel", 123, 4, correlation=4),
                     event("second model kernel", "kernel", 132, 8, correlation=4)]
            for preparations in ([], prep):
                with self.subTest(kind=kind, prep=bool(preparations)):
                    events = [parent, marker, *preparations, *model]
                    batches, _ = decode_batches(events, require_model_marker=True)
                    self.assertEqual((batches[0]["launchMode"], batches[0]["launchUs"], batches[0]["deviceStartUs"],
                                      batches[0]["deviceEndUs"]), (kind, 120, 123, 140))
                    self.assertEqual((batches[0]["firstModelLaunchUs"], batches[0]["firstModelLaunchReturnUs"],
                                      batches[0]["modelForwardEndHostUs"]), (120, 121, 128))
                    self.assertEqual(decode_batches(events, require_model_marker=True)[0], batches)
        repeated_launch = event("cudaLaunchKernel", "cuda_runtime", 125, 1, correlation=4)
        with self.assertRaisesRegex(ValueError, "ambiguous CUDA launch correlation"):
            decode_batches([parent, marker, *model, repeated_launch], require_model_marker=True)
        earlier_launch = event("cudaLaunchKernel", "cuda_runtime", 119, 0.5, correlation=5)
        later_kernel = event("earlier submission, later kernel", "kernel", 138, 4, correlation=5)
        batches, _ = decode_batches([parent, marker, *model, earlier_launch, later_kernel], require_model_marker=True)
        self.assertEqual((batches[0]["launchUs"], batches[0]["firstModelLaunchUs"]), (120, 119))
        batches, _ = decode_batches([parent, *model], require_model_marker=True)
        self.assertNotIn("deviceStartUs", batches[0])

    def test_inspects_copy_readiness_only_for_current_successful_receives(self):
        gate = object.__new__(ReceiveGate)
        gate.enabled, gate.copy_pending, gate.waiting = True, 0, "waiting"
        gate.output_type, gate.future_type = SimpleNamespace, SimpleNamespace
        kv = SimpleNamespace(finished_recving={"retry"}, finished_sending=None,
                             failed_recving=set(), invalid_block_ids=set())
        event = Mock()
        event.query.return_value = False
        result = SimpleNamespace(pending_aux_output=None, _has_fault=None, copy_event=event,
                                 get_kv_connector_output=lambda: kv)
        future = SimpleNamespace(async_output=result, result=Mock(side_effect=AssertionError("would wait")))
        requests = {"retry": SimpleNamespace(status="waiting"), "retired": SimpleNamespace(status="cancelled")}
        core = SimpleNamespace(check_for_draft_tokens=False, batch_queue=deque([(future, None, None)]),
                               scheduler=SimpleNamespace(requests=requests))
        self.assertIsNone(gate.ready_requests(core))
        self.assertEqual(gate.copy_pending, 1)
        event.query.return_value = True
        self.assertEqual(gate.ready_requests(core), frozenset({"retry"}))
        kv.finished_recving = {"retired"}
        self.assertIsNone(gate.ready_requests(core))
        kv.finished_recving = kv.failed_recving = {"retry"}
        self.assertIsNone(gate.ready_requests(core))
        self.assertEqual(event.query.call_count, 2)
        future.result.assert_not_called()

    def test_before_and_after_snapshots_exclude_warmup(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            gate = object.__new__(ReceiveGate)
            gate.fifo, gate.output = path / "scores.fifo", path
            gate.enabled, gate.copy_pending, gate.early = True, 1, (1, 2, 1)
            gate.first_output_mode = None
            gate.scheduler_capacity = (32, 24)
            os.mkfifo(gate.fifo, 0o600)
            thread = Thread(target=gate.snapshot, daemon=True)
            thread.start()
            with gate.fifo.open("wb", buffering=0):
                pass
            thread.join(timeout=0.1)
            self.assertTrue(thread.is_alive())
            flush_readiness(gate.fifo, path / BEFORE, (), receipt=path / BEFORE)
            gate.record_drained(3)
            gate.record_dispatch(2)
            gate.copy_pending += 1
            flush_readiness(gate.fifo, path / AFTER, (), receipt=path / AFTER)
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(observed_delta(path, True, capacity=(32, 24)), {"receiveBatches": 2, "copyPending": 1,
                "earlyBatches": 1, "earlyRequests": 3, "earlyDispatchedRequests": 2})
            with self.assertRaisesRegex(ValueError, "counter snapshot"):
                observed_delta(path, True, capacity=(32, 16))
