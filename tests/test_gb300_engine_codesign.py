import errno
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from dynosim.capture import json_bytes, sha256
from experiments.gb300_engine_codesign import (
    free_system_port, preemption_counters, preemption_delta, read_runtime, sglang_scheduler_settings,
)
from experiments.gb300_handoff_metrics import counter_delta
from experiments.live_engine_codesign import ARMS, gb300_receipt


class GB300CodesignTests(unittest.TestCase):
    def test_handoff_counters_join_the_worker_and_deduplicate_identical_samples(self):
        with TemporaryDirectory() as tmp:
            before = Path(tmp) / "before.prom"
            after = Path(tmp) / "after.prom"
            counter = 'vllm:nixl_xfer_time_seconds_count{worker_id="42",engine="0"}'
            other_worker = counter.replace('"42"', '"43"')
            before.write_text(f"{counter} 1\n")
            after.write_text(f"{counter} 3\n{counter} 3\n{other_worker} 100\n")
            self.assertEqual(counter_delta(before, after, 0x42), {"transfers": 2})
            after.write_text(f"{counter} 3\n{counter} 4\n")
            with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
                counter_delta(before, after, 0x42)
            after.write_text(f"{counter} 0\n")
            with self.assertRaisesRegex(ValueError, "reset during workload"):
                counter_delta(before, after, 0x42)

    def test_metrics_port_skips_reserved_and_busy_addresses_in_i16_range(self):
        with patch("experiments.gb300_engine_codesign.socket.socket") as socket:
            bind = socket.return_value.__enter__.return_value.bind
            bind.side_effect = [OSError(errno.EADDRINUSE, "already bound"), None]
            selected = free_system_port({19000})
        self.assertLessEqual(selected, 32767)
        self.assertEqual(selected, 19002)
        self.assertEqual(bind.call_args_list, [call(("127.0.0.1", 19001)), call(("127.0.0.1", 19002))])

    def test_reads_loaded_queue_and_worker_budget(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump = root / "frontend.json"
            dump.write_bytes(json_bytes({"config": {"router_queue_threshold": 0.35}}))
            discovery = root / "discovery"
            cards = discovery / "v1" / "mdc"
            cards.mkdir(parents=True)
            record = {"type": "Model", "card_json": {"display_name": "test",
                      "runtime_config": {"max_num_batched_tokens": 128, "data_parallel_size": 2}}}
            (cards / "card").write_bytes(json_bytes(record))
            (cards / ".tmp_01").write_text("ignored temporary file")
            plan = {"model": "test", "gpuCount": 2}
            runtime = read_runtime(dump, discovery, plan, 0.35, 128)
            self.assertEqual(runtime["busyAboveTokens"], 44.8)
            self.assertEqual(runtime["engine"], "vllm-token-budget:128")
            with self.assertRaisesRegex(RuntimeError, "readback differed"):
                read_runtime(dump, discovery, plan, 0.35, 512)
            dump.write_bytes(json_bytes({"config": {"router_queue_threshold": 6.0}}))
            normalized = read_runtime(dump, discovery, plan, 6.0, 128, 768)
            self.assertEqual(normalized["router"], "prefill-queue-tokens:768")
            self.assertEqual(normalized["busyAboveTokens"], 768)
            with self.assertRaisesRegex(RuntimeError, "does not realize"):
                read_runtime(dump, discovery, plan, 6.0, 128, 767)

    def test_hardware_receipt_links_the_same_captures_and_runtime_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            order = list(reversed(ARMS))
            allocation = json_bytes({"planSha256": "plan", "slurmJobId": "123", "order": order})
            (root / "allocation.json").write_bytes(allocation)
            receipt = root / "launch-receipt.json"
            digests = {}
            arms = {}
            for arm in ARMS:
                directory = root / arm
                directory.mkdir()
                capture_raw = json_bytes({"arm": arm})
                digests[arm] = sha256(capture_raw)
                (directory / "capture.json").write_bytes(capture_raw)
                runtime = json_bytes({"arm": arm})
                queue = json_bytes([{"pending": 3}])
                (directory / "runtime.json").write_bytes(runtime)
                (directory / "queue-samples.json").write_bytes(queue)
                arms[arm] = {"files": {"capture.json": digests[arm], "runtime.json": sha256(runtime),
                                      "queue-samples.json": sha256(queue)},
                             "advertisedBatchTokens": 128, "busyAboveTokens": 44.8, "peakSampledPending": 3,
                             "queueSamples": 1, "queueSamplesMissing": 0}
            telemetry = root / "joint" / "engine-telemetry.json"
            telemetry.write_bytes(json_bytes([{"worker": 0, "preemptionDelta": 5}]))
            arms["joint"]["files"]["engine-telemetry.json"] = sha256(telemetry.read_bytes())
            arms["joint"].update(reportedKvBlocks=[128, 128], ranksPerWorker=1, preemptions=5)
            receipt.write_bytes(json_bytes({"schemaVersion": 1, "kind": "gb300-vllm-codesign-launch",
                                           "planSha256": "plan", "allocationSha256": sha256(allocation),
                                           "arms": arms}))
            result = gb300_receipt(receipt, "plan", digests, order)
            self.assertEqual(result["slurmJobId"], "123")
            self.assertEqual(result["order"], order)
            with self.assertRaisesRegex(ValueError, "launch order differs"):
                gb300_receipt(receipt, "plan", digests, list(ARMS))
            self.assertEqual(result["arms"]["joint"]["peakSampledPending"], 3)
            self.assertEqual(result["arms"]["joint"]["preemptions"], 5)
            self.assertNotIn("preemptions", result["arms"]["baseline"])
            telemetry.write_text(json.dumps([]))
            with self.assertRaisesRegex(ValueError, "joint capture or runtime telemetry changed"):
                gb300_receipt(receipt, "plan", digests)

    def test_split_budget_readback_rejects_swapped_worker_roles(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump = root / "frontend.json"
            dump.write_bytes(json_bytes({"config": {"router_queue_threshold": None}}))
            cards = root / "v1" / "mdc"
            cards.mkdir(parents=True)
            for role, budget in (("decode", 1024), ("prefill", 512)):
                (cards / role).write_bytes(json_bytes({"type": "Model", "card_json": {
                    "display_name": "test", "worker_type": role,
                    "runtime_config": {"max_num_batched_tokens": budget, "data_parallel_size": 1},
                }}))
            plan = {"model": "test", "gpuCount": 2}
            budgets = {"prefill": 512, "decode": 1024}
            runtime = read_runtime(dump, root, plan, None, 512, topology="disaggregated", role_budgets=budgets)
            self.assertEqual(runtime["router"], "vllm-prefill-token-budget:512")
            self.assertEqual(runtime["engine"], "vllm-decode-token-budget:1024")
            self.assertEqual(runtime["roleBudgets"], budgets)
            with self.assertRaisesRegex(RuntimeError, "readback differed"):
                read_runtime(dump, root, plan, None, 1024, topology="disaggregated",
                             role_budgets={"prefill": 1024, "decode": 512})

    def test_sglang_chunk_uses_a_distinct_advertised_prefill_capacity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump = root / "frontend.json"
            dump.write_bytes(json_bytes({"config": {"router_queue_threshold": 1.5}}))
            cards = root / "v1" / "mdc"
            cards.mkdir(parents=True)
            for rank in range(2):
                (cards / str(rank)).write_bytes(json_bytes({"type": "Model", "card_json": {"display_name": "test",
                    "runtime_config": {"max_num_batched_tokens": 512, "data_parallel_size": 1}}}))
            plan = {"model": "test", "gpuCount": 2}
            for chunk in (128, 512):
                observed = read_runtime(dump, root, plan, 1.5, chunk, 768, sglang_prefill_tokens=512)
                self.assertEqual(observed["engine"], f"sglang-prefill-chunk:{chunk}/max-prefill-tokens:512")
                self.assertEqual(observed["busyAboveTokens"], 768)
            log = root / "worker.log"
            log.write_text("scheduler.init_model_worker max_total_num_tokens=1234, "
                           "chunked_prefill_size=128, max_prefill_tokens=512, max_running_requests=16\n")
            self.assertEqual(sglang_scheduler_settings(log, 128, 512),
                             {"chunkedPrefillTokens": 128, "maxPrefillTokens": 512})
            with self.assertRaisesRegex(RuntimeError, "did not report chunk 512"):
                sglang_scheduler_settings(log, 512, 512)

    def test_cache_override_checks_each_single_gpu_worker(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dump = root / "frontend.json"
            dump.write_bytes(json_bytes({"config": {"router_queue_threshold": 2.5}}))
            cards = root / "v1" / "mdc"
            cards.mkdir(parents=True)
            plan = {"model": "test", "gpuCount": 2}
            for rank in range(2):
                (cards / str(rank)).write_bytes(json_bytes({"type": "Model", "card_json": {"display_name": "test",
                    "runtime_config": {"max_num_batched_tokens": 384, "data_parallel_size": 1,
                                       "total_kv_blocks": 128}}}))
            runtime = read_runtime(dump, root, plan, 2.5, 384, 960, 128)
            self.assertEqual(runtime["engine"], "vllm-token-budget:384/kv-blocks-per-rank:128")
            self.assertEqual(runtime["reportedKvBlocks"], [128, 128])
            with self.assertRaisesRegex(RuntimeError, "KV cache blocks per rank differed"):
                read_runtime(dump, root, plan, 2.5, 384, 960, 176)
            (cards / "1").unlink()
            with self.assertRaisesRegex(RuntimeError, "configuration readback differed"):
                read_runtime(dump, root, plan, 2.5, 384, 960, 128)

    def test_preemption_receipt_requires_matching_monotone_series(self):
        series = b'vllm:num_preemptions_total{engine="0",model_name="model"}'
        before = preemption_counters(series + b" 1.0\npython_info 500\n")
        after = preemption_counters(series + b" 7.0\n")
        self.assertEqual(preemption_delta(before, after), 6)
        self.assertIsNone(preemption_delta(after, before))
        self.assertIsNone(preemption_delta(before, {}))
        self.assertIsNone(preemption_delta({}, {}))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            preemption_counters(series + b" 1.0\n" + series + b" 2.0\n")
