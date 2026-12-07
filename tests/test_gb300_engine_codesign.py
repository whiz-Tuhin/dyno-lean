import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dynosim.capture import json_bytes, sha256
from experiments.gb300_engine_codesign import read_runtime
from experiments.live_engine_codesign import ARMS, gb300_receipt


class GB300CodesignTests(unittest.TestCase):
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
            allocation = json_bytes({"planSha256": "plan", "slurmJobId": "123"})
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
            receipt.write_bytes(json_bytes({"schemaVersion": 1, "kind": "gb300-vllm-codesign-launch",
                                           "planSha256": "plan", "allocationSha256": sha256(allocation),
                                           "arms": arms}))
            result = gb300_receipt(receipt, "plan", digests)
            self.assertEqual(result["slurmJobId"], "123")
            self.assertEqual(result["arms"]["joint"]["peakSampledPending"], 3)
            (root / "joint" / "queue-samples.json").write_text(json.dumps([]))
            with self.assertRaisesRegex(ValueError, "joint capture or runtime telemetry changed"):
                gb300_receipt(receipt, "plan", digests)
