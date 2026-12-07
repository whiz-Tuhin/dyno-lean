import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments import kvcr_smoke


class KVCRSmokeTests(unittest.TestCase):
    def test_seed_then_transfer_use_separate_counter_windows(self):
        seeded = (
            'vllm:kvcr_transfer_blocks_total{operation="local_fill",engine="0"} 4.0\n'
            'vllm:kv_offload_tiering_write_bytes_total{tier="1:kvcr",engine="0"} 4096\n'
        )
        transferred = seeded + (
            'vllm:kvcr_transfer_blocks_total{operation="remote_deliver",engine="1"} 4\n'
            'vllm:kv_offload_tiering_read_bytes_total{tier="1:kvcr",engine="1"} 4.096e3\n'
            'vllm:prompt_tokens_by_source_total{source="external_kv_transfer",engine="1"} 256\n'
        )

        def call(_base, path, _payload=None, headers=None):
            if path == "/v1/models":
                return {"data": [{"id": "model"}]}
            rank = int(headers["x-dynamo-dp-rank"]) if headers else 0
            return {"nvext": {"worker_id": {"decode_worker_id": 123, "decode_dp_rank": rank}},
                    "usage": {"prompt_tokens_details": {"cached_tokens": 256 if rank else 0},
                              "completion_tokens": 8, "prompt_tokens": 280},
                    "choices": [{"finish_reason": "length"}]}

        with TemporaryDirectory() as tmp, patch.object(kvcr_smoke, "call", side_effect=call), patch.object(
                kvcr_smoke, "metrics", side_effect=["", seeded, transferred]):
            root = Path(tmp)
            kvcr_smoke.run("http://localhost", "http://localhost/metrics", root)
            receipt = json.loads((root / "http-receipt.json").read_bytes())
            self.assertEqual(receipt["source"]["metricDelta"]["locallyFilledBlocks"], 4)
            self.assertEqual(receipt["target"]["metricDelta"]["locallyFilledBlocks"], 0)
            self.assertEqual(receipt["target"]["metricDelta"]["peerDeliveredBlocks"], 4)
            self.assertEqual(receipt["target"]["metricDelta"]["externalPromptTokens"], 256)
            self.assertEqual((root / "metrics-after-target.prom").read_text(), transferred)

    def test_rank_reset_is_rejected_even_when_another_rank_counter_increases(self):
        series = 'vllm:kvcr_transfer_blocks_total{{operation="remote_deliver",engine="{}"}} {}\n'
        before = kvcr_smoke.counters(series.format(0, 4) + series.format(1, 10))
        after = kvcr_smoke.counters(series.format(0, 3) + series.format(1, 30))
        with self.assertRaisesRegex(ValueError, "peerDeliveredBlocks reset"):
            kvcr_smoke.counter_delta(before, after)
