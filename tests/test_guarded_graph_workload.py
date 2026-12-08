import collections
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dynosim.capture import json_bytes, sha256
from experiments.collect_early_receive import guarded_graph_receipt
from experiments.prepare_early_receive import (
    QWEN8B_METADATA, QWEN8B_MODEL, QWEN8B_REFERENCE_KIND, QWEN8B_WEIGHTS,
    qwen8b_planned_load, reference_plan,
)
from experiments.vllm_early_receive import AFTER, BEFORE


def reference_receipt(plan: dict) -> bytes:
    tokens = list(range(8))
    return json_bytes({
        "kind": QWEN8B_REFERENCE_KIND, "status": "qualified", "model": QWEN8B_MODEL,
        "modelFileDigests": {**QWEN8B_METADATA, **dict.fromkeys(QWEN8B_WEIGHTS, "0" * 64)},
        "references": [{"offerId": row["id"], "promptSha256": sha256(json_bytes(row["prompt"])),
                        "tokenIds": tokens, "expectedTokenSha256": sha256(json_bytes(tokens))}
                       for row in reference_plan(plan)["requests"]],
        **({"decodeGraphMixedWorkload": True, "eagerContextTokens": 4096} if plan.get("decodeGraphMixedWorkload") else {}),
    })


class GuardedGraphWorkloadTests(unittest.TestCase):
    def setUp(self):
        self.stock = {"windowUs": 10_500_000, "concurrency": 32, "requests": [
            {"id": f"request-{i}", "prompt": [i] * (64 if i % 2 else 256), "outputTokens": 8,
             "arrivalUs": i, "expectedTokenSha256": "0" * 64} for i in range(48)
        ]}
        self.mixed = {**self.stock, "decodeGraphMixedWorkload": True}

    def test_reference_keeps_offer_ids_and_exercises_both_sides_of_capture_bound(self):
        rows = reference_plan(self.mixed)["requests"]
        self.assertEqual([row["id"] for row in rows], [row["id"] for row in self.stock["requests"]])
        self.assertEqual(collections.Counter(len(row["prompt"]) for row in rows),
                         dict.fromkeys((64, 256, 263, 264, 265, 266, 512, 1024), 6))
        self.assertEqual([row["arrivalUs"] for row in rows], [i * 500_000 for i in range(48)])
        self.assertTrue(all("expectedTokenSha256" not in row for row in rows))
        self.assertTrue({271, 272, 273}.issubset({len(row["prompt"]) + row["outputTokens"] for row in rows}))
        self.assertEqual(rows[:2], reference_plan(self.stock)["requests"][:2])

    def test_loaded_plan_rejects_stock_reference_and_keeps_fixed_offer_timing(self):
        stock_receipt = reference_receipt(self.stock)
        with self.assertRaisesRegex(ValueError, "different workload cohort"):
            qwen8b_planned_load(self.mixed, stock_receipt)
        with self.assertRaisesRegex(ValueError, "requires the stock context limit"):
            qwen8b_planned_load(self.mixed, json_bytes({**json.loads(stock_receipt), "decodeGraphMixedWorkload": True}))
        with self.assertRaisesRegex(ValueError, "does not match the sealed prompt"):
            qwen8b_planned_load(self.mixed, json_bytes({**json.loads(stock_receipt), "decodeGraphMixedWorkload": True,
                                                       "eagerContextTokens": 4096}))
        receipt = reference_receipt(self.mixed)
        loaded = qwen8b_planned_load(self.mixed, receipt)
        self.assertEqual(loaded["earlyReceiveModelReferenceSha256"], sha256(receipt))
        self.assertEqual(loaded["windowUs"], self.stock["windowUs"])
        self.assertEqual(loaded["concurrency"], self.stock["concurrency"])
        self.assertEqual(loaded["earlyReceiveLoadRps"], 24)
        self.assertEqual([row["arrivalUs"] for row in loaded["requests"]], [i * 1_000_000 // 24 for i in range(240)])
        self.assertEqual(collections.Counter(len(row["prompt"]) for row in loaded["requests"]),
                         dict.fromkeys((64, 256, 263, 264, 265, 266, 512, 1024), 30))

    def test_guard_receipt_removes_warmup_and_accounts_for_every_forward(self):
        before = [["NONE", [8], [1]]]
        after = before + [["FULL", [271], [1]], ["NONE", [8, 272], [1, 1]]]
        modes = {"FULL": 1, "NONE": 1, "PIECEWISE": 0}
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            for name, batches in ((BEFORE, before), (AFTER, after)):
                (directory / name).write_bytes(json_bytes({"graphContext": {
                    "bound": 272, "captureCalls": 6, "batches": batches,
                }}))
            with patch("experiments.collect_early_receive.subprocess.run", return_value=SimpleNamespace(
                    returncode=0, stdout=json_bytes({"status": "accepted"}))):
                receipt = guarded_graph_receipt(directory, 272, modes, True, directory, Path("checker"))
            self.assertEqual((receipt["oversizedBatches"], receipt["mixedBatches"], receipt["forwardCount"]), (1, 1, 2))
            with self.assertRaisesRegex(ValueError, "every measured model forward"):
                guarded_graph_receipt(directory, 272, {**modes, "NONE": 2}, True, directory, Path("checker"))
