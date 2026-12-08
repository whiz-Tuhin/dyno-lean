import collections
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dynosim.capture import json_bytes, sha256
from experiments.collect_early_receive import guarded_graph_receipt
from experiments.guarded_graph_workload import shuffled_mixed_graph_offers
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

    def test_shuffled_load_preserves_offers_and_diversifies_predecessors(self):
        source = qwen8b_planned_load(self.mixed, reference_receipt(self.mixed))["requests"]
        shuffled, summary = shuffled_mixed_graph_offers(source)
        original = {row["id"]: row for row in source}
        self.assertEqual(len(shuffled), len(original))
        self.assertEqual(shuffled[:8], source[:8])
        self.assertNotEqual(shuffled[8:], source[8:])
        self.assertEqual([row["arrivalUs"] for row in shuffled], [row["arrivalUs"] for row in source])
        self.assertEqual({row["id"]: {**row, "arrivalUs": original[row["id"]]["arrivalUs"]} for row in shuffled}, original)
        self.assertEqual(shuffled_mixed_graph_offers(source), (shuffled, summary))

        observed = collections.defaultdict(collections.Counter)
        for previous, following in zip(shuffled[7:-1], shuffled[8:], strict=True):
            observed[str(len(following["prompt"]))][str(len(previous["prompt"]))] += 1
        lengths = {"64", "256", "263", "264", "265", "266", "512", "1024"}
        self.assertEqual(set(observed), lengths)
        self.assertTrue(all(set(counts) == lengths for counts in observed.values()))
        self.assertTrue(all(min(observed[length].values()) >= 2 for length in ("256", "1024")))
        self.assertEqual(summary["predecessorCounts"], observed)
        self.assertEqual(summary["sourceRequestsSha256"], sha256(json_bytes(source)))
        self.assertEqual(summary["shuffledRequestsSha256"], sha256(json_bytes(shuffled)))
        self.assertEqual(summary["summarySha256"],
                         sha256(json_bytes({key: value for key, value in summary.items() if key != "summarySha256"})))

    def test_shuffled_load_detects_malformed_offers_and_binds_valid_shape_changes(self):
        source = qwen8b_planned_load(self.mixed, reference_receipt(self.mixed))["requests"]
        for change in ({"arrivalUs": 1}, {"id": source[1]["id"]}, {"expectedTokenSha256": "unsealed"}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "expected 240 sealed"):
                shuffled_mixed_graph_offers([{**source[0], **change}, *source[1:]])

        _, original_summary = shuffled_mixed_graph_offers(source)
        _, changed_summary = shuffled_mixed_graph_offers([{**source[0], "expectedTokenSha256": "f" * 64}, *source[1:]])
        for seal in ("sourceRequestsSha256", "shuffledRequestsSha256", "summarySha256"):
            self.assertNotEqual(original_summary[seal], changed_summary[seal])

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
