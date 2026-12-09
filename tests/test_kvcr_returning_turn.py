import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.kvcr_g2_single_slot import CHECKER
from experiments.kvcr_returning_turn import (
    ARM_ORDER,
    BLOCK_BYTES,
    PREFIX_LENGTHS,
    delta,
    episode,
)


def capture():
    rounds = []
    for arm in ARM_ORDER:
        cases = []
        for i, width in enumerate(PREFIX_LENGTHS):
            seed, _, returning = episode(i, arm)
            external = width if arm == "restore" else 0
            cases.append({
                "ordinal": i, "prefixTokens": width, "seedIds": seed, "promptIds": returning,
                "outputIds": [1, 2], "churnBlocks": 180, "gpuCachedPromptTokens": 0,
                "externalPromptTokens": external, "computedPromptTokens": len(returning) - external,
                "localRestoredBlocks": external // 64, "tierReadBytes": external // 64 * BLOCK_BYTES,
                "ttftNs": 10_000, "elapsedNs": 11_000,
            })
        rounds.append({"arm": arm, "cases": cases})
    return {"schemaVersion": 1, "kind": "kvcr-returning-turn", "rounds": rounds}


class ReturningTurnTests(unittest.TestCase):
    def check(self, artifact):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "return.json"
            path.write_text(json.dumps(artifact))
            result = subprocess.run([CHECKER, "check-kvcr-returning-turn", path], capture_output=True,
                                    check=False, text=True, timeout=10)
        verdict = json.loads(result.stdout)
        self.assertEqual(result.returncode, int(verdict["status"] != "accepted"))
        return verdict

    def test_lean_rejects_fast_output_from_the_wrong_token_source(self):
        artifact = capture()
        self.assertEqual(self.check(artifact)["details"], {"probes": 16, "externalPromptTokens": 4096})
        row = artifact["rounds"][1]["cases"][0]
        row["externalPromptTokens"] = 0
        row["gpuCachedPromptTokens"] = row["prefixTokens"]
        self.assertEqual(self.check(artifact)["reason"], "kvcr_returning_token_accounting")

    def test_lean_rejects_wrong_prefix_output_or_native_read_bytes(self):
        for key, value, reason in (
            ("seedIds", [9] * (256 + 32), "kvcr_returning_seed_mismatch"),
            ("outputIds", [2, 1], "kvcr_returning_paired_output"),
            ("tierReadBytes", 4 * BLOCK_BYTES - 1, "kvcr_returning_restore_accounting"),
        ):
            artifact = capture()
            artifact["rounds"][1]["cases"][0][key] = value
            with self.subTest(key=key):
                self.assertEqual(self.check(artifact)["reason"], reason)

    def test_counter_window_distinguishes_local_restore_from_other_kvcr_operations(self):
        prefix = 'vllm:kvcr_transfer_blocks_total{engine="0",operation="%s"} %d\n'
        before = prefix % ("local_fill", 10)
        after = before + prefix % ("local_deliver", 4) + prefix % ("remote_deliver", 5)
        recorded = delta(before, after)
        self.assertEqual(recorded["localRestoredBlocks"], 4)
        self.assertEqual(recorded["locallyFilledBlocks"], 0)
