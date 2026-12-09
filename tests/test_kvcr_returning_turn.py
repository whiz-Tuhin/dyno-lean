import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from experiments.kvcr_g2_single_slot import CHECKER
from experiments.kvcr_returning_turn import (
    ARM_ORDER,
    BLOCK_BYTES,
    SELECTIVE_ARM_ORDER,
    delta,
    episode,
    prefix_lengths,
)
from experiments.kvcr_selective_restore import qualify


def capture(kind="kvcr-returning-turn"):
    rounds = []
    for arm in ARM_ORDER if kind == "kvcr-returning-turn" else SELECTIVE_ARM_ORDER:
        cases = []
        for i, width in enumerate(prefix_lengths(arm)):
            seed, _, returning = episode(i, arm)
            external = width if arm in ("restore", "control") or (arm == "selective" and width > 768) else 0
            cases.append({
                "ordinal": i, "prefixTokens": width, "seedIds": seed, "promptIds": returning,
                "outputIds": [1, 2], "churnBlocks": 180, "gpuCachedPromptTokens": 0,
                "externalPromptTokens": external, "computedPromptTokens": len(returning) - external,
                "localRestoredBlocks": external // 64, "tierReadBytes": external // 64 * BLOCK_BYTES,
                "ttftNs": 10_000, "elapsedNs": 11_000,
            })
        rounds.append({"arm": arm, "cases": cases})
    return {"schemaVersion": 1, "kind": kind, "rounds": rounds}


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

    def test_selective_gate_requires_matching_seeds_and_retained_long_restore(self):
        artifact = capture("kvcr-selective-restore")
        self.assertEqual(self.check(artifact)["details"], {"probes": 16, "externalPromptTokens": 10240})
        heldout = artifact["rounds"][1]["cases"][2]
        heldout.update(computedPromptTokens=len(heldout["promptIds"]), externalPromptTokens=0,
                       localRestoredBlocks=0, tierReadBytes=0)
        self.assertEqual(self.check(artifact)["reason"], "kvcr_returning_restore_accounting")
        artifact = capture("kvcr-selective-restore")
        artifact["rounds"][1]["cases"][0]["seedIds"][-1] += 1
        self.assertEqual(self.check(artifact)["reason"], "kvcr_returning_paired_output")

    def test_policy_applies_only_to_short_requests_on_the_single_kvcr_secondary(self):
        class Filter:
            ALL = object()

            def __init__(self, matchers):
                self.matchers = matchers

        def create(req, _scheduler):
            return SimpleNamespace(load_tier_filter=Filter.ALL, kv_transfer_params=req.params)

        module = SimpleNamespace(_create_req_context=create, TierFilter=Filter, KV_LOAD_TIERS_KEY="kv_load_tiers")
        qualify(module, "selective")
        for prompt_tokens, tiers, params, expected_skip in [
            (800, ["kvcr"], {}, True),
            (801, ["kvcr"], {}, False),
            (288, ["kvcr"], {"kv_load_tiers": [{}]}, False),
            (288, ["kvcr", "fs"], {}, False),
            (288, ["fs"], {}, False),
        ]:
            req = SimpleNamespace(num_prompt_tokens=prompt_tokens, params=params)
            scheduler = SimpleNamespace(manager=SimpleNamespace(
                secondary_tiers=[SimpleNamespace(tier_type=tier) for tier in tiers]))
            context = module._create_req_context(req, scheduler)
            self.assertEqual(context.load_tier_filter is not Filter.ALL, expected_skip)
            self.assertEqual(context.kv_transfer_params, params)
