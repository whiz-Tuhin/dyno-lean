import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / ".lake/build/bin/dyno-lean"
spec = importlib.util.spec_from_file_location(
    "dspark_crossover", ROOT / "experiments/ops/deepseek-v41-routing/dspark_crossover.py")
draft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(draft)


def mode_line(config):
    return ("(EngineCore pid=42) INFO [core.py:152] Initializing a V1 LLM engine (v0.34) with config: "
            f"model='/model', speculative_config={config}, tokenizer='/model'")


def crossover():
    phases = []
    for cold_start, off_slot in enumerate((1, 0)):
        workers = []
        cases = []
        for slot in (0, 1):
            worker = cold_start * 2 + slot + 1
            off = slot == off_slot
            workers.append({"workerId": worker, "slot": slot,
                            "gpuHashes": [hashlib.sha256(bytes([2 * slot + gpu])).hexdigest() for gpu in (0, 1)],
                            "effectiveDraft": "off" if off else "dspark6"})
            for length in (513, 8193):
                for seed in (None, 7):
                    samples = []
                    for cache, namespace in (("cold", "a"), ("warm", "a"), ("cold", "b"), ("warm", "a"), ("cold", "c")):
                        warm = cache == "warm"
                        samples.append({"expectedCache": cache, "salt": f"{slot}-{length}-{seed}-{namespace}",
                                        "workerId": worker, "cachedPromptTokens": length - 1 if warm else 0,
                                        "nativeTokens": [6 if warm and not off else 5]})
                    cases.append({"targetWorkerId": worker, "promptTokens": length, "seed": seed, "samples": samples})
        phases.append({"offSlot": off_slot, "workers": workers,
                       "quality": {"schemaVersion": 1, "kind": "deepseek-same-worker-quality-controls",
                                   "workerIds": [row["workerId"] for row in workers], "cases": cases}})
    return {"schemaVersion": 1, "kind": "deepseek-dspark-crossover", "phases": phases}


class DraftModeTests(unittest.TestCase):
    def test_requires_one_native_startup_with_the_pinned_mode(self):
        off = mode_line("None")
        on = mode_line("SpeculativeConfig(method='dspark', model='/model', num_spec_tokens=6)")
        self.assertEqual(draft.effective_draft(off), "off")
        self.assertEqual(draft.effective_draft(on), "dspark6")
        self.assertEqual(draft.effective_draft(on + "\n" + off), "unknown")
        self.assertEqual(draft.effective_draft(on.replace("tokens=6", "tokens=7")), "unknown")


@unittest.skipUnless(CHECKER.is_file(), "build dyno-lean to run the artifact checks")
class DraftCrossoverTests(unittest.TestCase):
    def check(self, receipt):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            path.write_text(json.dumps(receipt))
            result = subprocess.run([CHECKER, "check-dspark-crossover", path], capture_output=True, text=True, timeout=10)
        return json.loads(result.stdout)

    def test_reports_a_matched_quality_difference(self):
        verdict = self.check(crossover())
        self.assertEqual(verdict["status"], "accepted")
        self.assertEqual(verdict["details"], {"matchedDraftPairs": 8, "dsparkRepeatableCases": 0,
                                             "noDraftRepeatableCases": 8, "dsparkFirstTokenDifferences": 16,
                                             "noDraftFirstTokenDifferences": 0})

    def test_refuses_changed_devices_or_unmatched_cache(self):
        receipt = crossover()
        receipt["phases"][1]["workers"][0]["gpuHashes"][0] = "a" * 64
        self.assertEqual(self.check(receipt)["status"], "rejected")
        receipt = crossover()
        receipt["phases"][1]["quality"]["cases"][0]["samples"][1]["cachedPromptTokens"] = 384
        verdict = self.check(receipt)
        self.assertEqual(verdict["status"], "inconclusive")
        self.assertEqual(verdict["details"]["matchedDraftPairs"], 7)
