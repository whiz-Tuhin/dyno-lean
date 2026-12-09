from copy import deepcopy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
LEAN = ROOT / ".lake/build/bin/dyno-lean"
RECEIPT = ROOT / "experiments/results/scala-rhea-numa-272606.json"


@unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
class ScalaNumaTest(unittest.TestCase):
    def verify(self, payload, expected):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "comparison.json"
            path.write_text(json.dumps(payload))
            result = subprocess.run([LEAN, "check-scala-numa-pair", path], capture_output=True, text=True, timeout=10)
        verdict = json.loads(result.stdout)
        self.assertEqual((verdict["status"], result.returncode), (expected, 0 if expected == "accepted" else 1), verdict)
        return verdict["details"]

    def test_archived_pair_requires_opposite_placement_and_matched_decode_work(self):
        archived = json.loads(RECEIPT.read_bytes())
        payload = archived["leanInput"]
        self.assertEqual(self.verify(payload, "accepted"), archived["leanVerdict"]["details"])
        for field, value in (("rankH2dBytes", payload["localArm"]["rankH2dBytes"] + 1),
                             ("decodeTokens", payload["localArm"]["decodeTokens"] - 1),
                             ("bindings", payload["localArm"]["bindings"]),
                             ("engineTokensPerSecMilli", 200_000)):
            with self.subTest(field=field):
                corrupted = deepcopy(payload)
                corrupted["oppositeArm"][field] = value
                self.verify(corrupted, "rejected")
