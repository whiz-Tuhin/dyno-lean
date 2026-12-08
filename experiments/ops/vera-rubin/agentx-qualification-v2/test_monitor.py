import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from monitor import TRACK, collect


class CollectionTest(TestCase):
    def test_checked_gate_failure_preserves_replay_and_quality_separately(self):
        sealed = {"jobId": "37", "stage": "/sealed", "inputsSha256": "manifest", "protocolSha256": "protocol",
                  "imageSha256": "image", "gpuCount": 4, "requestedCpus": 24, "nodeCount": 1,
                  "account": "campaign", "partition": "backfill"}
        report = {"schemaVersion": 2, "kind": "vera-rubin-agentx-serving-qualification", "slurmJobId": "37",
                  "protocolSha256": "protocol", "imageSha256": "image", "gpuCount": 4,
                  "submissionValid": False, "verified": False,
                  "replay": {"passed": True, "requests": 4}, "qualitySmoke": {"passed": False, "gsm8kCorrect": 13}}
        slurm = "37|FAILED|65:0|node|1000|campaign|backfill|cpu=24,mem=13500M,node=1\nqualification-verification\n"
        with TemporaryDirectory() as directory:
            state = Path(directory)
            with patch("monitor.query", side_effect=[slurm, json.dumps(report)]) as native:
                tracker = collect(state, sealed)
            self.assertEqual(native.call_count, 2)
            self.assertEqual(tracker["collection"], "gate_failed")
            self.assertTrue(tracker["replay"]["passed"])
            self.assertFalse(tracker["qualitySmoke"]["passed"])
            self.assertEqual(json.loads((state / TRACK / "37/checked/results.json").read_bytes()), report)
