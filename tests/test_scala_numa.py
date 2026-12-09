from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.collect_scala_rubin_copy import RUN_ORDER, copy_artifact
from experiments.collect_scala_k3_residency import trial_artifact
from experiments.scala_rubin_copy import copy_case


ROOT = Path(__file__).resolve().parents[1]
LEAN = ROOT / ".lake/build/bin/dyno-lean"
RECEIPT = ROOT / "experiments/results/scala-rhea-numa-272606.json"


@unittest.skipUnless(LEAN.is_file(), "build the Lean executable first")
class ScalaNumaTest(unittest.TestCase):
    def verify(self, payload, expected, mode="check-scala-numa-pair"):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "comparison.json"
            path.write_text(json.dumps(payload))
            result = subprocess.run([LEAN, mode, path], capture_output=True, text=True, timeout=10)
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

    def test_concurrent_copy_checks_placement_and_balanced_order(self):
        local, opposite = [0, 0, 2, 2], [2, 2, 0, 0]

        def case(label, devices, nodes, rate):
            return {"case": label, "hostmem": "thp", "aggregate_reps": [{"h2d": rate}] * 3,
                    "median_aggregate_GBps": {"h2d": rate}, "workers": [
                        {"gpu": device, "node": nodes[device], "dir": "h2d",
                         "mem": {"h2d": {"nodes": {str(nodes[device]): 65536}}}} for device in devices]}

        records = [{"sizeBytes": 4 << 30, "pageSizeBytes": 65536, "gpuLocalNuma": local,
                    "gpuOppositeNuma": opposite, "iterations": 8, "repeats": 3,
                    "copyKind": "CUDA copy engine"}]
        records.extend(case(f"one_gpu{device}_opposite", [device], opposite, 40) for device in (0, 2))
        records.extend(case(f"four_gpu_{index}_{mode}", range(4), local if mode == "local" else opposite,
                            400 if mode == "local" else 100) for index, mode in enumerate(RUN_ORDER, 1))
        records.append({"complete": True})

        def raw(rows):
            return "\n".join(json.dumps(record) for record in rows).encode()

        artifact = copy_artifact(raw(records))
        mode = "check-scala-copy-concurrency"
        details = self.verify(artifact, "accepted", mode)
        self.assertEqual(details["oppositeFractionOfProjectionPermille"], [625] * 4)
        self.assertTrue(details["allOppositeBelowAllLocal"])

        artifact["fourLocal"].pop()
        self.verify(artifact, "rejected", mode)
        reordered = records[:3] + [records[4], records[3]] + records[5:]
        with self.assertRaisesRegex(ValueError, "case order"):
            copy_artifact(raw(reordered))
        records[1]["workers"][0]["mem"]["h2d"]["nodes"]["2"] -= 1
        with self.assertRaisesRegex(ValueError, "full buffer coverage"):
            copy_artifact(raw(records))

    def test_live_runner_uses_numa_maps_string_keys(self):
        pages = {"1": 65536}
        result = {"workers": [{"gpu": 0, "mem": {"h2d": {"nodes": pages}}}]}
        with patch("experiments.scala_rubin_copy.os.sysconf", return_value=65536):
            copy_case(lambda name, workers: result, 4 << 30, "one_gpu0_opposite", [0], [1, 1, 0, 0])
            pages["1"] -= 1
            with self.assertRaisesRegex(ValueError, "full host-buffer coverage"):
                copy_case(lambda name, workers: result, 4 << 30, "one_gpu0_opposite", [0], [1, 1, 0, 0])

    def test_archived_rubin_copy_receipt_replays_from_raw_output(self):
        root = RECEIPT.parent
        receipt = json.loads((root / "scala-rubin-copy-273915.json").read_bytes())
        archive_path = root / receipt["rawArchive"]
        self.assertEqual(hashlib.sha256(archive_path.read_bytes()).hexdigest(), receipt["rawArchiveSha256"])
        with tarfile.open(archive_path) as archive:
            for name, digest in receipt["rawFileSha256"].items():
                self.assertEqual(hashlib.sha256(archive.extractfile(name).read()).hexdigest(), digest)
            artifact = copy_artifact(archive.extractfile("copy.jsonl").read())
        self.assertEqual(artifact, receipt["leanInput"])
        self.assertEqual(self.verify(artifact, "accepted", "check-scala-copy-concurrency"),
                         receipt["leanVerdict"]["details"])
        comparison = receipt["independentKimiComparison"]
        self.assertEqual(hashlib.sha256(RECEIPT.read_bytes()).hexdigest(), comparison["servingReceiptSha256"])
        self.assertEqual(self.verify(comparison["leanInput"], "accepted", "check-resource-floor"),
                         comparison["leanVerdict"]["details"])

    def test_kimi_residency_replay_checks_workload_and_reports_output_drift(self):
        resident = [3, 7, 11, 15]

        def trial(label, layers, byte_count, duration):
            arrivals = [10 + token * duration for token in range(512)]
            offers = [{"id": f"{label}-{index:02d}", "inputSha256": f"{index:064x}", "outputIds": [42] * 512,
                       "offeredNs": 1, "arrivalsNs": arrivals, "finishReason": {"type": "length"}}
                      for index in range(48)]
            baseline = {"resident_mla_layer_ids": layers, "decode_h2d_bytes": 0, "decode_programs": 0}
            completed = baseline | {"decode_h2d_bytes": byte_count, "decode_programs": 511}
            return {"schemaVersion": 1, "clients": 48, "inputTokens": 65536, "outputTokens": 512,
                    "before": [baseline], "after": [completed], "offers": offers,
                    "windowNs": 510 * duration, "decodeTokens": 48 * 511}

        payload = {"schemaVersion": 1, "kind": "scala-residency-pair", "residentMlaLayers": resident,
                   "stock": [trial_artifact(trial(label, [], 24000, 10), label, [])
                             for label in ("measure-1", "measure-2")],
                   "resident": [trial_artifact(trial(label, resident, 20000, 9), label, resident)
                                for label in ("measure-1", "measure-2")]}
        mode = "check-scala-residency-pair"
        details = self.verify(payload, "accepted", mode)
        self.assertTrue(details["exactOutputParity"])
        self.assertTrue(details["allResidentRatesAboveStock"])
        self.assertTrue(details["allResidentByteCountsBelowStock"])
        payload["resident"][0]["outputDigests"][0] = "0" * 64
        self.assertFalse(self.verify(payload, "accepted", mode)["exactOutputParity"])
        payload["resident"][0]["promptDigests"][0] = "f" * 64
        self.verify(payload, "rejected", mode)

        missing = trial("measure-1", resident, 20000, 9)
        missing["offers"][0]["outputIds"].pop()
        with self.assertRaisesRegex(ValueError, "missing native output IDs"):
            trial_artifact(missing, "measure-1", resident)
