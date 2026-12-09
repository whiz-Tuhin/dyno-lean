import json
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def sample(mode, order, gated):
    submitted = [{"event": "submitted", "transfer": peer} for peer in (1, 2)]
    terminal = [{"event": "terminal", "transfer": peer, "failed": False} for peer in (1, 2)]
    events = ([submitted[0], terminal[0], submitted[1], terminal[1]]
              if mode == "serial" else submitted + terminal)
    elapsed = 6_000_000 if mode == "serial" else 4_000_000
    read_return = elapsed + 250_000
    predecessor = 15_000_000 if gated else 30_000
    consumer_before = max(read_return + 25_000, predecessor + 5_000)
    return {
        "transfer": {"mode": mode, "elapsedNs": elapsed, "cpuNs": 2_000_000, "exactBytes": True,
                     "events": events + [{"event": "leaseReleased"}, {"event": "published", "failed": False}]},
        "hostOriginBracketNs": 10_000, "hostReadStartNs": 200_000,
        "hostReadReturnNs": read_return, "hostIssueDoneNs": read_return + 50_000,
        "predecessorNs": predecessor, "consumerBeforeNs": consumer_before,
        "consumerDoneNs": consumer_before + 10_000,
        "consumerSums": [64 * {1: 41, 2: 73}[peer] for peer in order],
    }


def fixture():
    cells = []
    for size, gated in ((2**28, False), (2**28, True), (2**30, True), (2**30, False)):
        blocks = []
        for order, modes in (([1, 2], ["serial", "overlap"]), ([2, 1], ["overlap", "serial"])):
            rounds = [{"control": [sample("serial", order, gated) for _ in range(2)],
                       "pairs": [[sample(mode, order, gated) for mode in pair]
                                 for pair in (modes, modes[::-1])]} for _ in range(3)]
            blocks.append({"peerOrder": order, "rounds": rounds})
        cells.append({"gated": gated, "bytesPerPeer": size, "blocks": blocks})
    return {"kind": "glm-nixl-native-consumer", "schemaVersion": 1, "regionsPerPeer": 64,
            "pollUs": 200, "predecessorCycles": 800_000_000, "cells": cells}


class NativeConsumerTests(unittest.TestCase):
    def check(self, capture):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.json"
            path.write_text(json.dumps(capture))
            result = subprocess.run([ROOT / ".lake/build/bin/dyno-lean", "check-native-consumer", path],
                                    capture_output=True, text=True, timeout=10)
        return result.returncode, json.loads(result.stdout)

    def test_only_a_proven_predecessor_can_mask_a_transfer_gain(self):
        capture = fixture()
        code, verdict = self.check(capture)
        self.assertEqual(code, 0)
        cells = verdict["details"]["cells"]
        self.assertEqual([cell["trials"] for cell in cells], [36] * 4)
        self.assertEqual([cell["openStreamCarryThrough"] for cell in cells], [True, False, False, True])
        self.assertEqual([cell["gainMaskedByPredecessor"] for cell in cells], [False, True, True, False])

        capture["cells"][1]["blocks"][0]["rounds"][0]["pairs"][0][0]["hostIssueDoneNs"] = 16_000_000
        code, verdict = self.check(capture)
        self.assertEqual(code, 0)
        changed = verdict["details"]["cells"][1]
        self.assertEqual(changed["gateProvenTrials"], 35)
        self.assertFalse(changed["gainMaskedByPredecessor"])

    def test_rejects_wrong_gpu_result_and_missing_order(self):
        for corrupt in (lambda c: c["blocks"][1]["rounds"][0]["control"][0]["consumerSums"].reverse(),
                        lambda c: c["blocks"].pop()):
            capture = fixture()
            corrupt(capture["cells"][0])
            code, verdict = self.check(capture)
            self.assertNotEqual(code, 0)
            self.assertEqual(verdict["status"], "rejected")
