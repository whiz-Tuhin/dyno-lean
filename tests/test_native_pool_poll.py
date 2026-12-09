import json
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / ".lake/build/bin/dyno-lean"


@unittest.skipUnless(CHECKER.is_file(), "run lake build to exercise the polling comparator")
class NativePoolPollingTests(unittest.TestCase):
    def check(self, cell):
        with tempfile.TemporaryDirectory() as temp:
            receipt = Path(temp) / "cell.json"
            receipt.write_text(json.dumps({"schemaVersion": 1, "kind": "native-pool-poll", "cell": cell}))
            result = subprocess.run([CHECKER, "check-native-pool-poll", receipt],
                                    capture_output=True, text=True, timeout=10)
        verdict = json.loads(result.stdout)
        return result.returncode, verdict

    def cell(self):
        def pair(order, peers):
            return [{"pollUs": poll, "peerOrder": peers, "trial": {
                "mode": "overlap", "elapsedNs": 1000 if poll else 800, "cpuNs": 100,
                "exactBytes": True, "events": [
                    {"event": "submitted", "transfer": 1}, {"event": "submitted", "transfer": 2},
                    {"event": "terminal", "transfer": 1, "failed": False},
                    {"event": "terminal", "transfer": 2, "failed": False},
                    {"event": "leaseReleased"}, {"event": "published", "failed": False},
                ],
            }} for poll in order for _ in range(7)]

        return {"bytesPerPeer": 1 << 20,
                "stockControl": [pair((200, 200), [1, 2]), pair((200, 200), [2, 1])],
                "contrasts": [pair((200, 0), [1, 2]), pair((0, 200), [1, 2]),
                              pair((0, 200), [2, 1]), pair((200, 0), [2, 1])]}

    def test_paired_result_requires_wall_gain_and_limits_cpu(self):
        cell = self.cell()
        code, verdict = self.check(cell)
        self.assertEqual((code, verdict["reason"]), (0, "native_pool_poll_pair_checked"))
        self.assertEqual(verdict["details"]["trials"], 84)
        self.assertTrue(verdict["details"]["clearsDriftAndCpuGateInBothOrders"])
        for row in cell["contrasts"][0][7:]:
            row["trial"]["cpuNs"] = 106
        code, verdict = self.check(cell)
        self.assertEqual(code, 0)
        self.assertFalse(verdict["details"]["clearsDriftAndCpuGateInBothOrders"])

    def test_rejects_wrong_peer_order_and_bad_bytes(self):
        for field, changes in (("peerOrder", [2, 1]), ("exactBytes", False)):
            with self.subTest(field=field):
                cell = self.cell()
                row = cell["contrasts"][0][0]
                destination = row if field == "peerOrder" else row["trial"]
                destination[field] = changes
                code, verdict = self.check(cell)
                self.assertEqual((code, verdict["reason"]), (1, "invalid_native_pool_poll_pair"))

    def test_contended_gain_requires_inflight_background_in_every_trial(self):
        cell = self.cell()
        cell["backgroundBytesPerPeer"] = 64 << 20
        groups = cell["stockControl"] + cell["contrasts"]
        for group in groups:
            for row in group:
                row["background"] = {"bytesPerPeer": 64 << 20, "exactBytes": True,
                                     "pendingAfterForegroundSubmissions": [1, 2],
                                     "events": row["trial"]["events"][:4]}
        code, verdict = self.check(cell)
        self.assertEqual(code, 0)
        self.assertEqual(verdict["details"]["backgroundActiveTrials"], 84)
        self.assertTrue(verdict["details"]["clearsDriftAndCpuGateInBothOrders"])
        background = groups[0][0]["background"]
        background["pendingAfterForegroundSubmissions"] = []
        code, verdict = self.check(cell)
        self.assertEqual(code, 0)
        self.assertEqual(verdict["details"]["backgroundActiveTrials"], 83)
        self.assertFalse(verdict["details"]["clearsDriftAndCpuGateInBothOrders"])
        background["exactBytes"] = False
        code, verdict = self.check(cell)
        self.assertEqual((code, verdict["reason"]), (1, "invalid_native_pool_poll_pair"))
