import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments.generated_tests import DEFAULT_NATIVE, check_actions, counterexample, generated_plans, run_suite


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "rust-adapter" / "Cargo.toml"
BIN = ROOT / ".lake" / "build" / "bin" / "dyno-lean"
SOURCE = ROOT / "vendor" / "dynamo"
CARGO = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")


def source_git(*args):
    return subprocess.run(["git", "-C", SOURCE, *args], capture_output=True, text=True,
                          check=True, timeout=10).stdout.strip()


def source_has_tracked_changes():
    return bool(source_git("status", "--porcelain", "--untracked-files=no", "--", "Cargo.toml", "Cargo.lock",
                           "lib/router/protocol", "lib/router/slot-tracker", "lib/tokens"))


def run_adapter(*args):
    return subprocess.run(
        [CARGO, "+1.96.1", "run", "--quiet", "--offline", "--locked", "--manifest-path",
         str(MANIFEST), "--", *args],
        capture_output=True,
        text=True,
        timeout=240,
        check=True,
    )


def replay_batch(lines):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "traces.jsonl"
        path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
        return subprocess.run(
            [BIN, "replay-batch", str(path)],
            capture_output=True,
            text=True,
            timeout=30,
        )


class RustAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not Path(CARGO).exists():
            raise unittest.SkipTest("Rust 1.96.1 cargo is unavailable")

    def test_default_capture_stays_replayable(self):
        result = run_adapter()
        self.assertEqual(result.stderr, "")
        trace = json.loads(result.stdout)
        self.assertEqual(trace["kind"], "router-lease")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slot-trace.json"
            path.write_text(json.dumps(trace))
            replay = subprocess.run([BIN, "replay", path], capture_output=True, text=True, timeout=10)
        verdict = json.loads(replay.stdout)
        self.assertEqual((replay.returncode, verdict["status"]), (0, "accepted"))
        self.assertIsNone(verdict["details"]["finalBooking"])

    def test_lean_generated_slot_cases_run_in_the_existing_suite(self):
        run_adapter("--expiry")
        plans = generated_plans(BIN, 6)
        report = run_suite(BIN, DEFAULT_NATIVE, plans)
        self.assertEqual((report["status"], report["counts"]["accepted"], report["cases"]), ("passed", 328, 328))
        self.assertEqual(report["dynamoBuild"]["revision"], source_git("rev-parse", "HEAD"))
        plan = next(plan for plan in plans if plan["actions"][:4] == [
            {"event": "book", "attempt": 1}, {"event": "expireLocal", "attempt": 1},
            {"event": "book", "attempt": 2}, {"event": "expireLocal", "attempt": 1},
        ])
        verdict = {"status": "rejected", "reason": "expiry_snapshot_mismatch", "details": {"sequence": 3}}
        replay = counterexample(plan, verdict)["replay"]
        self.assertEqual(len(replay["actions"]), 4)
        self.assertEqual(run_suite(BIN, DEFAULT_NATIVE, [replay])["status"], "passed")

    def test_lean_generated_slot_routing_checks_both_workers(self):
        run_adapter("--expiry")
        plans = generated_plans(BIN, 5, "slot-routing")
        report = run_suite(BIN, DEFAULT_NATIVE, plans)
        self.assertEqual((report["component"], report["status"], report["counts"]["accepted"], report["cases"]),
                         ("slot-routing", "passed", 1664, 1664))
        self.assertEqual(report["dynamoBuild"]["revision"], source_git("rev-parse", "HEAD"))
        actions = [
            {"event": "book", "attempt": 1, "workerId": 1},
            {"event": "expireLocal", "attempt": 1, "workerId": 1},
            {"event": "book", "attempt": 2, "workerId": 2},
            {"event": "expireLocal", "attempt": 2, "workerId": 1},
            {"event": "free", "attempt": 2, "workerId": 2},
        ]
        plan = next(plan for plan in plans if plan["actions"] == actions)
        captured = subprocess.run([DEFAULT_NATIVE, "--generated-jsonl"], input=json.dumps(plan) + "\n",
                                  capture_output=True, text=True, timeout=10, check=True)
        trace = json.loads(captured.stdout)
        _, _, _, wrong_worker, free = trace["events"]
        self.assertEqual((wrong_worker["bookingWorkerAfter"], wrong_worker["activeWorkerCounts"],
                          wrong_worker["publishedFreeWorkers"]), (2, [0, 1], []))
        self.assertEqual((free["bookingWorkerAfter"], free["activeWorkerCounts"], free["publishedFreeWorkers"]),
                         (None, [0, 0], [2]))

    def test_generated_routing_case_cannot_select_the_single_worker_checker(self):
        run_adapter("--expiry")
        plan = generated_plans(BIN, 1, "slot-routing")[0]
        captured = subprocess.run([DEFAULT_NATIVE, "--generated-jsonl"], input=json.dumps(plan) + "\n",
                                  capture_output=True, text=True, timeout=10, check=True)
        trace = json.loads(captured.stdout)
        trace["events"][0]["activeWorkerCounts"] = [0, 0]
        self.assertIsNone(check_actions(plan, trace))
        verdict = json.loads(replay_batch([trace]).stdout)
        self.assertEqual(verdict["details"]["results"][0]["verdict"]["status"], "rejected")
        trace["kind"] = "router-expiry"
        verdict = check_actions(plan, trace)
        self.assertEqual((verdict["status"], verdict["reason"]),
                         ("adapter_error", "native_capture_kind_differs_from_generated_plan"))

    def test_local_expiry_is_attempt_fenced_and_does_not_publish_free(self):
        result = run_adapter("--expiry")
        self.assertEqual(result.stderr, "")
        trace = json.loads(result.stdout)
        self.assertEqual((trace["schemaVersion"], trace["kind"]), (1, "router-expiry"))
        self.assertEqual(trace["capture"]["revision"], source_git("rev-parse", "HEAD"))
        self.assertEqual(trace["capture"]["trackedChanges"], source_has_tracked_changes())

        events = trace["events"]
        self.assertEqual([event["event"] for event in events],
                         ["book", "expireLocal", "book", "expireLocal", "free"])
        self.assertEqual([event["sequence"] for event in events], list(range(5)))
        first, expiry, replacement, stale_expiry, free = events
        self.assertEqual(first["outcome"], "applied")
        self.assertEqual(first["bookingAfter"], first["attempt"])
        self.assertEqual(first["publishedFreeCount"], 0)
        self.assertEqual((expiry["attempt"], expiry["outcome"], expiry["bookingAfter"],
                          expiry["publishedFreeCount"]),
                         (first["attempt"], "applied", None, 0))
        self.assertNotEqual(replacement["attempt"], first["attempt"])
        self.assertEqual((replacement["outcome"], replacement["bookingAfter"],
                          replacement["publishedFreeCount"]),
                         ("applied", replacement["attempt"], 0))
        self.assertEqual((stale_expiry["attempt"], stale_expiry["outcome"],
                          stale_expiry["bookingAfter"], stale_expiry["publishedFreeCount"]),
                         (first["attempt"], "no_change", replacement["attempt"], 0))
        self.assertEqual((free["attempt"], free["outcome"], free["bookingAfter"],
                          free["publishedFreeCount"]),
                         (replacement["attempt"], "applied", None, 1))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "expiry-trace.json"
            path.write_text(json.dumps(trace))
            replay = subprocess.run([BIN, "replay", path], capture_output=True, text=True, timeout=10)
        verdict = json.loads(replay.stdout)
        self.assertEqual((replay.returncode, verdict["status"]), (0, "accepted"))

    def test_bounded_sequence_sweep_replays_and_negative_controls_reject(self):
        result = run_adapter("--sweep-jsonl")
        self.assertEqual(result.stderr, "")
        traces = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(traces), 49)
        self.assertEqual(len({trace["key"]["requestId"] for trace in traces}), len(traces))
        revision = source_git("rev-parse", "HEAD")
        dirty = source_has_tracked_changes()
        for trace in traces:
            self.assertEqual((trace["schemaVersion"], trace["kind"]), (1, "router-expiry"))
            self.assertEqual(trace["capture"]["source"], "dynamo-slot-tracker")
            self.assertEqual(trace["capture"]["revision"], revision)
            self.assertEqual(trace["capture"]["trackedChanges"], dirty)
            self.assertTrue(trace["capture"]["complete"])
            self.assertEqual(trace["capture"]["expectedEvents"], len(trace["events"]))
            self.assertEqual([event["sequence"] for event in trace["events"]],
                             list(range(len(trace["events"]))))

        replay = replay_batch(traces)
        self.assertEqual(replay.stderr, "")
        batch = json.loads(replay.stdout)
        self.assertEqual((replay.returncode, batch["status"], batch["reason"]),
                         (0, "accepted", "batch_checked"))
        self.assertEqual(batch["details"]["counts"],
                         {"accepted": 49, "rejected": 0, "invalid_input": 0, "inconclusive": 0})
        self.assertEqual(len(batch["details"]["results"]), 49)
        self.assertTrue(all(row["verdict"]["status"] == "accepted"
                            for row in batch["details"]["results"]))

        events = [event for trace in traces for event in trace["events"]]
        observed = {}
        for event in events:
            key = (event["event"], event["outcome"])
            observed[key] = observed.get(key, 0) + 1
        self.assertEqual(observed, {
            ("book", "applied"): 219,
            ("expireLocal", "applied"): 145,
            ("expireLocal", "no_change"): 49,
            ("free", "applied"): 74,
            ("free", "no_change"): 98,
        })
        published_total = 0
        for trace in traces:
            published = 0
            for event in trace["events"]:
                published += int(event["event"] == "free" and event["outcome"] == "applied")
                self.assertEqual(event["publishedFreeCount"], published)
            self.assertIsNone(trace["events"][-1]["bookingAfter"])
            published_total += published
        self.assertEqual(published_total, 74)

        # Each bad observation starts from a Rust-produced trace. These controls
        # isolate outcome, booking, local-expiry publication, stale-free
        # publication, and matching-free publication checks.
        reference = next(trace for trace in traces
                         if trace["key"]["requestId"] == "dyno-lean-sweep-case-00")
        controls = []
        for index, field, value in [
            (3, "outcome", "applied"),
            (4, "bookingAfter", None),
            (4, "publishedFreeCount", 1),
            (5, "publishedFreeCount", 1),
            (7, "publishedFreeCount", 0),
        ]:
            control = json.loads(json.dumps(reference))
            control["events"][index][field] = value
            controls.append(control)
        rejected = replay_batch(controls)
        self.assertEqual(rejected.stderr, "")
        negative = json.loads(rejected.stdout)
        self.assertEqual((rejected.returncode, negative["status"]), (1, "rejected"))
        self.assertEqual(negative["details"]["counts"],
                         {"accepted": 0, "rejected": 5, "invalid_input": 0, "inconclusive": 0})
        self.assertTrue(all(row["verdict"]["reason"] == "expiry_snapshot_mismatch"
                            for row in negative["details"]["results"]))

        truncated = json.loads(json.dumps(reference))
        truncated["events"].pop()
        incomplete = replay_batch([truncated])
        self.assertEqual(incomplete.stderr, "")
        capture_control = json.loads(incomplete.stdout)
        self.assertEqual((incomplete.returncode, capture_control["status"]), (3, "inconclusive"))
        self.assertEqual(capture_control["details"]["counts"],
                         {"accepted": 0, "rejected": 0, "invalid_input": 0, "inconclusive": 1})
        self.assertEqual(capture_control["details"]["results"][0]["verdict"]["reason"],
                         "event_count_mismatch")


if __name__ == "__main__":
    unittest.main()
