"""Replay the real slot-tracker sweep, check negative controls, and measure replay overhead."""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]


def invoke(args):
    result = subprocess.run(args, capture_output=True, check=False, timeout=10)
    if result.returncode not in (0, 1, 2, 3) or not result.stdout:
        raise ValueError(f"unexpected exit {result.returncode}: {result.stderr.decode(errors='replace')}")
    return result.returncode, result.stdout


def write_jsonl(path, artifacts):
    path.write_text("".join(json.dumps(artifact, separators=(",", ":")) + "\n" for artifact in artifacts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    parser.add_argument("--adapter", type=Path, default=ROOT / "rust-adapter/target/debug/dyno-lean-slot-trace")
    args = parser.parse_args()
    adapter = args.adapter.resolve(strict=True)
    checker = args.checker.resolve(strict=True)
    raw = subprocess.run([adapter, "--sweep-jsonl"], capture_output=True, check=True, timeout=10).stdout
    artifacts = [json.loads(line) for line in raw.splitlines()]
    assert artifacts, "expected real Rust traces"
    event_counts = Counter(f"{event['event']}:{event['outcome']}"
                           for artifact in artifacts for event in artifact["events"])
    batches = []
    singles = []
    with tempfile.TemporaryDirectory(prefix="dyno-lean-lifecycle-") as directory:
        path = Path(directory)
        full = path / "capture.jsonl"
        full.write_bytes(raw)
        separate = [path / f"{index}.json" for index in range(len(artifacts))]
        for name, line in zip(separate, raw.splitlines(keepends=True), strict=True):
            name.write_bytes(line)

        def run_batch():
            start = perf_counter()
            code, output = invoke([checker, "replay-batch", full])
            batches.append((perf_counter() - start) * 1000)
            assert code == 0
            return json.loads(output)

        def run_singles():
            start = perf_counter()
            results = [invoke([checker, "replay", artifact]) for artifact in separate]
            singles.append((perf_counter() - start) * 1000)
            assert all(code == 0 for code, _ in results)
            return [json.loads(output) for _, output in results]

        for repeat in range(5):
            if repeat % 2:
                single, batch = run_singles(), run_batch()
            else:
                batch, single = run_batch(), run_singles()
            assert [row["verdict"] for row in batch["details"]["results"]] == single

        changed = deepcopy(artifacts[-1])
        event = next(row for row in changed["events"] if row["event"] == "expireLocal"
                     and row["outcome"] == "no_change")
        event["outcome"] = "applied"
        truncated = deepcopy(artifacts[-1])
        truncated["events"].pop()
        partial = deepcopy(artifacts[-1])
        partial["capture"]["complete"] = False
        del partial["events"][-1]["bookingAfter"]
        controls = path / "controls.jsonl"
        write_jsonl(controls, [changed, truncated, partial])
        code, output = invoke([checker, "replay-batch", controls])
        verdicts = [item["verdict"] for item in json.loads(output)["details"]["results"]]
        assert code == 1 and [item["reason"] for item in verdicts] == [
            "expiry_snapshot_mismatch", "event_count_mismatch", "capture_incomplete",
        ]
    with args.output.open("x") as output:
        json.dump({"schemaVersion": 1, "capture": artifacts[0]["capture"], "rawSha256": hashlib.sha256(raw).hexdigest(),
                   "traceCount": len(artifacts), "eventsByOperationAndOutcome": dict(event_counts),
                   "eventsChecked": sum(event_counts.values()), "batchCounts": batch["details"]["counts"],
                   "negativeControls": verdicts, "batchWallMs": batches, "singleProcessPerTraceWallMs": singles,
                   "medianBatchMs": median(batches), "medianSingleProcessPerTraceMs": median(singles)},
                  output, sort_keys=True, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
