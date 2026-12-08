"""Validate proposed Dynamo patches with the pinned CPU benchmark runners."""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

from . import compare_hashing, compare_transfer, paired_cpu


# Each benchmark exercises one controlled component and checks both outputs in Lean.
TRACKS = {
    "hashing": (compare_hashing.MATRIX, "tokens", "lib/router/kv-hashing/src/routing.rs"),
    "transfer": (compare_transfer.MATRIX, "sources", "lib/router/kv-hints/src/transfer.rs"),
}
PAIRS = 16
SAMPLE_MS = 50
TARGET_MAX_RATIO = 0.98
CONTROL_MAX_RATIO = 1.05


class RepeatedBenchmark(RuntimeError):
    def __init__(self, receipt: Path):
        self.receipt = receipt
        super().__init__(f"This candidate and measurement setup already have a paired benchmark in round {receipt.parent.name}.")


def benchmark_identity(proposal: dict, patch: Path, checkout: Path, allowed_file: str, cpu: int) -> str:
    upstream = checkout / "vendor/dynamo"
    with TemporaryDirectory(prefix="dyno-lean-index-") as directory:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(directory) / "index")}
        subprocess.run(["git", "read-tree", "HEAD"], cwd=upstream, env=env, check=True)
        subprocess.run(["git", "apply", "--cached", patch], cwd=upstream, env=env, check=True)
        candidate = subprocess.check_output(["git", "rev-parse", f":{allowed_file}"],
                                            cwd=upstream, env=env, text=True).strip()
    driver = paired_cpu.output(
        "git", "ls-tree", "HEAD", "--", "DynamoVerification", "DynamoVerification.lean", "Main.lean",
        "lakefile.toml", "lean-toolchain", "rust-toolchain.toml", "rust-adapter", "dynosim",
        "experiments/paired_cpu.py", f"experiments/compare_{proposal['track']}.py", cwd=checkout,
    )
    identity = {
        "dynamo": paired_cpu.output("git", "rev-parse", "HEAD", cwd=upstream),
        "candidateBlob": candidate, "driver": driver, "proposal": proposal,
        "pairs": PAIRS, "sampleMs": SAMPLE_MS, "host": os.uname().nodename,
        "cpu": paired_cpu.cpu_provenance(cpu), "rustc": paired_cpu.output("rustc", "-Vv", cwd=checkout),
        "rustFlags": [os.environ.get(name) for name in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")],
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def reject_repeated_benchmark(directory: Path, identity: str) -> None:
    for receipt in sorted(directory.parent.glob("*/optimization.json"), reverse=True):
        if receipt.parent == directory:
            continue
        try:
            result = json.loads(receipt.read_text())
        except (OSError, ValueError):
            continue
        if (isinstance(result, dict) and result.get("benchmarkIdentity") == identity
                and (receipt.parent / "benchmark/results.json").is_file()):
            raise RepeatedBenchmark(receipt)


def evaluate(report: dict, proposal: dict) -> dict:
    matrix, unit, _ = TRACKS[proposal["track"]]
    if not all(report[f"{arm}LeanVerdict"]["status"] == "accepted" for arm in ("baseline", "candidate")):
        raise ValueError("Both observation sets must pass the Lean check.")
    cases = {(row["shape"], row[unit]): row for row in report["cases"]}
    if len(cases) != len(report["cases"]) or set(cases) != set(matrix):
        raise ValueError("Benchmark did not return the full case matrix.")
    target = (proposal["shape"], proposal["size"])
    results = {}
    for index, case in enumerate(matrix):
        samples = cases[case]["samplesNsPerOperation"]
        if len(samples) != PAIRS:
            raise ValueError(f"Expected {PAIRS} pairs for {case}.")
        ratios = []
        for pair_index, sample in enumerate(samples):
            order = ["candidate", "baseline"] if pair_index % 2 else ["baseline", "candidate"]
            if sample["order"] != order:
                raise ValueError(f"Unexpected measurement order for {case}.")
            before, after = sample["baseline"], sample["candidate"]
            if not all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in (before, after)):
                raise ValueError(f"Invalid paired timings for {case}.")
            ratio = after / before
            if not math.isfinite(ratio):
                raise ValueError(f"Invalid ratio for {case}.")
            ratios.append(ratio)
        results[case] = (statistics.median(ratios), paired_cpu.paired_interval(ratios, index))
    median, interval = results[target]
    controls = {case: bounds for case, (_, bounds) in results.items() if case != target}
    regression = any(bounds[0] > CONTROL_MAX_RATIO for _, bounds in results.values())
    if regression:
        decision = "regression"
    elif interval[1] < TARGET_MAX_RATIO and all(bounds[1] <= CONTROL_MAX_RATIO for bounds in controls.values()):
        decision = "eligible"
    else:
        decision = "needs evidence"
    return {"decision": decision, "targetMedianRatio": median, "targetInterval": interval,
            "controls": [{"shape": shape, "size": size, "interval": bounds}
                         for (shape, size), bounds in controls.items()]}


def run(proposal: dict, patch: Path, checkout: Path, directory: Path) -> dict:
    matrix, unit, allowed_file = TRACKS[proposal["track"]]
    target = (proposal["shape"], proposal["size"])
    if target not in matrix:
        raise ValueError(f"Unknown {proposal['track']} benchmark case {target}.")
    if not patch.is_file() or patch.is_symlink():
        raise ValueError("Expected a candidate patch in the experiment output directory.")
    staged = directory / "candidate.patch"
    staged.write_bytes(patch.read_bytes())
    upstream = checkout / "vendor/dynamo"
    stats = paired_cpu.output("git", "apply", "--numstat", "-z", staged, cwd=upstream)
    fields = stats.removesuffix("\0").split("\t")
    if (len(fields) != 3 or not all(count.isdecimal() for count in fields[:2]) or fields[2] != allowed_file
            or paired_cpu.output("git", "apply", "--summary", staged, cwd=upstream)):
        raise ValueError(f"The proposal must be a text edit to {allowed_file}.")
    cpu = min(os.sched_getaffinity(0))
    identity = benchmark_identity(proposal, staged, checkout, allowed_file, cpu)
    reject_repeated_benchmark(directory, identity)

    benchmark = directory / "benchmark"
    env = {**os.environ, "CARGO_NET_OFFLINE": "true", "CARGO_BUILD_JOBS": "6"}
    with (directory / "benchmark.log").open("w") as log:
        command = ["lake", "build"]
        subprocess.run(command, cwd=checkout, env=env, stdout=log, stderr=log, check=True, timeout=240)
        command = [sys.executable, "-B", "-m", f"experiments.compare_{proposal['track']}",
                   "--output", benchmark, "--patch", staged, "--cpu", str(cpu),
                   "--pairs", str(PAIRS), "--sample-ms", str(SAMPLE_MS)]
        process = subprocess.Popen(command, cwd=checkout, env=env, stdout=log, stderr=log, start_new_session=True)
        try:
            if process.wait(timeout=1500) != 0:
                raise RuntimeError("Paired benchmark failed. See benchmark.log.")
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise RuntimeError("Paired benchmark exceeded its time limit. See benchmark.log.") from None
    report_path = benchmark / "results.json"
    report = json.loads(report_path.read_text())
    if report["patchSha256"] != paired_cpu.sha256(staged):
        raise ValueError("Benchmark receipt did not match the staged patch.")
    verdict = evaluate(report, proposal)
    return {**proposal, **verdict, "unit": unit, "patchSha256": report["patchSha256"], "benchmarkIdentity": identity,
            "report": str(report_path), "dynamoRevision": report["dynamoRevision"]}
