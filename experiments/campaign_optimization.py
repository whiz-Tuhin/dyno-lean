"""Validate proposed Dynamo patches with the pinned CPU benchmark runners."""

from __future__ import annotations

import json
import math
import os
import signal
import statistics
import subprocess
import sys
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

    benchmark = directory / "benchmark"
    env = {**os.environ, "CARGO_NET_OFFLINE": "true", "CARGO_BUILD_JOBS": "6"}
    with (directory / "benchmark.log").open("w") as log:
        command = ["lake", "build"]
        subprocess.run(command, cwd=checkout, env=env, stdout=log, stderr=log, check=True, timeout=240)
        command = [sys.executable, "-B", "-m", f"experiments.compare_{proposal['track']}",
                   "--output", benchmark, "--patch", staged, "--pairs", str(PAIRS), "--sample-ms", str(SAMPLE_MS)]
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
    return {**proposal, **verdict, "unit": unit, "patchSha256": report["patchSha256"],
            "report": str(report_path), "dynamoRevision": report["dynamoRevision"]}
