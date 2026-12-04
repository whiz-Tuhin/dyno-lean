"""Build and compare two Dynamo CPU implementations at a pinned upstream revision."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DYNAMO = ROOT / "vendor" / "dynamo"
ADAPTER = ROOT / "rust-adapter"
CHECKER = ROOT / ".lake" / "build" / "bin" / "dyno-lean"
PATCHES = ROOT / "experiments" / "patches"


@dataclass(frozen=True)
class Experiment:
    description: str
    default_patch: Path
    binary: str
    feature: str
    artifact_kind: str
    checker_command: str
    unit: str
    matrix: list[tuple[str, int]]


def output(*args: str | Path, cwd: Path = ROOT) -> str:
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build(experiment: Experiment, adapter: Path, target: Path) -> Path:
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--bin", experiment.binary,
         "--features", experiment.feature, "--manifest-path", adapter / "Cargo.toml", "--target-dir", target],
        cwd=ROOT, check=True,
    )
    return target / "release" / experiment.binary


def observe(experiment: Experiment, binary: Path, observations: Path) -> dict:
    corpus = json.loads(output(binary, "--observe"))
    artifact = {"schemaVersion": 1, "kind": experiment.artifact_kind, **corpus}
    observations.write_text(json.dumps(artifact, sort_keys=True, indent=2) + "\n")
    check = subprocess.run(
        [CHECKER, experiment.checker_command, observations], capture_output=True, text=True, check=False,
    )
    verdict = json.loads(check.stdout)
    if check.returncode != 0 or verdict["status"] != "accepted":
        raise RuntimeError(f"unexpected Lean verdict {verdict}")
    return verdict


def measure(binary: Path, shape: str, count: int, iterations: int) -> dict:
    result = json.loads(output(binary, "--bench", shape, str(count), str(iterations)))
    if result["iterations"] != iterations or result["elapsedNs"] <= 0:
        raise ValueError(f"invalid benchmark sample {result}")
    return result


def paired_interval(ratios: list[float], seed: int) -> list[float]:
    rng = random.Random(seed)
    medians = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(2000))
    return [medians[50], medians[1949]]


def compare(
    baseline: Path, candidate: Path, pairs: int, sample_ms: int, seed: int,
    shape: str, count: int, unit: str,
) -> dict:
    target_ns = sample_ms * 1_000_000
    iterations = 1024
    while True:
        pilot = measure(baseline, shape, count, iterations)
        if pilot["elapsedNs"] >= target_ns:
            break
        iterations = min(10_000_000, max(iterations * 2, int(iterations * target_ns / pilot["elapsedNs"])))
        if iterations == pilot["iterations"]:
            raise RuntimeError(f"could not reach the sample duration for {shape}/{count}")
    samples = []
    allocations = {}
    counts_allocations = "allocationsPerOperation" in pilot
    expected_checksum = pilot["checksum"]
    for index in range(pairs):
        order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        binaries = {"baseline": baseline, "candidate": candidate}
        times = {}
        for arm in order:
            sample = measure(binaries[arm], shape, count, iterations)
            if sample["checksum"] != expected_checksum:
                raise ValueError(f"benchmark checksum changed for {arm} in {shape}/{count}")
            if counts_allocations:
                observed = sample["allocationsPerOperation"]
                if type(observed) is not int or observed < 0:
                    raise ValueError(f"invalid allocation count for {arm} in {shape}/{count}")
                if allocations.setdefault(arm, observed) != observed:
                    raise ValueError(f"allocation count varied for {arm} in {shape}/{count}")
            times[arm] = sample["elapsedNs"] / iterations
        samples.append({"order": list(order), **times})
    ratios = [pair["candidate"] / pair["baseline"] for pair in samples]
    median = statistics.median(ratios)
    interval = paired_interval(ratios, seed)
    print(f"{shape:13} {count:4} {unit}  candidate/baseline {median:.3f} "
          f"(paired 95% interval {interval[0]:.3f}–{interval[1]:.3f})", flush=True)
    return {
        "shape": shape,
        unit: count,
        "iterationsPerSample": iterations,
        "checksum": expected_checksum,
        "medianBaselineNsPerOperation": statistics.median(pair["baseline"] for pair in samples),
        "medianCandidateNsPerOperation": statistics.median(pair["candidate"] for pair in samples),
        "medianPairedRatio": median,
        "pairedBootstrap95Interval": interval,
        "samplesNsPerOperation": samples,
        **({"allocationsPerOperation": allocations} if counts_allocations else {}),
    }


def cpu_provenance(cpu: int) -> dict:
    details = {"index": cpu, "architecture": platform.machine()}
    cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
    details["model"] = next((line.split(":", 1)[1].strip() for line in cpuinfo
                             if line.startswith("model name")), None)
    max_frequency = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq")
    if max_frequency.is_file():
        details["maxFrequencyKhz"] = int(max_frequency.read_text())
    return details


def run(experiment: Experiment, output_dir: Path, patch: Path, cpu: int, pairs: int, sample_ms: int, target: Path) -> None:
    if not CHECKER.is_file():
        raise FileNotFoundError("run lake build before the experiment")
    if output("git", "status", "--porcelain", cwd=DYNAMO):
        raise ValueError("the vendored Dynamo baseline must be clean")
    revision = output("git", "rev-parse", "HEAD", cwd=DYNAMO)
    pinned = output("git", "ls-files", "--stage", "vendor/dynamo").split()
    if len(pinned) < 3 or pinned[:3] != ["160000", revision, "0"]:
        raise ValueError("the vendored Dynamo checkout must match the repository pin")
    output_dir.mkdir(parents=True)
    report = {
        "schemaVersion": 1,
        "dynamoRevision": revision,
        "patchSha256": sha256(patch),
        "rustc": output("rustc", "-Vv"),
        "cargoLockSha256": sha256(ADAPTER / "Cargo.lock"),
        "benchmarkSourceSha256": sha256(ADAPTER / "src" / "bin" / f"{experiment.binary}.rs"),
        "runnerSha256": sha256(Path(__file__)),
        "checkerSha256": sha256(CHECKER),
        "cpu": cpu_provenance(cpu),
        "pairsPerCase": pairs,
        "baselineTargetSampleMs": sample_ms,
    }
    with tempfile.TemporaryDirectory(prefix="checkout-", dir=output_dir) as temporary:
        workspace = Path(temporary)
        candidate_source = workspace / "vendor" / "dynamo"
        candidate_adapter = workspace / "rust-adapter"
        subprocess.run(
            ["git", "worktree", "add", "--detach", candidate_source, revision],
            cwd=DYNAMO, check=True,
        )
        try:
            subprocess.run(["git", "apply", "--check", patch], cwd=candidate_source, check=True)
            subprocess.run(["git", "apply", patch], cwd=candidate_source, check=True)
            candidate_adapter.mkdir()
            for name in ("Cargo.toml", "Cargo.lock", "build.rs"):
                shutil.copy2(ADAPTER / name, candidate_adapter / name)
            shutil.copytree(ADAPTER / "src", candidate_adapter / "src")
            target.mkdir(parents=True, exist_ok=True)
            baseline = workspace / f"{experiment.binary}-baseline"
            candidate = workspace / f"{experiment.binary}-candidate"
            with (target / ".dyno-lean-paired-build.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                shutil.copy2(build(experiment, ADAPTER, target), baseline)
            shutil.copy2(build(experiment, candidate_adapter, workspace / "candidate-target"), candidate)
            observations = {arm: output_dir / f"{arm}.observations.json"
                            for arm in ("baseline", "candidate")}
            report["baselineLeanVerdict"] = observe(experiment, baseline, observations["baseline"])
            report["candidateLeanVerdict"] = observe(experiment, candidate, observations["candidate"])
            if observations["baseline"].read_bytes() != observations["candidate"].read_bytes():
                raise ValueError("baseline and candidate public observations differ")
            report["observationSha256"] = sha256(observations["baseline"])
            report["baselineBinarySha256"] = sha256(baseline)
            report["candidateBinarySha256"] = sha256(candidate)

            previous_affinity = os.sched_getaffinity(0)
            os.sched_setaffinity(0, {cpu})
            try:
                report["cases"] = [
                    compare(baseline, candidate, pairs, sample_ms, index, shape, count, experiment.unit)
                    for index, (shape, count) in enumerate(experiment.matrix)
                ]
            finally:
                os.sched_setaffinity(0, previous_affinity)
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", candidate_source],
                cwd=DYNAMO, check=True,
            )
    (output_dir / "results.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


def main(experiment: Experiment) -> None:
    parser = argparse.ArgumentParser(description=experiment.description)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch", type=Path, default=experiment.default_patch)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--sample-ms", type=int, default=50)
    parser.add_argument("--target-dir", type=Path, default=ADAPTER / "target")
    args = parser.parse_args()
    if args.cpu not in os.sched_getaffinity(0):
        parser.error("--cpu is outside the current affinity mask")
    if args.pairs < 2 or args.sample_ms < 1:
        parser.error("at least two pairs and a positive sample duration are required")
    run(experiment, args.output.resolve(), args.patch.resolve(), args.cpu, args.pairs, args.sample_ms,
        args.target_dir.resolve())
