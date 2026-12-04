"""Build and compare the real Dynamo KV transfer constructor at one pinned revision."""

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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DYNAMO = ROOT / "vendor" / "dynamo"
ADAPTER = ROOT / "rust-adapter"
CHECKER = ROOT / ".lake" / "build" / "bin" / "dyno-lean"
DEFAULT_PATCH = ROOT / "experiments" / "patches" / "stream-kv-transfer-roots.patch"
BINARY = "transfer-summary"
SHAPES = ("roots", "roots-first", "mixed", "continuations")
MATRIX = [("roots", 1)] + [(shape, count) for shape in SHAPES for count in (8, 64, 256)]


def output(*args: str | Path, cwd: Path = ROOT) -> str:
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build(adapter: Path, target: Path) -> Path:
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--bin", BINARY,
         "--features", "transfer-bench", "--manifest-path", adapter / "Cargo.toml", "--target-dir", target],
        cwd=ROOT, check=True,
    )
    return target / "release" / BINARY


def observe(binary: Path, observations: Path) -> dict:
    corpus = json.loads(output(binary, "--observe"))
    artifact = {"schemaVersion": 1, "kind": "kv-transfer-source-choices", **corpus}
    observations.write_text(json.dumps(artifact, sort_keys=True, indent=2) + "\n")
    check = subprocess.run(
        [CHECKER, "check-transfer", observations], capture_output=True, text=True, check=False,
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
    shape: str, count: int,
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
    expected_checksum = pilot["checksum"]
    for index in range(pairs):
        order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        binaries = {"baseline": baseline, "candidate": candidate}
        times = {}
        for arm in order:
            sample = measure(binaries[arm], shape, count, iterations)
            if sample["checksum"] != expected_checksum:
                raise ValueError(f"benchmark choice checksum changed for {arm} in {shape}/{count}")
            times[arm] = sample["elapsedNs"] / iterations
        samples.append({"order": list(order), **times})
    ratios = [pair["candidate"] / pair["baseline"] for pair in samples]
    median = statistics.median(ratios)
    interval = paired_interval(ratios, seed)
    print(f"{shape:13} {count:3} sources  candidate/baseline {median:.3f} "
          f"(paired 95% interval {interval[0]:.3f}–{interval[1]:.3f})", flush=True)
    return {
        "shape": shape,
        "sources": count,
        "iterationsPerSample": iterations,
        "checksum": expected_checksum,
        "medianBaselineNsPerOperation": statistics.median(pair["baseline"] for pair in samples),
        "medianCandidateNsPerOperation": statistics.median(pair["candidate"] for pair in samples),
        "medianPairedRatio": median,
        "pairedBootstrap95Interval": interval,
        "samplesNsPerOperation": samples,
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


def run(output_dir: Path, patch: Path, cpu: int, pairs: int, sample_ms: int, target: Path) -> None:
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
        "benchmarkSourceSha256": sha256(ADAPTER / "src" / "bin" / f"{BINARY}.rs"),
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
            baseline = workspace / f"{BINARY}-baseline"
            candidate = workspace / f"{BINARY}-candidate"
            with (target / ".dyno-lean-transfer-build.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                shutil.copy2(build(ADAPTER, target), baseline)
                shutil.copy2(build(candidate_adapter, target), candidate)
            observations = {arm: output_dir / f"{arm}.observations.json"
                            for arm in ("baseline", "candidate")}
            report["baselineLeanVerdict"] = observe(baseline, observations["baseline"])
            report["candidateLeanVerdict"] = observe(candidate, observations["candidate"])
            if observations["baseline"].read_bytes() != observations["candidate"].read_bytes():
                raise ValueError("baseline and candidate public observations differ")
            report["observationSha256"] = sha256(observations["baseline"])
            report["baselineBinarySha256"] = sha256(baseline)
            report["candidateBinarySha256"] = sha256(candidate)

            previous_affinity = os.sched_getaffinity(0)
            os.sched_setaffinity(0, {cpu})
            try:
                report["cases"] = [
                    compare(baseline, candidate, pairs, sample_ms, index, shape, count)
                    for index, (shape, count) in enumerate(MATRIX)
                ]
            finally:
                os.sched_setaffinity(0, previous_affinity)
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", candidate_source],
                cwd=DYNAMO, check=True,
            )
    (output_dir / "results.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch", type=Path, default=DEFAULT_PATCH)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--sample-ms", type=int, default=50)
    parser.add_argument("--target-dir", type=Path, default=ADAPTER / "target")
    args = parser.parse_args()
    if args.cpu not in os.sched_getaffinity(0):
        parser.error("--cpu is outside the current affinity mask")
    if args.pairs < 2 or args.sample_ms < 1:
        parser.error("at least two pairs and a positive sample duration are required")
    run(args.output.resolve(), args.patch.resolve(), args.cpu, args.pairs, args.sample_ms,
        args.target_dir.resolve())


if __name__ == "__main__":
    main()
