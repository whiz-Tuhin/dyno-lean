"""Verify the sealed Rubin token experiment and publish content-free summaries."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import joined_native


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_start(root, gpus, plan, start):
    arm = root / f"start-{start}"
    if (arm.joinpath("gpu-uuids.txt").read_text().splitlines() != gpus
            or json.loads(arm.joinpath("probe_results.json").read_bytes())["versions"] != plan["runtimeVersions"]):
        raise ValueError("runtime versions or ordered GPU placement changed")
    worker = arm.joinpath("worker.log").read_text()
    frontend = arm.joinpath("frontend.log").read_text()
    if (set(re.findall(r"max_num_batched_tokens=(\d+)", worker)) != {"8192"}
            or set(re.findall(r"enable_prefix_caching=(True|False)", worker)) != {"False"}
            or "SpeculativeConfig(method='dspark', model='/model', num_spec_tokens=6)" not in worker):
        raise ValueError("worker did not attest the fixed budget, DSpark, and disabled prefix cache")
    trials = read_rows(arm / "trials.jsonl")
    native = read_rows(arm / "native.jsonl")
    if len(trials) != 4 or len(native) != 4:
        raise ValueError("expected one terminal EngineCore row for each of four planned offers")
    pid, = {row["enginePid"] for row in native}
    if (type(pid) is not int or pid <= 0 or f"(EngineCore pid={pid})" not in worker
            or len({row["engineRequestId"] for row in native}) != len(native)):
        raise ValueError("EngineCore process or physical request identities are invalid")
    rows = []
    for index, (trial, token_row, seed) in enumerate(zip(trials, native, plan["seedOrders"][start - 1], strict=True), 1):
        offer = f"rubin-output-{start}-{index}"
        if (trial["id"] != offer or trial["seed"] != seed or trial["promptSha256"] != plan["promptSha256"]
                or trial["promptTokens"] != plan["promptTokens"] or trial["completionTokens"] != 8
                or trial["finish"] != "length" or not re.fullmatch(r"[0-9a-f]{64}", trial["visibleSha256"])
                or not 0 < trial["firstTextNs"] <= trial["elapsedNs"]):
            raise ValueError("served offer diverged from the frozen request or terminal policy")
        engine_prefix = joined_native(frontend, worker, offer)
        if (not re.fullmatch(re.escape(engine_prefix) + r"(?:-[0-9a-f]{8})?", token_row["engineRequestId"])
                or token_row["schedulerSha256"] != plan["schedulerSha256"] or token_row["seed"] != seed
                or token_row["temperature"] != 0 or token_row["promptTokens"] != plan["promptTokens"]
                or token_row["maxTokens"] != 8 or token_row["finish"] != "length"
                or len(token_row["tokenIds"]) != 8 or any(type(token) is not int or token < 0 for token in token_row["tokenIds"])):
            raise ValueError("could not join the native eight-token completion and the sealed sampling policy")
        rows.append((trial, token_row["tokenIds"]))
    return pid, rows


def describe(captures):
    by_native = defaultdict(set)
    by_seed = {}
    output = {}
    for seed in (None, 42):
        selected = [(start, trial, tokens) for start, rows in enumerate(captures, 1)
                    for trial, tokens in rows if trial["seed"] == seed]
        differences = {"withinStart": [], "acrossStarts": []}
        for (left, _, lhs), (right, _, rhs) in combinations(selected, 2):
            position = next((index for index, pair in enumerate(zip(lhs, rhs, strict=True), 1) if pair[0] != pair[1]), None)
            differences["withinStart" if left == right else "acrossStarts"].append(position)
        for _, trial, tokens in selected:
            by_native[tuple(tokens)].add(trial["visibleSha256"])
        by_seed[seed] = {tuple(tokens) for _, _, tokens in selected}
        output["default" if seed is None else "seed42"] = {
            "uniqueNativeVectors": len(by_seed[seed]),
            "uniqueVisibleHashes": len({trial["visibleSha256"] for _, trial, _ in selected}),
            "firstNativeMismatchPosition": differences,
        }
    same_across_seeds = None
    first_cross_seed_difference = None
    if all(len(vectors) == 1 for vectors in by_seed.values()):
        default, seeded = (next(iter(by_seed[seed])) for seed in (None, 42))
        same_across_seeds = default == seeded
        first_cross_seed_difference = next((index for index, (left, right) in
                                            enumerate(zip(default, seeded, strict=True), 1) if left != right), None)
    return {"bySamplingSeed": output, "sameNativeDifferentVisible": any(len(values) != 1 for values in by_native.values()),
            "sameNativeAcrossSeeds": same_across_seeds, "firstCrossSeedDifference": first_cross_seed_difference}


def check_lean(captures, checker):
    observations = []
    for rows in captures:
        for trial, tokens in rows:
            observations.append({"ordinal": len(observations), "dispatchDelayNs": 0, "ttftNs": trial["firstTextNs"],
                                 "elapsedNs": trial["elapsedNs"], "completionTokens": len(tokens)})
    ledger = {"schemaVersion": 1, "kind": "fixed-offer-http", "requests": 8, "outputTokens": 8,
              "ttftSloNs": 480_000_000_000, "responseSloNs": 480_000_000_000, "observations": observations}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "ledger.json"
        path.write_text(json.dumps(ledger))
        process = subprocess.run([checker, "check-live-serving", path], text=True, capture_output=True, timeout=30)
    verdict = json.loads(process.stdout)
    if process.returncode or verdict["status"] != "accepted" or verdict["reward"] != 8:
        raise ValueError("Lean did not verify every output within the diagnostic timeout")
    return verdict | {"checkerSha256": digest(Path(checker))}


def result(stage, root, checker):
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", "inputs.sha256"], cwd=stage, check=True)
    if (digest(root / "inputs.sha256") != digest(stage / "inputs.sha256")
            or digest(root / "output-plan.json") != digest(stage / "runner/output-plan.json")):
        raise ValueError("job evidence does not match the sealed packet")
    plan = json.loads(root.joinpath("output-plan.json").read_bytes())
    with root.joinpath("gpus.csv").open() as stream:
        cards = list(csv.DictReader(stream, skipinitialspace=True))
    gpus = [row["uuid"] for row in cards]
    if (len(cards) != 4 or len(set(gpus)) != 4 or any(row["compute_cap"] != "10.7" or row["name"] not in
            {"NVIDIA VR NVL72", "NVIDIA Vera Rubin NVL72"} for row in cards)):
        raise ValueError("job did not attest one four-GPU Rubin tray")
    (first, traces_1), (second, traces_2) = [check_start(root, gpus, plan, start) for start in (1, 2)]
    if first == second:
        raise ValueError("both starts reported the same EngineCore process")
    captures = [traces_1, traces_2]
    capture_sha256 = {f"start-{start}/{name}": digest(root / f"start-{start}" / name)
                      for start in (1, 2) for name in
                      ("trials.jsonl", "native.jsonl", "worker.log", "frontend.log", "probe_results.json", "gpu-uuids.txt")}
    return {"schemaVersion": 1, "kind": "rubin-native-output-control-result", "job": root.name,
            "checkedOffers": 8, "performanceVerdict": "unscored", "inputManifestSha256": digest(root / "inputs.sha256"),
            "planSha256": digest(root / "output-plan.json"), "captureSha256": capture_sha256,
            "lean": check_lean(captures, checker), **describe(captures)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("job", type=Path)
    parser.add_argument("--lean", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(result(args.stage, args.job, args.lean.resolve()), indent=2, sort_keys=True))
