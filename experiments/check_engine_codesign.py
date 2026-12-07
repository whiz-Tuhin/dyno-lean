"""Recheck archived Dynamo engine-budget replays as four matched conditions in Lean."""

import argparse
import json
import subprocess
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from experiments.engine_queue_budget import BACKENDS, microseconds


ARMS = {"baseline": (32, None), "routerOnly": (32, 0.35),
        "engineOnly": (96, None), "joint": (96, 0.35)}


def outcome(row):
    def timestamp(key):
        value = row[key]
        return None if value is None else microseconds(value)

    return {"id": row["uuid"], "arrivalUs": timestamp("arrival_time_ms"), "inputTokens": row["input_length"],
            "outputTokens": row["requested_output_length"], "status": row["terminal_status"],
            "emittedTokens": row["output_length"], "firstTokenUs": timestamp("first_token_ms"),
            "lastTokenUs": timestamp("last_token_ms"), "terminalUs": timestamp("terminal_time_ms")}


def run(source, output, checker):
    manifest_bytes = (source / "results.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    workload_bytes = (source / "workload.json").read_bytes()
    if (manifest["kind"] != "dynamo-native-cpu-engine-queue-replay" or
            sha256(workload_bytes) != manifest["workloadSha256"]):
        raise ValueError("replay workload does not match the archived manifest")
    original = json.loads(workload_bytes)
    cases = {(row["backendModel"], row["tokenBudget"], row["routerConfig"]["router_queue_threshold"]): row
             for row in manifest["cases"]}
    output.mkdir(parents=True, exist_ok=False)
    comparison = []
    for backend in BACKENDS:
        scope = output / backend
        scope.mkdir()
        factors = {}
        for arm, (budget, threshold) in ARMS.items():
            case = cases[backend, budget, threshold]
            factors[arm] = (sha256(json_bytes(case["routerConfig"])), sha256(json_bytes(case["engineArgs"])))
        workload = {**original, "kind": "codesign-workload", "responseUs": 100_000, "windowUs": 1_000_000,
                    "gpuCount": manifest["numAggregatedWorkers"], "routerBaseline": factors["baseline"][0],
                    "routerCandidate": factors["routerOnly"][0], "engineBaseline": factors["baseline"][1],
                    "engineCandidate": factors["engineOnly"][1]}
        expected = scope / "workload.json"
        expected.write_bytes(json_bytes(workload))
        samples = []
        size = len(cases[backend, *ARMS["baseline"]]["samples"])
        for repeat in range(1, size + 1):
            artifact = {"schemaVersion": 1, "kind": "codesign-observations"}
            counts = {}
            queued = {}
            for arm, (budget, threshold) in ARMS.items():
                capture = cases[backend, budget, threshold]["samples"][repeat - 1]
                raw = (source / f"{backend}-{budget}-{threshold}-{repeat}" / "native.jsonl").read_bytes()
                if sha256(raw) != capture["nativeRowsSha256"]:
                    raise ValueError(f"{backend} {arm} repeat {repeat} source trace changed")
                trace = [outcome(json.loads(line)) for line in raw.splitlines()]
                artifact[arm] = {"router": factors[arm][0], "engine": factors[arm][1],
                                 "outcomes": sorted(trace, key=lambda row: row["id"])}
                counts[arm] = capture["nativeSloQualified"]
                queued[arm] = capture["routedViaQueue"]
            observations = scope / f"observations-{repeat}.json"
            observations.write_bytes(json_bytes(artifact))
            result = subprocess.run([checker, "check-codesign", expected, observations], check=True,
                                    capture_output=True, text=True, timeout=10)
            verdict = json.loads(result.stdout)
            if (verdict["status"] != "accepted" or
                    {arm: row["qualified"] for arm, row in verdict["details"]["arms"].items()} != counts):
                raise ValueError(f"{backend} repeat {repeat} disagrees with archived native counts")
            samples.append({"repeat": repeat, "routedViaQueue": queued, "leanVerdict": verdict})
        comparison.append({"engineModel": backend, "samples": samples})
    (output / "results.json").write_bytes(json_bytes({
        "schemaVersion": 1, "kind": "codesign-cpu-replay", "arrivalIntervalMs": manifest["workload"]["arrival_interval_ms"],
        "sourceManifestSha256": sha256(manifest_bytes), "checkerSha256": sha256(checker.read_bytes()),
        "comparisons": comparison,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    run(args.source, args.output, args.checker.resolve(strict=True))
