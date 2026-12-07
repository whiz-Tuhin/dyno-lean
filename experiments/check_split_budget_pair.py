"""Check the two counterbalanced one-node GB300 split budget experiments."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from dynosim.capture import json_bytes, sha256
from .live_engine_codesign import ARMS, SHA256, compare, load_plan, percentile


def read_outcomes(path: Path) -> list[dict]:
    rows = json.loads(path.read_bytes())["outcomes"]
    for row in rows:
        tokens = row["tokenIds"]
        digest = sha256(json_bytes(tokens)) if tokens else None
        if row["tokenSha256"] != digest or row["emittedTokens"] != len(tokens):
            raise ValueError(f"output IDs do not match capture digest for {row['id']}")
    return rows


def verify_reference(plan: dict, source: Path) -> None:
    original, digest = load_plan(source / "plan.json")
    capture = source / "candidate" / "routerOnly" / "capture.json"
    if (digest != plan["sourcePlanSha256"] or sha256(capture.read_bytes()) != plan["referenceCaptureSha256"]
            or json.loads(capture.read_bytes())["planSha256"] != digest
            or json.loads((source / "candidate" / "allocation.json").read_bytes())["coreSha256"] != plan["nativeCoreSha256"]):
        raise ValueError("the split reference differs from the sealed historical capture")
    source_offers = [(row["id"], row["arrivalUs"], row["prompt"], row["outputTokens"]) for row in original["requests"]]
    trial_offers = [(row["id"], row["arrivalUs"], row["prompt"], row["outputTokens"]) for row in plan["requests"]]
    tokens = {row["id"]: row["tokenSha256"] for row in read_outcomes(capture) if row["status"] == "completed"}
    if (source_offers != trial_offers or tokens != {row["id"]: row.get("expectedTokenSha256") for row in plan["requests"]}):
        raise ValueError("the plan changed the reference workload or split outputs")


def fixed_launch_settings(directory: Path) -> dict:
    allocation = json.loads((directory / "allocation.json").read_bytes())
    with (directory.parent / "gpus.csv").open() as inventory:
        gpus = sorted((gpu["name"], gpu["driver_version"]) for gpu in csv.DictReader(inventory, skipinitialspace=True))
    digests = [line.split()[0] for line in (directory.parent / "input-sha256.txt").read_text().splitlines()]
    if (len(gpus) != allocation["allocatedGpuCount"] or len(digests) != 3
            or any(not SHA256.fullmatch(digest) for digest in digests)):
        raise ValueError("the hardware or launch input receipt is incomplete")
    settings = {"allocation": {key: allocation[key] for key in (
        "modelConfigSha256", "gpuNames", "cudaVisibleDevices", "usedGpuCount", "allocatedGpuCount", "vllm",
    )}, "gpuInventory": gpus, "sealedInputs": dict(zip(("image", "frontendWheel", "runtimeWheel"), digests, strict=True))}
    return settings


def fixed_arm_settings(path: Path) -> dict:
    runtime = json.loads(path.read_bytes())
    commands = runtime["workerArgvByRole"]
    if commands.keys() != runtime["roleBudgets"].keys():
        raise ValueError("both worker launch commands are required")
    for role, command in commands.items():
        position = command.index("--max-num-batched-tokens") + 1
        if int(command[position]) != runtime["roleBudgets"][role]:
            raise ValueError(f"worker argv disagrees with its advertised budget for {role}")
        command[position] = "<budget>"
    frontend = runtime["frontendArgv"]
    for key in ("--http-port", "--dump-config-to"):
        frontend[frontend.index(key) + 1] = "<ephemeral>"
    blocks = {card["card_json"]["worker_type"]: card["card_json"]["runtime_config"]["total_kv_blocks"]
              for card in runtime["modelDeploymentCards"]}
    return {"workerArgvByRole": commands, "frontendArgv": frontend, "kvBlocksByRole": blocks,
            "warmupRequests": runtime["warmupRequests"]}


def check_pair(root: Path, output: Path, checker: Path, source: Path) -> dict:
    directions = ("forward", "reverse")
    plans = {direction: load_plan(root / direction / "plan.json") for direction in directions}
    forward, reverse = (plans[direction][0] for direction in directions)
    unchanged = {key: value for key, value in forward.items() if key != "armOrder"}
    if (unchanged != {key: value for key, value in reverse.items() if key != "armOrder"}
            or forward["armOrder"] != reverse["armOrder"][::-1]
            or not forward.get("splitRoleBudgets") or "nativeCoreSha256" not in forward
            or not forward.get("captureTokenIds")):
        raise ValueError("expected identical sealed role-budget plans in opposite orders")
    offers = len(forward["requests"])
    verify_reference(forward, source)
    minimum_gain = (offers + 19) // 20
    runs = {}
    expected_launch, expected_arm = None, None
    for direction in directions:
        directory = root / direction / "arms"
        launch = fixed_launch_settings(directory)
        if expected_launch is not None and launch != expected_launch:
            raise ValueError("image, wheels, model or GPU configuration changed between allocations")
        expected_launch = launch
        plan, plan_digest = plans[direction]
        args = SimpleNamespace(captures=[directory / arm / "capture.json" for arm in ARMS],
                               output=output / direction, checker=checker)
        result = compare(args, plan, plan_digest, directory / "launch-receipt.json")
        if not result["qualityReferenceComplete"]:
            raise ValueError("the split budget trials require a reference token digest for every offer")
        hardware = result["gb300"]
        arms = {}
        for arm, score in result["arms"].items():
            runtime = hardware["arms"][arm]
            arm_settings = fixed_arm_settings(directory / arm / "runtime.json")
            if expected_arm is not None and arm_settings != expected_arm:
                raise ValueError("worker/frontend settings, KV capacity or warmup changed between arms")
            expected_arm = arm_settings
            rows = read_outcomes(directory / arm / "capture.json")
            dispatch_ttft = [(row["firstTokenUs"] - row["arrivalUs"] - row["dispatchDelayUs"]) * 1000
                             for row in rows if row["status"] == "completed"]
            workers = {worker["role"]: worker for worker in runtime["handoffCounters"]}
            decode = workers["decode"]
            arms[arm] = {
                "budgets": runtime["roleBudgets"], **{key: score[key] for key in (
                    "completed", "qualified", "qualityMismatches", "ttftMs", "meanItlMs", "dispatchDelayMs",
                    "qualityValidatedGoodputPerGpuSecond",
                )},
                "dispatchToFirstTokenP95Ms": percentile(dispatch_ttft, .95) if dispatch_ttft else None,
                "decodeQueueMeanMs": 1e3 * decode["queueSeconds"] / decode["queueObservations"]
                if decode.get("queueObservations") else None,
                "nixlTransfers": decode["transfers"],
                "iterationTokensByRole": {role: {key: worker.get(key) for key in (
                    "engineIterations", "engineIterationTokens", "iterationsLe16", "iterationsLe512", "iterationsLe1024",
                )} for role, worker in workers.items()},
            }
        before, after = arms["baseline"], arms["engineOnly"]
        qualified_gain = after["qualified"] - before["qualified"]
        passed = (before["budgets"]["prefill"] == after["budgets"]["prefill"]
                  and after["budgets"]["decode"] > before["budgets"]["decode"]
                  and before["completed"] == after["completed"] == offers
                  and before["qualityMismatches"] == after["qualityMismatches"] == 0
                  and max(before["dispatchDelayMs"]["p95"], after["dispatchDelayMs"]["p95"]) <= 1
                  and qualified_gain >= minimum_gain
                  and before["ttftMs"]["p95"] - after["ttftMs"]["p95"] >= 5
                  and after["meanItlMs"]["p95"] - before["meanItlMs"]["p95"] <= 1)
        runs[direction] = {
            "slurmJobId": hardware["slurmJobId"], "order": hardware["order"],
            "planSha256": plan_digest, "launchSha256": hardware["launchSha256"],
            "checkerSha256": result["checkerSha256"], "captureSha256": result["captureSha256"],
            "leanVerdict": result["leanVerdict"]["status"], "engineVersion": hardware["engineVersion"],
            "decodeOnlyQualifiedGain": qualified_gain, "decodeOnlyGatePassed": passed,
            "prefillOnlyQualifiedGain": arms["routerOnly"]["qualified"] - before["qualified"],
            "decodeQualifiedGainAtHigherPrefill": arms["joint"]["qualified"] - arms["routerOnly"]["qualified"],
            "arms": arms,
        }
    if (any(not str(run["slurmJobId"]).isdigit() for run in runs.values())
            or runs["forward"]["slurmJobId"] == runs["reverse"]["slurmJobId"]
            or runs["forward"]["engineVersion"] != runs["reverse"]["engineVersion"]):
        raise ValueError("expected two distinct allocations with the same engine version")
    receipt = {"schemaVersion": 1, "kind": "gb300-split-budget-pair", "offersPerArm": offers,
               "referenceCaptureSha256": forward["referenceCaptureSha256"],
               "fixedLaunch": expected_launch, "fixedKvBlocksByRole": expected_arm["kvBlocksByRole"],
               "nativeCoreSha256": forward["nativeCoreSha256"], "minimumQualifiedGain": minimum_gain,
               "decodeOnlyGatePassed": all(run["decodeOnlyGatePassed"] for run in runs.values()), "runs": runs}
    (output / "results.json").write_bytes(json_bytes(receipt))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    parser.add_argument("--source", type=Path, required=True, help="archived 4082183 capture bundle")
    args = parser.parse_args()
    receipt = check_pair(args.directory, args.output, args.checker.resolve(strict=True), args.source)
    print(receipt["decodeOnlyGatePassed"])


if __name__ == "__main__":
    main()
