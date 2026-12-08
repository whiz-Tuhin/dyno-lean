"""Check complete TRT-LLM loaded replay evidence and classify the matched comparison."""

import argparse
from datetime import datetime, UTC
import json
from math import ceil
import re
from pathlib import Path
import subprocess

from dynosim.capture import json_bytes, sha256
from experiments.live_engine_codesign import offer_fields
from experiments.ops.trtllm_smoke.reference import valid_tokens

STAGE = Path(__file__).resolve().parent
PLAN = STAGE / "plan.json"


def p95(samples):
    return sorted(samples)[ceil(.95 * len(samples)) - 1] if samples else None


def verify_iterations(path, capture, plan) -> dict:
    half_second = plan["policy"]["engagementGuardUs"] * 1000
    utc = capture["offeredUtcNs"]
    elapsed = plan["windowUs"] * 1000
    loaded_begin = utc + half_second
    loaded_end = utc + elapsed - half_second
    mode = capture["expectedMode"]
    active = queued = missing = 0
    modes = set()
    seen = set()
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        epoch = datetime.strptime(row["timestamp"], "%m-%d-%Y %H:%M:%S.%f").replace(tzinfo=UTC)
        event = (int(epoch.timestamp()) * 1_000_000 + epoch.microsecond) * 1000
        if not loaded_begin <= event < loaded_end:
            continue
        count, backlog = row.get("numCtxTokens"), row.get("numQueuedContextRequests")
        if (type(count) is not int or count < 0 or type(backlog) is not int or backlog < 0
                or type(row.get("iter")) is not int or row.get("schedulerMode") not in ("overlap", "non_overlap")):
            missing += 1
            continue
        if row["iter"] in seen:
            raise ValueError("duplicate native rank-0 prefill iteration")
        seen.add(row["iter"])
        if count > 0:
            active += 1
            queued += backlog > 0
            modes.add(row["schedulerMode"])
    wall_delta = capture["finishedUtcNs"] - utc
    monotonic_delta = capture["finishedMonotonicNs"] - capture["offeredMonotonicNs"]
    clock_ok = abs(wall_delta - monotonic_delta) < half_second
    policy = plan["policy"]
    return {"prefillIterations": active, "queuedPrefillIterations": queued, "rowsWithUnknownSchema": missing,
            "seenModes": sorted(modes), "modeMatched": modes == {mode}, "clockBridgePassed": clock_ok,
            "engaged": (clock_ok and missing == 0 and modes == {mode}
                        and active >= policy["minimumPrefillIterations"]
                        and (mode != "non_overlap" or queued >= policy["minimumQueuedPrefillIterations"]))}


def verify_requests(capture, plan, directory, checker, expected) -> dict:
    rows = capture["outcomes"]
    if len(rows) != len(plan["requests"]):
        raise ValueError("capture omitted one or more offers")
    completed = []
    slos = []
    dispatch = []
    exact = {}
    mismatches = 0
    for row, offer in zip(rows, plan["requests"], strict=True):
        fields = offer_fields(offer)
        if any(row[key] != value for key, value in fields.items()):
            raise ValueError(f"offer ordering or timing drift for {offer['id']}")
        arrival, delay, terminal = (row[key] for key in ("arrivalUs", "dispatchDelayUs", "terminalUs"))
        tokens = row["tokenIds"]
        first, last = row["firstTokenUs"], row["lastTokenUs"]
        if (not isinstance(tokens, list) or not valid_tokens(tokens, row["emittedTokens"])
                or len(tokens) > offer["outputTokens"] or type(delay) is not int or delay < 0
                or type(terminal) is not int or not arrival + delay <= terminal <= plan["windowUs"]
                or bool(tokens) != (first is not None and last is not None)
                or (bool(tokens) and not arrival + delay <= first <= last <= terminal)):
            raise ValueError(f"invalid observed time or tokens for {offer['id']}")
        digest = sha256(json_bytes(tokens)) if tokens else None
        if row["tokenSha256"] != digest:
            raise ValueError(f"recorded hash failed for {offer['id']}")
        dispatch.append(delay)
        if row["status"] in ("failed", "timeout"):
            continue
        if row["status"] != "completed" or len(tokens) != offer["outputTokens"]:
            raise ValueError(f"invalid terminal state for {offer['id']}")
        completed.append({**fields, "firstTokenUs": first, "lastTokenUs": last, "terminalUs": terminal})
        ttft = first - arrival
        itl = (last - first) / (len(tokens) - 1)
        within_ttft_itl = (ttft <= plan["ttftUs"] and last - first <= plan["meanItlUs"] * (len(tokens) - 1))
        slos.append(within_ttft_itl)
        if digest != offer["expectedTokenSha256"]:
            mismatches += 1
        else:
            exact[offer["id"]] = {"ttftUs": ttft, "meanItlUs": itl,
                                 "sloPassed": within_ttft_itl and terminal - arrival <= plan["responseUs"]}
    ledger = directory / ("lean-" + capture["phase"] + ".json")
    ledger.write_bytes(json_bytes({"schemaVersion": 1, "kind": "engine-replay-completions", "requests": completed}))
    checked = subprocess.run([checker, "check-engine-replay", expected, ledger],
                             capture_output=True, text=True, timeout=15)
    verdict = json.loads(checked.stdout)
    if (checked.returncode or verdict["status"] != "accepted"
            or verdict["details"] != {"offered": len(rows), "completed": len(completed), "qualifying": sum(slos)}):
        raise ValueError(f"Lean and capture ledger disagree: {verdict}")
    return {"completed": len(completed), "completionTokenMismatches": mismatches,
            "exactSloQualified": sum(row["sloPassed"] for row in exact.values()),
            "dispatchP95Us": p95(dispatch), "exactTimings": exact, "leanVerdict": verdict}


def classify(phases, plan) -> dict:
    policy = plan["policy"]
    common = set.intersection(*(set(phase["exactTimings"]) for phase in phases.values()))
    for phase in phases.values():
        subset = [phase["exactTimings"][name] for name in common]
        phase["matchedTtftP95Us"] = p95([item["ttftUs"] for item in subset])
        phase["matchedMeanItlP95Us"] = p95([item["meanItlUs"] for item in subset])
    pairs = []
    for a, b in (("A1", "B1"), ("A2", "B2")):
        stock, trial = phases[a], phases[b]
        pairs.append({"off": a, "on": b, "exactSloGain": trial["exactSloQualified"] - stock["exactSloQualified"],
                      "dispatchP95AbsoluteChangeUs": abs(trial["dispatchP95Us"] - stock["dispatchP95Us"]),
                      "matchedMeanItlP95ChangeUs": (trial["matchedMeanItlP95Us"] - stock["matchedMeanItlP95Us"]
                                                   if common else None)})
    baseline_variation = abs(phases["A1"]["exactSloQualified"] - phases["A2"]["exactSloQualified"])
    threshold = policy["minimumExactSloGain"]
    if any(phase["completionTokenMismatches"] for phase in phases.values()):
        status = "quality-regression"
    elif not all(phase["engagement"]["engaged"] for phase in phases.values()):
        status = "unengaged-or-missing-native-evidence"
    elif (not common or any(phase["dispatchP95Us"] > policy["maximumDispatchP95Us"] for phase in phases.values())
          or any(pair["dispatchP95AbsoluteChangeUs"] > policy["maximumPairedDispatchP95JitterUs"] for pair in pairs)
          or baseline_variation >= threshold):
        status = "inconclusive-repeat-or-client-variance"
    elif any(pair["matchedMeanItlP95ChangeUs"] > policy["maximumItlP95RegressionUs"] for pair in pairs):
        status = "regressed-itl"
    elif all(pair["exactSloGain"] >= threshold for pair in pairs):
        status = "candidate"
    elif all(pair["exactSloGain"] <= -threshold for pair in pairs):
        status = "regressed-slo"
    elif all(abs(pair["exactSloGain"]) < threshold for pair in pairs):
        status = "engaged-null-at-screening-threshold"
    else:
        status = "inconclusive-order-effects"
    return {"status": status, "sameRequestExactCompletions": len(common),
            "baselineExactSloSpread": baseline_variation, "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checker", type=Path, default=STAGE.parents[1] / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    digest = sha256(raw)
    launch = json.loads((args.output / "launch.json").read_bytes())
    if (launch.get("schemaVersion") != 1 or launch.get("kind") != "gb300-trtllm-prefill-overlap-launch"
            or launch["planSha256"] != digest or launch["modeOrder"] != plan["modeOrder"]
            or launch["phases"].keys() != set(plan["modeOrder"])
            or launch["containerImage"] != plan["containerImage"] or not launch["node"] or not launch["slurmJobId"]
            or launch["modelConfigSha256"] != plan["modelConfigSha256"]
            or launch["stageManifestSha256"] != sha256((STAGE / "inputs.sha256").read_bytes())
            or len(launch["gpuInventory"]) != plan["allocatedGpuCount"]
            or any("GB300" not in row for row in launch["gpuInventory"])
            or len({row.split(",")[1].strip() for row in launch["gpuInventory"]}) != plan["allocatedGpuCount"]):
        raise ValueError("launch receipt drifted from the plan or one-node GB300 identity")
    expected = args.output / "lean-expected.json"
    expected.write_bytes(json_bytes({"schemaVersion": 1, "kind": "engine-replay-workload",
                                     "ttftUs": plan["ttftUs"], "meanItlUs": plan["meanItlUs"],
                                     "requests": [offer_fields(row) for row in plan["requests"]]}))
    phases = {}
    previous_end = 0
    runtime = None
    file_names = {"capture.json", "metrics-source.json", "native-prefill-iterations.jsonl",
                  "frontend.log", "prefill.log", "decode.log"}
    for phase in plan["modeOrder"]:
        directory = args.output / phase
        files = launch["phases"][phase]
        if files.keys() != file_names or any(sha256((directory / name).read_bytes()) != sig for name, sig in files.items()):
            raise ValueError(f"phase files changed in {phase}")
        capture = json.loads((directory / "capture.json").read_bytes())
        source = (directory / "metrics-source.json").read_bytes()
        runtime = source if runtime is None else runtime
        package = json.loads(source)
        role_ids = capture["workerInstanceIds"]
        name = "prefill-off.yaml" if phase[0] == "A" else "prefill-on.yaml"
        if (source != runtime or package["tensorrtLlmVersion"] != plan["tensorrtLlmVersion"]
                or not package["dynamoVersion"]
                or set(package["sourcesSha256"]) != {"publisher.py", "py_executor.py", "collector.py"}
                or any(not re.fullmatch(r"[0-9a-f]{64}", sha) for sha in package["sourcesSha256"].values())
                or capture.get("schemaVersion") != 1
                or capture.get("kind") != "gb300-trtllm-prefill-overlap-capture"
                or capture["planSha256"] != digest or capture["phase"] != phase
                or role_ids.keys() != {"prefill", "decode"} or len(set(role_ids.values())) != 2
                or any(type(i) is not int or i <= 0 for i in role_ids.values())
                or capture["expectedMode"] != plan["modes"][phase[0]]
                or capture["prefillConfigSha256"] != plan["configSha256"][name]
                or capture["decodeConfigSha256"] != plan["configSha256"]["decode.yaml"]
                or capture["advertisedBudgets"] != {"prefill": 1024, "decode": 1024}
                or not previous_end < capture["startMonotonicNs"] < capture["offeredMonotonicNs"]
                < capture["nominalEndMonotonicNs"] <= capture["finishedMonotonicNs"] < capture["stopMonotonicNs"]
                or capture["nominalEndMonotonicNs"] - capture["offeredMonotonicNs"] != plan["windowUs"] * 1000
                or any(capture["route"][f"{role}_worker_id"] != ident
                       for role, ident in capture["workerInstanceIds"].items())):
            raise ValueError(f"runtime or chronology changed in {phase}")
        previous_end = capture["stopMonotonicNs"]
        metrics = verify_requests(capture, plan, args.output, args.checker, expected)
        metrics["engagement"] = verify_iterations(directory / "native-prefill-iterations.jsonl", capture, plan)
        phases[phase] = metrics
    result = classify(phases, plan)
    for phase in phases.values():
        del phase["exactTimings"]
    result.update(phases=phases, usedGpuCount=plan["gpuCount"], allocatedGpuCount=plan["allocatedGpuCount"],
                  slurmJobId=launch["slurmJobId"], windowUs=plan["windowUs"], planSha256=digest)
    (args.output / "checked.json").write_bytes(json_bytes(result))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
