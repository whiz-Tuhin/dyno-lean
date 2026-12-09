"""Verify native output parity, issued work and resulting worker-output evidence."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from histogram import histogram, interval
from step_verify import check_ledger, joined_native


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def check_worker_outputs(ledger, expected_digest):
    if ledger["loadedIssueAuditSha256"] != expected_digest or ledger["unfinishedIssuedSteps"] != 0:
        raise ValueError("unmatched worker audit source or unfinished issued work")
    positive = {row[0]: row for row in ledger["steps"][ledger["begin"]["seq"]:] if row[4] > 0}
    observations = ledger["workerReturns"]
    if len(observations) != len(positive) or {row[0] for row in observations} != positive.keys():
        raise ValueError("positive issued steps did not each yield exactly one worker output")
    if any(not positive[seq][1] <= stamp <= ledger["end"]["clockNs"]
           or sorted(items) != sorted(positive[seq][-1]) for seq, stamp, items in observations):
        raise ValueError("worker output timestamp or issued token counts differ from the work it consumed")
    return len(observations)


def histogram_sum(path, labels):
    values = []
    for line in path.read_text().splitlines():
        match = re.fullmatch(r'vllm:iteration_tokens_total_sum\{([^}]+)\}\s+(\S+)', line)
        if match and dict(re.findall(r'(\w+)="([^"]*)"', match[1])) == labels:
            value = float(match[2])
            if not value.is_integer() or value < 0:
                raise ValueError("invalid histogram token sum")
            values.append(int(value))
    only, = values
    return only


def check_arm(root, mode, plan, gpus):
    arm = root / mode
    worker = (arm / "worker.log").read_text()
    frontend = (arm / "frontend.log").read_text()
    imports = read(arm / "imports.json")
    scheduler_sha = plan["schedulerSha256"][mode]
    budget = plan.get("armBudgets", {}).get(mode, plan["budget"])
    expected = {**plan["imageSources"], "core/sched/scheduler.py": scheduler_sha}
    if ((arm / "gpu-uuids.txt").read_text().splitlines() != gpus or imports != expected
            or read(arm / "probe_results.json")["versions"] != plan["runtimeVersions"]
            or set(re.findall(r"max_num_batched_tokens=(\d+)", worker)) != {str(budget)}
            or set(re.findall(r"enable_prefix_caching=(True|False)", worker)) != {"False"}
            or "tensor_parallel_size=4" not in worker
            or "SpeculativeConfig(method='dspark', model='/model', num_spec_tokens=6)" not in worker):
        raise ValueError("unmatched worker, physical tray, source, or runtime settings")
    offer = read(arm / "offer.json")
    if (offer["id"] != f"rubin-fixed-seed-{mode}" or offer["seed"] != plan["seed"]
            or offer["promptSha256"] != plan["promptSha256"] or offer["promptTokens"] != plan["promptTokens"]
            or offer["completionTokens"] != plan["outputTokens"] or offer["finish"] != "length"
            or not 0 < offer["firstTextNs"] <= offer["elapsedNs"] <= offer["finishNs"] - offer["startNs"]
            or offer["elapsedNs"] > 480_000_000_000):
        raise ValueError("the checked HTTP offer differs from the sealed seed-42 request")
    engine_prefix = joined_native(frontend, worker, offer["id"])
    native_row, = [json.loads(line) for line in (arm / "native.jsonl").read_bytes().splitlines()]
    engine = native_row["engineRequestId"]
    pid = native_row["enginePid"]
    tokens = native_row["tokenIds"]
    if (not re.fullmatch(re.escape(engine_prefix) + r"(?:-[0-9a-f]{8})?", engine)
            or type(pid) is not int or pid <= 0 or f"(EngineCore pid={pid})" not in worker
            or native_row["schedulerSha256"] != scheduler_sha or native_row["seed"] != plan["seed"]
            or native_row["temperature"] != 0 or native_row["promptTokens"] != plan["promptTokens"]
            or native_row["maxTokens"] != plan["outputTokens"] or native_row["finish"] != "length"
            or len(tokens) != plan["outputTokens"] or any(type(t) is not int or t < 0 for t in tokens)):
        raise ValueError("native completion does not match the actual request, model, and sealed sampling policy")
    token_hash = sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
    before_path, after_path = arm / "before.prom", arm / "after.prom"
    before, after = histogram(before_path), histogram(after_path)
    metrics = interval(before, after)
    token_sum = histogram_sum(after_path, before[0]) - histogram_sum(before_path, before[0])
    if token_sum < 0:
        raise ValueError("histogram token sum reset while the offer was running")
    result = {"mode": mode, "enginePid": pid, "nativeTokenSha256": token_hash,
              "nativeReferenceMatches": token_hash == plan["reference"]["nativeTokenSha256"],
              "elapsedMs": offer["elapsedNs"] / 1_000_000, "firstTextMs": offer["firstTextNs"] / 1_000_000,
              "histogramSamples": metrics["steps"], "histogramSamplesAbove8192": metrics["stepsAbove8192"],
              "histogramTokens": token_sum}
    files = ["worker.log", "frontend.log", "imports.json", "gpu-uuids.txt", "probe_results.json", "offer.json",
             "native.jsonl", "before.prom", "after.prom"]
    if mode == "on" or mode in plan.get("armBudgets", {}):
        ledger = read(arm / "schedule.json")
        details = check_ledger(ledger, offer, engine_prefix, budget,
                               {"schedule": scheduler_sha, "observer": plan["observerSha256"]})
        if details.pop("engineRequestId") != engine or ledger["pid"] != pid:
            raise ValueError("issued work and native output came from different engine attempts")
        details.pop("nativeRequestId")
        returned = check_worker_outputs(ledger, plan["issueAuditSha256"])
        result.update(scheduler=details, workerOutputSteps=returned,
                      histogramMatchesPositiveReturns=metrics["steps"] == returned,
                      histogramSumMatchesIssued=token_sum == details["issuedTokens"])
        files.append("schedule.json")
    result["captureSha256"] = {name: digest(arm / name) for name in files}
    write(arm / "checked.json", result)
    return result


def budget_crossover(arms):
    before, candidate, after = (arms[mode] for mode in ("control-before", "candidate", "control-after"))
    counts = {mode: arm["workerOutputSteps"] for mode, arm in arms.items()}
    if len({arm["enginePid"] for arm in arms.values()}) != len(arms):
        raise ValueError("budget variants did not use independent cold EngineCore processes")
    parity = all(arm["nativeReferenceMatches"] for arm in arms.values())
    caps = all(not arm["scheduler"]["stepsAboveNativeCap"]
               and not arm["scheduler"]["stepsAboveConfiguredBatchTokens"] for arm in arms.values())
    engaged = candidate["scheduler"]["maxIssued"] > 8192
    first_text = [before["firstTextMs"], after["firstTextMs"]]
    control_drift = abs(first_text[1] - first_text[0])
    minimum_improvement = min(first_text) - candidate["firstTextMs"]
    return {
        "kind": "rubin-fixed-seed-budget-crossover-result",
        "measurementScope": "one-isolated-prompt-on-one-rubin-tray",
        "performanceVerdict": "unscored",
        "status": "checked_diagnostic" if parity and caps and engaged else "inconclusive",
        "exactReferenceParity": parity,
        "nativeCapsClear": caps,
        "candidateEngaged": engaged,
        "workerOutputSteps": counts,
        "firstTextControlDriftMs": control_drift,
        "firstTextMinimumImprovementMs": minimum_improvement,
        "firstTextGainBeyondControlDrift": parity and caps and engaged and minimum_improvement > control_drift,
    }


def check(stage, root, mode):
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", "inputs.sha256"], cwd=stage, check=True)
    if (digest(root / "inputs.sha256") != digest(stage / "inputs.sha256")
            or digest(root / "diagnostic.json") != digest(stage / "runner/diagnostic.json")):
        raise ValueError("job and locally sealed stage differ")
    plan = read(root / "diagnostic.json")
    with (root / "gpus.csv").open() as stream:
        gpus = list(csv.DictReader(stream, skipinitialspace=True))
    ids = [row["uuid"] for row in gpus]
    if (len(ids) != 4 or len(set(ids)) != 4 or any(row["compute_cap"] != "10.7"
            or row["name"] not in {"NVIDIA VR NVL72", "NVIDIA Vera Rubin NVL72"} for row in gpus)):
        raise ValueError("expected the same four actual Rubin GPUs")
    if mode not in plan["order"]:
        raise ValueError("arm does not appear in the sealed schedule")
    if "armBudgets" in plan:
        if mode != plan["order"][-1]:
            return check_arm(root, mode, plan, ids)
        arms = {arm: check_arm(root, arm, plan, ids) for arm in plan["order"]}
        result = {"schemaVersion": 1, **budget_crossover(arms), "arms": arms,
                  "planSha256": digest(root / "diagnostic.json"),
                  "inputManifestSha256": digest(root / "inputs.sha256")}
        write(root / "checked.json", result)
        return result
    if mode == "off":
        return check_arm(root, "off", plan, ids)
    off = check_arm(root, "off", plan, ids)
    on = check_arm(root, "on", plan, ids)
    if off["enginePid"] == on["enginePid"]:
        raise ValueError("tap-off and tap-on did not use independent cold EngineCore processes")
    caps_clear = on["scheduler"]["stepsAboveNativeCap"] == 0
    parity = off["nativeReferenceMatches"] and on["nativeReferenceMatches"]
    result = {"schemaVersion": 1, "kind": "rubin-fixed-seed-issued-step-result", "performanceVerdict": "unscored",
              "status": "checked_diagnostic" if parity and caps_clear else "inconclusive",
              "exactReferenceParity": parity, "nativeCapsClear": caps_clear,
              "histogramMatchesPositiveReturns": on["histogramMatchesPositiveReturns"],
              "planSha256": digest(root / "diagnostic.json"),
              "inputManifestSha256": digest(root / "inputs.sha256"), "arms": {"off": off, "on": on}}
    write(root / "checked.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode")
    args = parser.parse_args()
    print(json.dumps(check(args.stage, args.root, args.mode), sort_keys=True))
