"""Check the two calibrated independent holdout allocations before interpreting load against length."""

import argparse
import csv
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from dynosim.capture import json_bytes, sha256
from .check_conditional_routes import audit
from .check_handoff_isolation import frontend_trace
from .live_engine_codesign import compare, load_plan
from .prepare_conditional_length_holdout import ROOT
from .gb300_handoff_metrics import CONDITIONAL_ORDERS, SHORT_LOAD_DECISION_LOG, SHORT_LOAD_EXPERIMENT


def check_job(scope: Path, stage: Path, output: Path, checker: Path) -> dict:
    plan, digest = load_plan(scope / "plan.json")
    guarded = plan.get("conditionalExperiment") == SHORT_LOAD_EXPERIMENT
    design = json.loads((ROOT / "experiments/results/conditional-length-holdout-design.json").read_bytes())
    if sha256(json_bytes(plan["requests"])) != design["artifacts"]["offers.json"]:
        raise ValueError("capture is not the prespecified 720-offer shuffle")
    with (scope / "gpus.csv").open() as inventory:
        devices = list(csv.DictReader(inventory, skipinitialspace=True))
    if len(devices) != 4 or len({r["uuid"] for r in devices if "GB300" in r["name"]}) != 4:
        raise ValueError("expected the four distinct GPUs in the whole-node reservation")
    if (sha256((stage / "plan.json").read_bytes()) != digest
            or (scope / "inputs.sha256").read_bytes() != (stage / "inputs.sha256").read_bytes()
            or (scope / "same-wheel-recipe.json").read_bytes() != (stage / "same-wheel-recipe.json").read_bytes()
            or sha256((scope / "same-wheel-recipe.json").read_bytes()) != plan["sourceBuildReceiptSha256"]):
        raise ValueError("holdout used different serving plan, stage or matched wheel receipt")
    for line in (stage / "inputs.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if sha256((stage / name).read_bytes()) != expected:
            raise ValueError(f"staged file changed: {name}")
    expected_files = {"plan.json", "same-wheel-recipe.json", "input-sha256.txt", "inputs.sha256", "gpus.csv",
                      "arms/allocation.json", "arms/launch-receipt.json", "arms/calibration/allocation.json", "arms/calibration/launch-receipt.json"}
    trial = [line.split(maxsplit=1) for line in (scope / "trial.sha256").read_text().splitlines()]
    if (len(trial) != len(expected_files) or {n for _, n in trial} != expected_files
            or any(sha256((scope / n).read_bytes()) != expected for expected, n in trial)):
        raise ValueError("trial receipt does not bind both captures and the physical allocation")
    runtime_inputs = plan["runtimeInputSha256"]
    if ([line.split()[0] for line in (scope / "input-sha256.txt").read_text().splitlines()]
            != [runtime_inputs[k] for k in ("image", "frontendWheel", "runtimeWheel")]):
        raise ValueError("serving image or wheel bytes differ from the staged readbacks")
    arms = scope / "arms"
    cal = arms / "calibration"
    launch = json.loads((arms / "launch-receipt.json").read_bytes())
    if (not 0 < launch["calibrationStartNs"] < launch["calibrationEndNs"] <= launch["comparisonStartNs"]
            or sha256((cal / "launch-receipt.json").read_bytes()) != launch["calibrationLaunchSha256"]):
        raise ValueError("missing precedential same-policy calibration")
    geometry = None
    jobs = set()
    scores, routes, branches, route_errors = {}, {}, {}, {}
    confirmed_idle = {}
    offers = {row["id"]: row for row in plan["requests"]}
    for block, names, folder in (("calibration", plan["calibrationOrder"], cal), ("comparison", plan["armOrder"], arms)):
        alloc = json.loads((folder / "allocation.json").read_bytes())
        jobs.add(str(alloc["slurmJobId"]))
        if (alloc["cudaVisibleDevices"] != "0,1" or alloc["usedGpuCount"] != 2 or alloc["allocatedGpuCount"] != 4
                or alloc["modelConfigSha256"] != plan["modelConfigSha256"]):
            raise ValueError("unexpected reservation, devices, or model configuration")
        result = compare(SimpleNamespace(captures=[folder / name / "capture.json" for name in names], checker=checker,
                         output=output / block), plan, digest, folder / "launch-receipt.json", calibration_only=block == "calibration")
        if result["leanVerdict"]["details"]["gpuMicrosecondsPerArm"] != 42_000_000 or not result["qualityReferenceComplete"]:
            raise ValueError("expected common exact references at 42 allocated GPU-seconds/arm")
        scores[block] = result
        for name in names:
            key = f"{block}/{name}"
            runtime = json.loads((folder / name / "runtime.json").read_bytes())
            if runtime.get("conditionalDecisionLog") != plan.get("conditionalDecisionLog"):
                raise ValueError("frontend decision logging differed from the sealed plan")
            caps = {c["card_json"]["worker_type"]: c["card_json"]["runtime_config"]["total_kv_blocks"]
                    for c in runtime["modelDeploymentCards"]}
            arguments = runtime["frontendArgv"].copy()
            for option in ("--http-port", "--dump-config-to", "--router-conditional-disagg-config"):
                arguments[arguments.index(option) + 1] = "<arm-specific>"
            current = (runtime["workerArgvByRole"], arguments, caps, runtime["warmupRequests"])
            if geometry is not None and current != geometry:
                raise ValueError("worker commands, KV geometry or warmup changed")
            geometry = current
            mode = ("short-load" if guarded else "conditional") if name in ("routerOnly", "joint") else "static"
            observed_idle = set()
            try:
                routes[key] = audit(scope, name, mode, arms_root=folder, confirmed_idle=observed_idle)
                traces, _ = frontend_trace(folder / name / "frontend-request", offers)
            except (KeyError, ValueError) as error:
                route_errors[key] = str(error)
                continue
            branches[key] = {i: "remote" if row["worker"].get("prefill_worker_id") is not None else "local" for i, row in traces.items()}
            confirmed_idle[key] = observed_idle
    if len(jobs) != 1 or not next(iter(jobs)).isdigit():
        raise ValueError("calibration and comparison must share one Slurm allocation")
    quality = all(a["qualityMismatches"] == 0 for b in scores.values() for a in b["arms"].values())
    aa = scores["calibration"]["leanVerdict"]["details"]["secondMinusFirst"]
    diff, cells, idle_changes = [], [], []
    for control, candidate in (("baseline", "routerOnly"), ("engineOnly", "joint")):
        control_key, candidate_key = f"comparison/{control}", f"comparison/{candidate}"
        score = scores["comparison"]["arms"]
        diff.append(score[candidate]["qualified"] - score[control]["qualified"])
        idle_changes.append(sum(branches.get(control_key, {}).get(i) == "local" for i in confirmed_idle.get(candidate_key, ())))
        if control_key not in branches or candidate_key not in branches:
            cells.append([])
            continue
        counts = Counter()
        previous = "first"
        for i, offer in offers.items():
            length = str(len(offer["prompt"]))
            counts[(previous, length, branches[control_key][i], branches[candidate_key][i])] += 1
            previous = length
        cells.append([{"previous": a, "tokens": b, "static": c, "load": d, "offers": n}
                      for (a, b, c, d), n in sorted(counts.items())])
    extra = {"experiment": SHORT_LOAD_EXPERIMENT, "allocatedGpuUuids": sorted(r["uuid"] for r in devices),
             "conditionalDecisionLog": plan.get("conditionalDecisionLog"),
             "shortLocalToObservedIdlePrefill": idle_changes} if guarded else {}
    return {**extra, "slurmJobId": jobs.pop(), "planSha256": digest, "order": plan["armOrder"], "sourceBuildReceiptSha256": plan["sourceBuildReceiptSha256"],
            "qualityClear": quality, "routeQualificationErrors": route_errors, "signedAa": aa, "signedContrasts": diff, "routeCells": cells, "serving": scores, "routes": routes}


def routes_diverged(row: dict) -> bool:
    if row.get("experiment") == SHORT_LOAD_EXPERIMENT:
        observed = row.get("shortLocalToObservedIdlePrefill", [])
        if (row.get("conditionalDecisionLog") != SHORT_LOAD_DECISION_LOG or len(observed) != 2
                or not all(count > 0 for count in observed)):
            return False
        # Require both actual actions under the new policy and the specific within-short contrast.
        for group, arm in zip(row["routeCells"], ("routerOnly", "joint"), strict=True):
            census = row["routes"].get(f"comparison/{arm}", {}).get("guardedRoutes", {})
            if (not census.get("shortLocal") or not census.get("shortRemote") or census.get("longRemote") != 360
                    or not any(cell["tokens"] == "64" and cell["static"] == "local" and cell["load"] == "remote"
                               and cell["offers"] > 0 for cell in group)):
                return False
        return True
    return all(any(c["static"] != c["load"] for c in group) for group in row["routeCells"])


def combined(first: dict, second: dict) -> dict:
    if ([first["order"], second["order"]] != list(CONDITIONAL_ORDERS) or first["slurmJobId"] == second["slurmJobId"]
            or first["sourceBuildReceiptSha256"] != second["sourceBuildReceiptSha256"]
            or first.get("experiment") != second.get("experiment")
            or first.get("experiment") == SHORT_LOAD_EXPERIMENT and
            set(first["allocatedGpuUuids"]).intersection(second["allocatedGpuUuids"])):
        raise ValueError("expected independent ABBA and BAAB allocations using the same private wheel pair")
    drift = max(abs(row["signedAa"]) for row in (first, second))
    divergent = all(routes_diverged(row) for row in (first, second))
    qualifies = divergent and all(not row["routeQualificationErrors"] and row["qualityClear"] and all(delta > drift for delta in row["signedContrasts"])
                                  for row in (first, second))
    return {"maxObservedAbsoluteAa": drift, "routesDivergedEveryComparison": divergent, "loadAboveAaInBothOrders": qualifies,
            "allocations": [first, second]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("abba", "abba_stage", "baab", "baab_stage", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--checker", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    a = parser.parse_args()
    result = combined(check_job(a.abba, a.abba_stage, a.output / "abba", a.checker),
                      check_job(a.baab, a.baab_stage, a.output / "baab", a.checker))
    (a.output / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
