"""Score opposed-order stock GB300 router trials and qualify their per-offer routing evidence."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from dynosim.capture import sha256
from .check_conditional_routes import audit
from .gb300_handoff_metrics import CONDITIONAL_ORDERS
from .live_engine_codesign import compare, load_plan


def evaluate(directory: Path, stage: Path, output: Path, checker: Path) -> dict:
    plan, plan_sha = load_plan(directory / "plan.json")
    order = plan["armOrder"]
    sequence = ("abba", "baab")[CONDITIONAL_ORDERS.index(order)]
    stage_manifest = (stage / "inputs.sha256").read_bytes()
    for line in stage_manifest.decode().splitlines():
        digest, name = line.split(maxsplit=1)
        if not (stage / name).resolve().is_relative_to(stage.resolve()):
            raise ValueError("unsafe stage manifest path")
        if sha256((stage / name).read_bytes()) != digest:
            raise ValueError(f"staged input changed: {name}")
    sha_list = (directory / "trial.sha256").read_text().splitlines()
    seals = {name: digest for digest, name in (line.split(maxsplit=1) for line in sha_list)}
    expected_files = {"plan.json", "input-sha256.txt", "inputs.sha256", "gpus.csv", "arms/allocation.json", "arms/launch-receipt.json"}
    if (set(seals) != expected_files or len(sha_list) != len(seals)
            or any(sha256((directory / n).read_bytes()) != digest for n, digest in seals.items())
            or (directory / "inputs.sha256").read_bytes() != stage_manifest
            or (directory / "input-sha256.txt").read_bytes() != (stage / "runtime-inputs.sha256").read_bytes()
            or sha256((stage / f"{sequence}.json").read_bytes()) != plan_sha):
        raise ValueError("input, allocation, launch or staged trial receipt changed")
    arms = directory / "arms"
    allocation = json.loads((arms / "allocation.json").read_bytes())
    with (directory / "gpus.csv").open() as f:
        gpus = list(csv.DictReader(f, skipinitialspace=True))
    if (len(gpus) != plan["allocatedGpuCount"] or len({gpu["uuid"] for gpu in gpus}) != len(gpus)
            or not all("GB300" in gpu["name"] for gpu in gpus)
            or allocation["cudaVisibleDevices"] != "0,1" or allocation["modelConfigSha256"] != plan["modelConfigSha256"]
            or allocation["usedGpuCount"] != plan["gpuCount"] or allocation["allocatedGpuCount"] != len(gpus)
            or not str(allocation["slurmJobId"]).isdigit()):
        raise ValueError("expected identical registered checkpoint and two visible GB300s on one whole-node allocation")
    result = compare(SimpleNamespace(captures=[arms / name / "capture.json" for name in order],
                                     output=output, checker=checker), plan, plan_sha, arms / "launch-receipt.json")
    if result["leanVerdict"]["reason"] != "replicated_router_ledgers_conform" or not result["qualityReferenceComplete"]:
        raise ValueError("expected a Lean-checked fixed-engine replication and exact output references")
    routes, incomplete = {}, {}
    serving_geometry = None
    for name in order:
        runtime = json.loads((arms / name / "runtime.json").read_bytes())
        arguments = runtime["frontendArgv"].copy()
        for option in ("--http-port", "--dump-config-to"):
            arguments[arguments.index(option) + 1] = "<per-process>"
        if "--router-conditional-disagg" in arguments:
            arguments.remove("--router-conditional-disagg")
            index = arguments.index("--router-conditional-disagg-config")
            del arguments[index:index + 2]
        capacities = {card["card_json"]["worker_type"]: card["card_json"]["runtime_config"]["total_kv_blocks"]
                      for card in runtime["modelDeploymentCards"]}
        actual = (runtime["workerArgvByRole"], arguments, capacities, runtime["warmupRequests"])
        if serving_geometry is not None and actual != serving_geometry:
            raise ValueError("worker commands, frontend arguments, warmup or KV capacities changed between arms")
        serving_geometry = actual
        try:
            case = "conditional" if name in ("routerOnly", "joint") else "control"
            routes[name] = audit(directory, name, case)
        except (KeyError, ValueError) as exc:
            incomplete[name] = str(exc)
    engaged = not incomplete and all(routes[n]["observedBothBranches"] for n in ("routerOnly", "joint"))
    deltas = []
    for control, candidate in (("baseline", "routerOnly"), ("engineOnly", "joint")):
        a, b = (result["arms"][name] for name in (control, candidate))
        valid = a["qualityMismatches"] == b["qualityMismatches"] == 0
        deltas.append({"control": control, "candidate": candidate, "latencyQualifiedDelta": b["qualified"] - a["qualified"],
                       "exactSloDelta": b["qualified"] - a["qualified"] if valid else None})
    return {"schemaVersion": 1, "kind": "gb300-conditional-route-trial", "slurmJobId": allocation["slurmJobId"],
            "planSha256": plan_sha, "order": order, "sequence": sequence, "traceQualificationErrors": incomplete,
            "routes": routes, "bothBranchesInEachCandidate": engaged, "pairedDifferences": deltas,
            "positiveInBothOrders": engaged and all(p["exactSloDelta"] is not None and p["exactSloDelta"] > 0 for p in deltas),
            "serving": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "stage", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    record = evaluate(args.directory, args.stage, args.output, args.checker)
    (args.output / "results.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
