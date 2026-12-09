"""Seal and recheck the KVCR G2 allocation crossovers and native witnesses."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from . import kvcr_g2_single_slot as shapes
from . import kvcr_vllm_deposit_pressure as pressure

NAME = "kvcr-g2-single-pool-demand"
GROUP_NAME = "kvcr-g2-mixed-pressure"
BASELINES = ("parent", "stock")
TRIALS = ("primary", "repeat")
PAIRS = 8


def verify(lean, command, observation, expected):
    code = 0 if expected["status"] == "accepted" else 1
    with TemporaryDirectory(prefix="dyno-lean-kvcr-demand-") as directory:
        witness = Path(directory) / "witness.json"
        witness.write_text(json.dumps(observation))
        result = subprocess.run([str(lean), command, str(witness)], text=True, capture_output=True,
                                check=False, timeout=10)
    if result.returncode != code or json.loads(result.stdout) != expected:
        raise ValueError(f"Changed verdict for {command}")
    return expected["details"]


def check_pairs(groups):
    if set(groups) != {"comparison", "stockControl"} or any(len(pairs) != PAIRS for pairs in groups.values()):
        raise ValueError("Both groups must contain eight paired trials")
    for index, (comparison, control) in enumerate(zip(groups["comparison"], groups["stockControl"], strict=True)):
        expected = ["stock", "candidate"] if index % 2 == 0 else ["candidate", "stock"]
        if comparison["order"] != expected or control["order"] != expected[::-1]:
            raise ValueError("Comparison and control orders must alternate")


def summarize(raw, lean):
    source = raw["pressure"]["parent"]["primary"]["sources"]["candidate"]
    parent = raw["pressure"]["parent"]["primary"]["sources"]["stock"]
    upstream = raw["pressure"]["stock"]["primary"]["sources"]["stock"]
    if (upstream["revision"] != shapes.STOCK_REVISION or parent["coreSha256"] != source["coreSha256"]
            or len({arm["revision"] for arm in (upstream, parent, source)}) != 3):
        raise ValueError("Wrong upstream revision, change to core policy, or unmatched source identity")
    crossovers = {}
    allocations = evictions = 0
    for baseline, stock in (("parent", parent), ("stock", upstream)):
        crossovers[baseline] = {}
        for name in TRIALS:
            trial = raw["pressure"][baseline][name]
            if (trial["sources"] != {"stock": stock, "candidate": source}
                    or trial["adapter"]["sha256"] != pressure.VLLM_SHA256
                    or (trial["keysPerBatch"], trial["warmupBatches"], trial["timedBatches"], trial["slotBytes"])
                    != (pressure.BATCH, pressure.WARMUP, pressure.BATCHES, pressure.BLOCK_BYTES)
                    or trial["capacity"] != pressure.CAPACITY or set(trial["witnesses"]) != {"stock", "candidate"}):
                raise ValueError("Pressure run sources, shape, or witnesses changed")
            check_pairs(trial["runs"])
            summary = {key: pressure.summarize(pairs, pressure.BATCH) for key, pairs in trial["runs"].items()}
            if summary != trial["summary"]:
                raise ValueError("Pressure summary disagrees with timed observations")
            crossovers[baseline][name] = {"cpus": trial["cpus"], "summary": summary}
            for witness in trial["witnesses"].values():
                if witness["leanVerdict"]["status"] != "accepted":
                    raise ValueError("Pressure witness must pass Lean")
                details = verify(lean, "check-kvcr-vllm-pressure", witness["observations"], witness["leanVerdict"])
                allocations += details["checkedAllocations"]
                evictions += details["checkedEvictions"]

    claim = raw["claim"]
    def allocator_id(arm):
        return {key: arm[key] for key in ("revision", "allocatorSha256")}

    if (claim["sources"] != {"stock": allocator_id(upstream), "candidate": allocator_id(source)}
            or [claim["leanVerdicts"][arm]["status"] for arm in ("stock", "candidate")] != ["rejected", "accepted"]):
        raise ValueError("Claim witness must reproduce stock failure and candidate success on the same revisions")
    for arm in ("stock", "candidate"):
        verify(lean, "check-kvcr-eviction-claim", claim["observations"][arm], claim["leanVerdicts"][arm])

    holdouts = {}
    for name in TRIALS:
        trial = raw["shapes"][name]
        if (trial["sources"] != {"stock": allocator_id(parent), "candidate": allocator_id(source)}
                or trial["leanVerdict"]["status"] != "accepted"):
            raise ValueError("Shape holdout uses different revisions or did not pass Lean")
        check_pairs(trial["runs"])
        details = verify(lean, "check-kvcr-g2-allocation", trial["replay"], trial["leanVerdict"])
        summary = {key: shapes.summarize(pairs) for key, pairs in trial["runs"].items()}
        if summary != trial["summary"]:
            raise ValueError("Shape summary disagrees with timed observations")
        holdouts[name] = {"cpus": trial["cpus"], "casesPerArm": details["casesPerArm"], "summary": summary}

    return {"schemaVersion": 1, "kind": NAME, "pairsPerGroup": PAIRS,
            "scope": "Local x86 caller and NIXL UCX completion. No GPU or model-serving run.",
            "sources": {"stock": upstream, "parent": parent, "candidate": source},
            "crossovers": crossovers, "shapeHoldouts": holdouts, "checkedAllocations": allocations,
            "checkedEvictions": evictions, "claimCases": claim["leanVerdicts"]["candidate"]["details"]["cases"]}


def check_archive(root):
    results = root / "experiments/results"
    receipt = json.loads((results / f"{NAME}.json").read_bytes())
    archive = (results / f"{NAME}-raw.json.gz").read_bytes()
    if hashlib.sha256(archive).hexdigest() != receipt.pop("rawSha256"):
        raise ValueError("KVCR G2 allocation archive digest changed")
    if summarize(json.loads(gzip.decompress(archive)), root / ".lake/build/bin/dyno-lean") != receipt:
        raise ValueError("Archived KVCR G2 allocation summaries changed")
    return receipt


def summarize_group(raw, lean, demand):
    expected_sources = {arm: {field: demand["sources"][source][field] for field in ("revision", "allocatorSha256")}
                        for arm, source in (("stock", "parent"), ("candidate", "candidate"))}
    crossovers = {}
    allocations = evictions = keys = verified_bytes = 0
    for name in TRIALS:
        trial = raw[name]
        if (trial["sources"] != expected_sources or trial["occupancy"] != "steady-fifo-eviction"
                or (trial["keysPerBatch"], trial["warmupBatches"], trial["timedBatches"], trial["blockBytes"], trial["slotsPerPool"])
                != (shapes.BATCH, shapes.WARMUP, shapes.BATCHES, shapes.BLOCK_BYTES, shapes.BATCH * shapes.WARMUP)):
            raise ValueError("Mixed pressure run changed source, slot capacity, or workload")
        check_pairs(trial["runs"])
        if trial["leanVerdict"]["status"] != "accepted" or set(trial["pressureWitnesses"]) != {"stock", "candidate"}:
            raise ValueError("Missing accepted allocation controls or native pressure witnesses")
        verify(lean, "check-kvcr-g2-allocation", trial["replay"], trial["leanVerdict"])
        for witness in trial["pressureWitnesses"].values():
            if witness["leanVerdict"]["status"] != "accepted":
                raise ValueError("The native pressure witness must pass Lean")
            details = verify(lean, "check-kvcr-g2-group-pressure", witness["observations"], witness["leanVerdict"])
            allocations += details["checkedAllocations"]
            evictions += details["checkedEvictions"]
        for group, pairs in trial["runs"].items():
            for pair in pairs:
                for arm in ("stock", "candidate"):
                    source = expected_sources[arm if group == "comparison" else "stock"]
                    if any(pair[arm][field] != value for field, value in source.items()):
                        raise ValueError("An arm changed source during the mixed pressure crossover")
                    for profile, layout in shapes.PROFILES.items():
                        native = pair[arm][profile]["native"]
                        count = shapes.BATCH * (shapes.WARMUP + shapes.BATCHES)
                        size = count * len(layout) * shapes.BLOCK_BYTES
                        if (len(native["batches"]) != shapes.BATCHES or native["verifiedKeys"] != count
                                or native["verifiedBytes"] != size):
                            raise ValueError("A trial did not complete and verify its full workload")
                        keys += count
                        verified_bytes += size
        summary = {group: shapes.summarize(pairs, steady_eviction=True) for group, pairs in trial["runs"].items()}
        if summary != trial["summary"]:
            raise ValueError("Mixed pressure summary disagrees with the raw paired timing")
        crossovers[name] = {"cpus": trial["cpus"], "summary": summary}

    actual = raw["primary"]["pressureWitnesses"]["candidate"]["observations"]
    negative_controls = {
        "wrongSecondPoolSlot": ("mixed", {"locations": [{"label": "swa:l1", "slot": 0}, {"label": "full", "slot": 1}]}),
        "staleVictim": ("mixed", {"evictions": [2]}),
        "unrelatedPoolChanged": ("bare", {"freeSwa": 255}),
    }
    for profile, changes in negative_controls.values():
        altered = deepcopy(actual)
        altered[profile][shapes.BATCH * shapes.WARMUP].update(changes)
        verify(lean, "check-kvcr-g2-group-pressure", altered,
               {"schemaVersion": 1, "status": "rejected", "reason": "kvcr_g2_group_pressure_differs",
                "details": {"profiles": [profile]}, "reward": 0})
    return {"schemaVersion": 1, "kind": GROUP_NAME, "scope": "Public KVCR deposit and local NIXL UCX completion on x86.",
            "sources": expected_sources, "pairsPerGroup": PAIRS, "crossovers": crossovers,
            "checkedAllocations": allocations, "checkedEvictions": evictions,
            "verifiedKeys": keys, "verifiedBytes": verified_bytes, "negativeControls": list(negative_controls)}


def check_group_archive(root):
    results = root / "experiments/results"
    receipt = json.loads((results / f"{GROUP_NAME}.json").read_bytes())
    archive = (results / f"{GROUP_NAME}-raw.json.gz").read_bytes()
    if hashlib.sha256(archive).hexdigest() != receipt.pop("rawSha256"):
        raise ValueError("KVCR mixed pressure archive digest changed")
    demand = json.loads((results / f"{NAME}.json").read_bytes())
    if summarize_group(json.loads(gzip.decompress(archive)), root / ".lake/build/bin/dyno-lean", demand) != receipt:
        raise ValueError("Archived KVCR mixed pressure summaries changed")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--group", action="store_true", help="seal the full-pool crossovers with public KVCR deposits")
    args = parser.parse_args()

    def read(name):
        return json.loads((args.run_directory / f"{name}.json").read_bytes())

    if args.group:
        raw = {name: read(name) for name in TRIALS}
        demand = json.loads((shapes.ROOT / "experiments/results" / f"{NAME}.json").read_bytes())
        receipt = summarize_group(raw, shapes.CHECKER, demand)
    else:
        raw = {"pressure": {baseline: {name: read(f"{baseline}-{name}") for name in TRIALS}
                            for baseline in BASELINES},
               "claim": read("claim"), "shapes": {"primary": read("shape-holdout"), "repeat": read("shape-repeat")}}
        receipt = summarize(raw, shapes.CHECKER)
    name = receipt["kind"]
    archive = gzip.compress(json.dumps(raw, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    receipt["rawSha256"] = hashlib.sha256(archive).hexdigest()
    with (args.output_directory / f"{name}-raw.json.gz").open("xb") as output:
        output.write(archive)
    with (args.output_directory / f"{name}.json").open("x") as output:
        json.dump(receipt, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
