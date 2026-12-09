"""Partition archived token intervals using sealed vLLM native CUDA checkpoints."""

import argparse
import json
from math import isclose
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from dynosim.capture import sha256
from .collect_early_receive import graph_attribution_receipt
from .live_engine_codesign import load_plan


def audit_capture(capture, recorded, pair, checker):
    prior_raw = recorded.read_bytes()
    prior = json.loads(prior_raw)
    plan, plan_hash = load_plan(capture / "plan.json")
    if plan_hash != prior["planSha256"] or not plan.get("decodeGraphNativeCheckpoints"):
        raise ValueError("the capture does not contain the archived native-checkpoint plan")
    if prior.get("matchedInputs") != pair["matchedInputs"] or prior.get("qualityClear") is not True:
        raise ValueError("the archived comparison did not preserve matched inputs and exact outputs")
    arms = capture / "arms"
    launch = json.loads((arms / "launch-receipt.json").read_bytes())
    observed = graph_attribution_receipt(arms, launch, plan, include_native_windows=True)
    previous = prior["shortGraphAttribution"]
    if any(observed[key] != previous[key] for key in ("sources", "fixedTailOffers")):
        raise ValueError("native traces or fixed tail differ from the checked source")
    if not all(order["fixedTailOffers"] == observed["fixedTailOffers"]
               for order in pair["shortGraphAttribution"]["orders"].values()):
        raise ValueError("the captures must use the same archived tail offers in both orders")
    data = {"schemaVersion": 1, "kind": "native-forward-cadence",
            "tailOfferIds": observed["fixedTailOffers"], "tokensPerOffer": 8,
            "baseline": observed["checkpoints"]["baseline"]["forwardWindows"],
            "candidate": observed["checkpoints"]["engineOnly"]["forwardWindows"]}
    with TemporaryDirectory(prefix="dyno-native-cadence-") as directory:
        path = Path(directory) / "forward-windows.json"
        path.write_text(json.dumps(data))
        result = subprocess.run([str(checker), "check-native-forward-cadence", str(path)],
                                capture_output=True, text=True, timeout=60)
    verdict = json.loads(result.stdout)
    if result.returncode or verdict.get("reason") != "native_forward_cadence_partition_checked":
        raise ValueError(f"Lean rejected the native forward cadence: {verdict}")
    details = verdict["details"]
    gaps = details["gapsPerArm"]
    original_gap_us = previous["meanTailGapReductionUs"]["deviceForward"]
    if not isclose(details["reductionTotalsNs"]["total"] / gaps / 1_000, original_gap_us, abs_tol=1e-6):
        raise ValueError("the split does not reproduce the archived device-forward cadence reduction")
    return {"jobId": str(prior["slurmJobId"]), "sequence": prior["sequence"], "planSha256": plan_hash,
            "sourceReceiptSha256": sha256(prior_raw), "sources": observed["sources"], "leanVerdict": verdict,
            "meanReductionMs": {key: value / gaps / 1_000_000
                                for key, value in details["reductionTotalsNs"].items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", nargs=2, action="append", type=Path,
                        metavar=("CAPTURE_DIRECTORY", "ARCHIVED_RECEIPT"), required=True)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pair_raw = args.pair.read_bytes()
    pair = json.loads(pair_raw)
    if (pair["shortGraphAttribution"]["timingProbe"] != "native_checkpoints"
            or pair.get("qualityClear") is not True or pair.get("distinctGpuSets") is not True):
        raise ValueError("the archived pair must use native CUDA checkpoints")
    captures = [audit_capture(root, recorded, pair, args.checker.resolve()) for root, recorded in args.capture]
    if len(captures) != 2 or {run["sequence"] for run in captures} != {"abba", "baab"} or (
            {run["jobId"] for run in captures} != set(pair["jobs"])):
        raise ValueError("the captures must cover both archived run orders")
    args.output.write_text(json.dumps({
        "schemaVersion": 1, "kind": "gb300-native-forward-cadence", "archivedPairSha256": sha256(pair_raw),
        "scope": "Fixed Qwen3-8B tail under native CUDA checkpoints, using device spans rather than kernel occupancy.",
        "sameModeInstrumentationWithinAa": pair["shortGraphAttribution"]["profileVsUnprofiled"]["withinAa"],
        "captures": captures,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
