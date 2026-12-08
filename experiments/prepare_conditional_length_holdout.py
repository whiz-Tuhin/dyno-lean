"""Seal a blocked shuffle of the checked GB300 offers and a fixed-engine Lean workload."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .live_engine_codesign import load_plan, offer_fields
from .gb300_handoff_metrics import CONDITIONAL_ORDERS

SEED = "gb300-conditional-length-holdout-v1"
ROOT = Path(__file__).resolve().parents[1]


def shuffled_offers(offers: list[dict]) -> list[dict]:
    """Permute identities within each consecutive balanced octet, preserving arrival slots."""
    if len(offers) != 720 or len({row["id"] for row in offers}) != 720:
        raise ValueError("expected 720 unique reference offers")
    output = []
    for start in range(0, len(offers), 8):
        block = offers[start:start + 8]
        if Counter(len(row["prompt"]) for row in block) != {64: 4, 256: 4}:
            raise ValueError("original octet is not length balanced")
        ordered = sorted(block, key=lambda r: (hashlib.sha256(f"{SEED}/{start}/{r['id']}".encode()).digest(), r["id"]))
        output.extend({**row, "arrivalUs": slot["arrivalUs"]} for row, slot in zip(ordered, block, strict=True))
    return output


def prepare(source: Path, output: Path) -> dict:
    receipt = ROOT / "experiments/results/gb300-conditional-routes-4083256.json"
    before = json.loads(receipt.read_bytes())
    previous, digest = load_plan(source)
    if (before["planSha256"] != digest or before["slurmJobId"] != "4083256" or not before["bothBranchesInEachCandidate"]
            or not before["serving"]["qualityReferenceComplete"]):
        raise ValueError("expected the checked conditional ABBA and its original plan")
    offers = shuffled_offers(previous["requests"])
    old_by_id = {o["id"]: o for o in previous["requests"]}
    if ([o["arrivalUs"] for o in offers] != [o["arrivalUs"] for o in previous["requests"]]
            or any({**o, "arrivalUs": old_by_id[o["id"]]["arrivalUs"]} != old_by_id[o["id"]] for o in offers)):
        raise ValueError("shuffle changed an offer, reference, or arrival slot")
    transitions = Counter(f"{len(a['prompt'])}->{len(b['prompt'])}" for a, b in zip(offers, offers[1:]))
    if len(transitions) != 4 or min(transitions.values()) < 100:
        raise ValueError("length transition classes are insufficiently represented")
    workload = {key: previous[key] for key in ("windowUs", "ttftUs", "meanItlUs", "responseUs", "schemaVersion")}
    workload.update(kind="router-replication-workload", gpuCount=previous["allocatedGpuCount"],
                    routerBaseline="experimental_short_prompt:raw<128/decode_guard:0.25",
                    routerCandidate="conditional:prefill_load:0.05:0.25",
                    engineBaseline=previous["engineBaseline"], engineCandidate=previous["engineBaseline"],
                    requests=[{**offer_fields(row), "expectedTokenSha256": row["expectedTokenSha256"]} for row in offers])
    output.mkdir()
    artifacts = {"offers.json": offers, "lean-workload.json": workload}
    for name, obj in artifacts.items():
        (output / name).write_bytes(json_bytes(obj))
    summary = {"schemaVersion": 1, "kind": "gb300-conditional-length-holdout-design", "shuffleSeed": SEED,
               "sourcePlanSha256": digest, "sourceReceiptSha256": sha256(receipt.read_bytes()),
               "referenceCaptureSha256": previous["referenceCaptureSha256"], "concurrency": previous["concurrency"],
               "windowUs": previous["windowUs"], "usedGpus": previous["gpuCount"], "allocatedGpus": previous["allocatedGpuCount"],
               "armsInOrder": CONDITIONAL_ORDERS[0], "lengthTransitions": dict(sorted(transitions.items())),
               "offersByLength": {"64": 360, "256": 360}, "offers": len(offers),
               "staticFrontendConfig": {"policy": "experimental_short_prompt", "decode_busy_threshold": 0.25},
               "candidateFrontendConfig": previous["conditionalRouteTrial"], "sourceRuntimeInputSha256": previous["runtimeInputSha256"],
               "sourceModelConfigSha256": previous["modelConfigSha256"],
               "patchSha256": sha256((ROOT / "experiments/patches/conditional-static-short-holdout.patch").read_bytes()),
               "arm64PatchedRuntimeSha256": None,
               "artifacts": {name: sha256((output / name).read_bytes()) for name in artifacts}}
    (output / "design.json").write_bytes(json_bytes(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.original_plan, args.output), sort_keys=True, indent=2))
