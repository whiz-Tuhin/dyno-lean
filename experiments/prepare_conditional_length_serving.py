"""Bind the shuffled 720-offer holdout to both imported ARM64 wheel identities."""

import argparse
import json
from pathlib import Path
import shutil

from dynosim.capture import json_bytes, sha256
from .gb300_handoff_metrics import (
    CONDITIONAL_ORDERS, CONDITIONAL_POLICY, SHORT_LOAD_BUILD_RECEIPT, SHORT_LOAD_DECISION_LOG,
    SHORT_LOAD_EXPERIMENT, SHORT_LOAD_POLICY, STATIC_SHORT_POLICY, conditional_factors,
)
from .live_engine_codesign import SHA256, load_plan
from .prepare_conditional_length_holdout import ROOT


def stage(original_plan: Path, design_dir: Path, build_receipt: Path, output: Path, sequence: str = "abba") -> dict:
    previous, source_digest = load_plan(original_plan)
    design = json.loads((design_dir / "design.json").read_bytes())
    if design != json.loads((ROOT / "experiments/results/conditional-length-holdout-design.json").read_bytes()):
        raise ValueError("holdout design differs from the pre-registered fixture")
    raw = build_receipt.read_bytes()
    receipt = json.loads(raw)
    guarded = receipt["kind"] == "conditional-short-load-arm64-build-and-recipe"
    if guarded and sha256(raw) != SHORT_LOAD_BUILD_RECEIPT:
        raise ValueError("guarded short-load requires the exact ARM64 build 4083729 readback")
    candidate = SHORT_LOAD_POLICY if guarded else CONDITIONAL_POLICY
    build = receipt["slurmJobId"]
    if (not guarded and receipt["kind"] != "conditional-length-arm64-build-and-recipe" or not isinstance(build, str) or not build.isdecimal()
            or source_digest != design["sourcePlanSha256"] or receipt["policyReadbacks"] != {"static": STATIC_SHORT_POLICY, "load": candidate}
            or receipt["defaultConditionalEnabled"] is not False or receipt["defaultPolicy"] != "isl_bounding"
            or (receipt["basePatchSha256"] if guarded else receipt["sourcePatchSha256"], receipt["requestsSha256"], receipt["leanWorkloadSha256"])
            != (design["patchSha256"], design["artifacts"]["offers.json"], design["artifacts"]["lean-workload.json"])
            or any(sha256((design_dir / name).read_bytes()) != digest for name, digest in design["artifacts"].items())
            or receipt["modelConfigSha256"] != previous["modelConfigSha256"]
            or receipt["servingImageSha256"] != previous["runtimeInputSha256"]["image"]
            or any(not SHA256.fullmatch(receipt[k]) for k in ("nativeCoreSha256", "runtimeWheelSha256", "frontendWheelSha256"))
            or receipt["nativeCoreSha256"] == previous["nativeCoreSha256"]):
        raise ValueError("expected matched private wheel imports for both policies and the checked GB300 workload")
    order = {"abba": CONDITIONAL_ORDERS[0], "baab": CONDITIONAL_ORDERS[1]}[sequence]
    plan = {**previous, "sourcePlanSha256": source_digest, "sourceSlurmJobId": "4083256", "nativeCoreSha256": receipt["nativeCoreSha256"],
            "runtimeInputSha256": {"image": receipt["servingImageSha256"], "frontendWheel": receipt["frontendWheelSha256"],
                                  "runtimeWheel": receipt["runtimeWheelSha256"]},
            "conditionalControlPolicy": STATIC_SHORT_POLICY, "armOrder": order, "calibrationOrder": ["baseline", "engineOnly"],
            "sourceBuildReceiptSha256": sha256(build_receipt.read_bytes()), "requests": json.loads((design_dir / "offers.json").read_bytes())}
    if guarded:
        plan.update(conditionalExperiment=SHORT_LOAD_EXPERIMENT, conditionalRouteTrial=candidate,
                    conditionalDecisionLog=SHORT_LOAD_DECISION_LOG)
    plan["routerBaseline"], plan["engineBaseline"] = conditional_factors(False, True)
    plan["routerCandidate"], plan["engineCandidate"] = conditional_factors(True, True, candidate)
    output.mkdir()
    (output / "plan.json").write_bytes(json_bytes(plan))
    load_plan(output / "plan.json")
    (output / "sequence").write_text(sequence + "\n")
    (output / "build-id").write_text(build + "\n")
    shutil.copyfile(build_receipt, output / "same-wheel-recipe.json")
    for name in ("dynosim/__init__.py", "dynosim/capture.py", "experiments/gb300_engine_codesign.py",
                 "experiments/gb300_handoff_metrics.py", "experiments/live_engine_codesign.py", "experiments/live_http_ab.py",
                 "experiments/live_transfer_worker.py"):
        dest = output / "runner" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    for src, dst in (("conditional_length/serve.sbatch", "launch.sbatch"), ("gb300_engine_codesign.sbatch", "engine.sbatch")):
        shutil.copyfile(ROOT / "experiments/ops" / src, output / dst)
    paths = ("kvcr-runtime/vllm-v0.34.0-arm64-e40eb982.sqsh", f"work/build-{build}/artifacts/ai_dynamo-1.8.0-py3-none-any.whl",
             f"work/build-{build}/artifacts/ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl")
    (output / "runtime-inputs.sha256").write_text("".join(
        f"{plan['runtimeInputSha256'][k]}  {name}\n" for k, name in zip(("image", "frontendWheel", "runtimeWheel"), paths, strict=True)))
    (output / "inputs.sha256").write_text("".join(
        f"{sha256(path.read_bytes())}  {path.relative_to(output)}\n" for path in sorted(output.rglob("*")) if path.is_file()))
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("original_plan", "design", "build_receipt", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--sequence", choices=("abba", "baab"), default="abba")
    args = parser.parse_args()
    stage(args.original_plan, args.design, args.build_receipt, args.output, args.sequence)
