"""Stage the fixed 720-offer GB300 prefill-load trial from the checked stock crossover."""

import argparse
from pathlib import Path
import json
import shutil

from dynosim.capture import json_bytes, sha256
from .gb300_handoff_metrics import CONDITIONAL_ORDERS, CONDITIONAL_POLICY, conditional_factors
from .live_engine_codesign import load_plan

ROOT = Path(__file__).resolve().parents[1]


def stage(source: Path, output: Path) -> None:
    checked = json.loads((ROOT / "experiments/results/gb300-prefill-probe-crossover-4082922.json").read_bytes())
    outer_raw = (source / "crossover-receipt.json").read_bytes()
    outer = json.loads(outer_raw)
    previous, digest = load_plan(source / "forward/off/plan.json")
    input_raw = (source / "input-sha256.txt").read_bytes()
    if (sha256(outer_raw) != checked["crossoverReceiptSha256"] or outer["slurmJobId"] != "4082922"
            or digest != outer["blocks"]["forward/off"]["planSha256"] or sha256(input_raw) != outer["inputSha256"]
            or len(previous["requests"]) != 720 or any("expectedTokenSha256" not in row for row in previous["requests"])):
        raise ValueError("expected the checked GB300 stock crossover workload and runtime")
    plan = {key: previous[key] for key in ("schemaVersion", "kind", "requests", "concurrency", "model", "gpuCount",
            "allocatedGpuCount", "windowUs", "ttftUs", "meanItlUs", "responseUs", "captureTokenIds", "splitRoleBudgets",
            "modelConfigSha256", "nativeCoreSha256", "runtimeInputSha256", "referenceCaptureSha256")}
    plan.update(sourcePlanSha256=digest, sourceSlurmJobId="4082922", conditionalRouteTrial=CONDITIONAL_POLICY)
    plan["routerBaseline"], plan["engineBaseline"] = conditional_factors(False)
    plan["routerCandidate"], plan["engineCandidate"] = conditional_factors(True)
    output.mkdir()
    for name, order in zip(("abba", "baab"), CONDITIONAL_ORDERS, strict=True):
        path = output / f"{name}.json"
        path.write_bytes(json_bytes({**plan, "armOrder": order}))
        load_plan(path)
    (output / "runtime-inputs.sha256").write_bytes(input_raw)
    for name in ("dynosim/__init__.py", "dynosim/capture.py", "experiments/gb300_engine_codesign.py",
                 "experiments/gb300_handoff_metrics.py", "experiments/live_engine_codesign.py",
                 "experiments/live_http_ab.py", "experiments/live_transfer_worker.py"):
        dest = output / "runner" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    for src, dest in (("gb300_conditional_routes.sbatch", "launch.sbatch"), ("gb300_engine_codesign.sbatch", "engine.sbatch")):
        shutil.copyfile(ROOT / "experiments/ops" / src, output / dest)
    (output / "inputs.sha256").write_text("".join(
        f"{sha256(path.read_bytes())}  {path.relative_to(output)}\n" for path in sorted(output.rglob("*")) if path.is_file()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    stage(args.source, args.stage)
