"""Stage the sealed GB300 early-receive A/B experiment in both orders."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .live_engine_codesign import EARLY_RECEIVE_ORDERS, early_receive_factors, load_plan
from .prepare_nixl_receive_diagnostic import ROOT, RUNNER_FILES, RUNTIME_FILES, SOURCE_PLAN
from .vllm_early_receive import compose_core


def stage(source_plan: Path, core_source: Path, output: Path) -> None:
    source, source_sha = load_plan(source_plan)
    if source_sha != SOURCE_PLAN or output.exists():
        raise ValueError("expected the pinned 4082922 workload and a fresh staging directory")
    with TemporaryDirectory(dir=output.parent) as folder:
        common = Path(folder) / "common"
        common.mkdir()
        core = compose_core(core_source)
        (common / "core.py").write_bytes(core)
        (common / "runtime-inputs.sha256").write_text("".join(
            f"{source['runtimeInputSha256'][key]}  {name}\n" for key, name in RUNTIME_FILES.items()))
        for name in (*RUNNER_FILES, "experiments/vllm_early_receive.py"):
            target = common / "runner" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        for name, target in (("gb300_engine_codesign.sbatch", "engine.sbatch"), ("gb300_early_receive.sbatch", "launch.sbatch")):
            shutil.copyfile(ROOT / "experiments/ops" / name, common / target)
        packet = Path(folder) / "packet"
        packet.mkdir()
        router, engine_baseline = early_receive_factors("baseline")
        _, engine_candidate = early_receive_factors("engineOnly")
        for sequence, order in EARLY_RECEIVE_ORDERS.items():
            phase = packet / sequence
            shutil.copytree(common, phase)
            plan = {key: value for key, value in source.items() if key not in ("prefillReadinessCrossover", "probeReceiptSha256")}
            plan.update(armOrder=order, calibrationOrder=["baseline", "routerOnly"],
                        routerBaseline=router, routerCandidate=router, engineBaseline=engine_baseline,
                        engineCandidate=engine_candidate, earlyReceiveCoreSha256=sha256(core), earlyReceiveSourcePlanSha256=source_sha)
            (phase / "plan.json").write_bytes(json_bytes(plan))
            load_plan(phase / "plan.json")
            (phase / "order.txt").write_text("\n".join(order) + "\n")
            (phase / "inputs.sha256").write_text("".join(f"{sha256(path.read_bytes())}  {path.relative_to(phase)}\n"
                for path in sorted(phase.rglob("*")) if path.is_file()))
        packet.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source_plan", "core_source", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    stage(args.source_plan, args.core_source, args.output)
