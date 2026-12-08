"""Stage the sealed GB300 early-receive A/B experiment in both orders."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .live_engine_codesign import EARLY_RECEIVE_HOLDOUT_LOAD, EARLY_RECEIVE_ORDERS, early_receive_factors, load_plan
from .prepare_nixl_receive_diagnostic import ROOT, RUNNER_FILES, RUNTIME_FILES, SOURCE_PLAN
from .vllm_early_receive import compose_core


QWEN8B_MODEL = "qwen3-8b-codesign"
QWEN8B_METADATA = {
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model.safetensors.index.json": "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
}
REFERENCE_INTERVAL_US = 500_000


def holdout_requests(source: list[dict]) -> list[dict]:
    count = 10 * EARLY_RECEIVE_HOLDOUT_LOAD
    offers = source + [{**row, "id": row["id"] + "-load96"} for row in source[:count - len(source)]]
    return [{**row, "arrivalUs": i * 1_000_000 // EARLY_RECEIVE_HOLDOUT_LOAD} for i, row in enumerate(offers)]


def reference_plan(plan: dict) -> dict:
    stripped = {key: value for key, value in plan.items() if key not in (
        "referenceCaptureSha256", "readinessPhaseReceiptSha256", "readinessSlurmJobId")}
    source = plan["requests"][:48]
    if len({(tuple(row["prompt"]), row["outputTokens"]) for row in source}) != 48:
        raise ValueError("the larger-model reference requires the 48 unique source prompts")
    requests = [{**{key: value for key, value in row.items() if key != "expectedTokenSha256"},
                 "arrivalUs": i * REFERENCE_INTERVAL_US} for i, row in enumerate(source)]
    return {**stripped, "model": QWEN8B_MODEL, "modelConfigSha256": QWEN8B_METADATA["config.json"],
            "earlyReceiveReference": True, "concurrency": 1, "requests": requests,
            "windowUs": (len(requests) + 1) * REFERENCE_INTERVAL_US}


def stage(source_plan: Path, core_source: Path, output: Path, *, holdout_load: bool = False,
          qwen8b_reference: bool = False) -> None:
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
        orders = {"reference": EARLY_RECEIVE_ORDERS["abba"]} if qwen8b_reference else EARLY_RECEIVE_ORDERS
        for sequence, order in orders.items():
            phase = packet / sequence
            shutil.copytree(common, phase)
            plan = {key: value for key, value in source.items() if key not in ("prefillReadinessCrossover", "probeReceiptSha256")}
            plan.update(armOrder=order, calibrationOrder=["baseline", "routerOnly"],
                        routerBaseline=router, routerCandidate=router, engineBaseline=engine_baseline,
                        engineCandidate=engine_candidate, earlyReceiveCoreSha256=sha256(core), earlyReceiveSourcePlanSha256=source_sha)
            if holdout_load:
                plan.update(earlyReceiveLoadRps=EARLY_RECEIVE_HOLDOUT_LOAD, requests=holdout_requests(plan["requests"]))
            if qwen8b_reference:
                plan = reference_plan(plan)
                (phase / "model-metadata.sha256").write_text("".join(
                    f"{digest}  {name}\n" for name, digest in QWEN8B_METADATA.items()))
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--holdout-load", action="store_true")
    mode.add_argument("--qwen8b-reference", action="store_true")
    args = parser.parse_args()
    stage(args.source_plan, args.core_source, args.output, holdout_load=args.holdout_load,
          qwen8b_reference=args.qwen8b_reference)
