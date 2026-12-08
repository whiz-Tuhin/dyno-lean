"""Seal the stock P512/D512 NIXL receive diagnostic on the checked 4082922 workload."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from . import vllm_kv_ready_probe, vllm_nixl_receive_probe
from .live_engine_codesign import load_plan


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PLAN = "f2461225768b39d16e7e7a39671e06997d2dcef3e8ffd683ae2d71d1e54e2cfe"
RUNTIME_FILES = {
    "image": "kvcr-runtime/vllm-v0.34.0-arm64-e40eb982.sqsh",
    "frontendWheel": "work/build-4079104/artifacts/ai_dynamo-1.8.0-py3-none-any.whl",
    "runtimeWheel": "work/build-4082306/artifacts/ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl",
}
RUNNER_FILES = (
    "dynosim/__init__.py", "dynosim/capture.py", "experiments/gb300_engine_codesign.py", "experiments/gb300_handoff_metrics.py",
    "experiments/live_engine_codesign.py", "experiments/live_http_ab.py", "experiments/live_transfer_worker.py",
    "experiments/vllm_kv_ready_probe.py", "experiments/vllm_nixl_receive_probe.py",
)


def stage(source_plan: Path, scheduler_source: Path, worker_source: Path, output: Path,
          core_source: Path | None = None, *, queue_phases: bool = False) -> dict:
    previous, source = load_plan(source_plan)
    if source != SOURCE_PLAN or output.exists():
        raise ValueError("expected the pinned 4082922 plan and a fresh output directory")
    with TemporaryDirectory(dir=output.parent) as directory:
        packet = Path(directory) / "packet"
        packet.mkdir()
        vllm_kv_ready_probe.prepare(scheduler_source, packet / "probe", core_receive=core_source is not None)
        vllm_nixl_receive_probe.prepare(worker_source, packet / "nixl", core_source, queue_phases=queue_phases)
        for path in (packet / "nixl").iterdir():
            path.rename(packet / "probe" / path.name)
        (packet / "nixl").rmdir()
        plan = {**previous, "prefillReadinessCrossover": False, "captureDecodeReadiness": True,
                "bufferDecodeReadiness": True, "handoffDiagnosticSourcePlanSha256": source,
                "engineBaseline": "vllm-decode-token-budget:512", "engineCandidate": "vllm-decode-token-budget:1024",
                "probeReceiptSha256": sha256((packet / "probe/probe-receipt.json").read_bytes()),
                "nixlReceiveProbeSha256": sha256((packet / "probe/nixl-probe-receipt.json").read_bytes())}
        if core_source is not None:
            plan["nixlCoreReceive"] = True
        if queue_phases:
            plan["nixlQueuePhases"] = True
        (packet / "plan.json").write_bytes(json_bytes(plan))
        load_plan(packet / "plan.json")
        (packet / "runtime-inputs.sha256").write_text("".join(
            f"{plan['runtimeInputSha256'][key]}  {name}\n" for key, name in RUNTIME_FILES.items()))
        for name in RUNNER_FILES:
            location = packet / "runner" / name
            location.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, location)
        for source_name, destination in (("gb300_engine_codesign.sbatch", "engine.sbatch"),
                                         ("gb300_nixl_receive.sbatch", "launch.sbatch")):
            shutil.copyfile(ROOT / "experiments/ops" / source_name, packet / destination)
        (packet / "inputs.sha256").write_text("".join(
            f"{sha256(path.read_bytes())}  {path.relative_to(packet)}\n" for path in sorted(packet.rglob("*")) if path.is_file()))
        packet.rename(output)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source_plan", "scheduler_source", "worker_source", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--core-source", type=Path)
    parser.add_argument("--queue-phases", action="store_true")
    args = parser.parse_args()
    stage(args.source_plan, args.scheduler_source, args.worker_source, args.output, args.core_source,
          queue_phases=args.queue_phases)
