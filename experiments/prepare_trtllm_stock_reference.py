"""Build the all-stock TensorRT-LLM reference stability stage from checked source."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .collect_trtllm_prefill_overlap import MANIFEST_SHA, PLAN_SHA, REFERENCE_SHA, verify_staged_reference
from .campaign_serving import read

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".lake/agent-campaign"
SOURCE = STATE / "gb300-trtllm-prefill-overlap/4083469"
STOCK_KIND = "gb300-trtllm-stock-reference-stability"
PROBES = ["request-17-r00", "request-19-r00", "request-21-r00", "request-23-r00"]
SUSPECTS = [PROBES[0], PROBES[2]]
CACHE_DEFAULTS = dict(enable_block_reuse=True, enable_partial_reuse=True, copy_on_partial_reuse=True)
SOURCES = (
    "dynosim/__init__.py", "dynosim/capture.py", "experiments/live_http_ab.py",
    "experiments/live_transfer_worker.py", "experiments/live_engine_codesign.py",
    "experiments/gb300_handoff_metrics.py", "experiments/ops/trtllm_smoke/reference.py",
    "experiments/ops/trtllm_smoke/serve.py",
)


def build(stage: Path) -> dict:
    if any(stage.iterdir()):
        raise FileExistsError("stage must be empty")
    old_job = read(STATE / "gb300-trtllm-prefill-overlap.json")
    old = Path(old_job["staging"])
    raw, manifest = (old / "plan.json").read_bytes(), (old / "inputs.sha256").read_bytes()
    if sha256(raw) != PLAN_SHA or sha256(manifest) != MANIFEST_SHA:
        raise ValueError("the original 4083469 offer plan or manifest changed")
    plan = json.loads(raw)
    result = read(SOURCE / "checked/results.json")
    if (result["collection"] != "checked" or result["slurmJobId"] != "4083469"
            or result["planSha256"] != PLAN_SHA or result["referenceReceiptSha256"] != REFERENCE_SHA
            or result["status"] != "quality-regression" or result["sameRequestExactCompletions"] != 704):
        raise ValueError("the premise of the stock stability diagnostic changed")
    with TemporaryDirectory(dir=stage) as scratch:
        verify_staged_reference(old_job, STATE, Path(scratch))
    metrics = (SOURCE / "captures/A2/metrics-source.json").read_bytes()
    launch = read(SOURCE / "captures/launch.json")
    if (sha256(metrics) != launch["phases"]["A2"]["metrics-source.json"]
            or sha256((SOURCE / "captures/launch.json").read_bytes()) != result["nativeLaunchSha256"]):
        raise ValueError("the checked stock arm changed")

    for name in ("prefill-off.yaml", "decode.yaml"):
        shutil.copyfile(old / name, stage / name)
    plan["configSha256"] = {name: sha256((stage / name).read_bytes()) for name in ("prefill-off.yaml", "decode.yaml")}
    if (b"\ndisable_overlap_scheduler: true\n" not in (stage / "prefill-off.yaml").read_bytes()
            or b"\ndisable_overlap_scheduler: false\n" not in (stage / "decode.yaml").read_bytes()
            or any(b"enable_block_reuse" in (stage / name).read_bytes() for name in plan["configSha256"])):
        raise ValueError("stock role configs differ from the archived modes or expected cache defaults")
    plan.update(kind=STOCK_KIND, modeOrder=["A1", "A2", "A3", "A4"], modes={"A": "non_overlap"},
                sourceOverlapPlanSha256=PLAN_SHA, sourceOverlapSlurmJobId="4083469",
                sourceOverlapReceiptSha256=sha256((SOURCE / "checked/results.json").read_bytes()),
                postWindowProbeIds=PROBES, suspectProbeIds=SUSPECTS, cacheDefaults=CACHE_DEFAULTS,
                dynamoVersion=json.loads(metrics)["dynamoVersion"], nativeMetricsSourceSha256=sha256(metrics),
                stabilityPolicy={"minimumAlternateOffersPerPhase": 2, "minimumStockPhases": 2})
    if any(sum(row["id"] == probe and len(row["prompt"]) == 64 for row in plan["requests"]) != 1
           for probe in PROBES):
        raise ValueError("stock diagnostic probes drifted from the original short-prompt cases")
    data = json_bytes(plan)
    (stage / "plan.json").write_bytes(data)
    for name in ("check.py", "prefill_metrics.py"):
        shutil.copyfile(old / name, stage / name)
    shutil.copyfile(ROOT / "experiments/ops/trtllm_overlap/replay.py", stage / "replay.py")
    for name in ("launch.sbatch", "stock_replay.py", "stock_check.py", "fixture.py", "README.md"):
        shutil.copyfile(ROOT / "experiments/ops/trtllm_stock" / name, stage / name)
    for path in SOURCES:
        target = stage / "runner" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    manifest = "".join(f"{sha256(file.read_bytes())}  {file.relative_to(stage)}\n"
                       for file in sorted(stage.rglob("*")) if file.is_file()).encode()
    (stage / "inputs.sha256").write_bytes(manifest)
    return {"planSha256": sha256(data), "stageManifestSha256": sha256(manifest),
            "loadedOffersPerPhase": len(plan["requests"]), "stage": str(stage)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    args.stage.mkdir(parents=True, exist_ok=True)
    print(json.dumps(build(args.stage.resolve()), indent=2))


if __name__ == "__main__":
    main()
