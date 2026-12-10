"""Stage the Qwen3-8B SGLang graph crossover after a qualified eager GPU reference."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .check_sglang_qwen8b_reference import verify as verify_reference
from .check_sglang_step_trace import manifest_bytes
from .prepare_sglang_qwen8b_holdout import CHECKPOINT
from .sglang_graph_smoke import CALIBRATION, ORDERS
from .sglang_qwen8b_holdout_contract import CAPTURE_SIZES, COMPACT_ENGINE, ENGINE, KIND, KV_TOKENS, MODEL, WINDOW_US, validate
from .vllm_nixl_receive_probe import patch_source


ROOT = Path(__file__).resolve().parents[1]
MEASURED = {"abba": "4095287", "baab": "4095289"}


def runtime_validation(raw):
    code = raw.decode()
    start = code.index("def validate_plan(plan: dict) -> None:")
    end = code.index("def start_observer(", start)
    code = (code[:start] + "def validate_plan(plan: dict) -> None:\n"
            "    from .sglang_qwen8b_holdout_contract import validate\n\n"
            "    validate(plan)\n\n\n" + code[end:])
    return patch_source(code, (("KV_TOKENS = 892_064", f"KV_TOKENS = {KV_TOKENS}"),), "sglang_graph_smoke.py")


def launch_script(raw):
    source = raw.decode().replace("/lustre/share/coreai_dlalgo_ci/artifacts/model/qwen_qwen3-0.6b/hf/hf-c1899de_orig",
                                  CHECKPOINT)
    config, = (line for line in source.splitlines() if '"$model/config.json"' in line)
    source = source.replace(config, '(cd "$model" && sha256sum --strict -c "$stage/model-inputs.sha256")')
    source = source.replace('cp "$stage/plan.json" "$stage/inputs.sha256" "$output/"',
                            'cp "$stage/plan.json" "$stage/inputs.sha256" "$stage/model-inputs.sha256" "$output/"')
    return source.replace("sha256sum plan.json inputs.sha256 input-sha256.txt",
                          "sha256sum plan.json inputs.sha256 model-inputs.sha256 input-sha256.txt").encode()


def order_files(base, reference_stage, reference, offers, sequence):
    measured_job = MEASURED[sequence]
    prior = json.loads((ROOT / "experiments/results" / f"gb300-sglang-compact-serving-{sequence}-{measured_job}.json").read_bytes())
    manifest = (base / "inputs.sha256").read_bytes()
    if sha256(manifest) != prior["inputsManifestSha256"]:
        raise ValueError("expected the previously measured compact serving packet")
    files = manifest_bytes(base, manifest)
    stock = json.loads(files["plan.json"])
    reference_plan = json.loads((reference_stage / "plan.json").read_bytes())
    if (sha256(files["plan.json"]) != prior["planSha256"] or stock["armOrder"] != ORDERS[sequence]
            or files["runtime-inputs.sha256"] != (reference_stage / "runtime-inputs.sha256").read_bytes()
            or stock["nativeCoreSha256"] != reference_plan["nativeCoreSha256"]
            or stock["referenceEngineVersion"] != reference_plan["referenceEngineVersion"]):
        raise ValueError("8B comparison and reference must share the measured SGLang image and Dynamo build")
    ref_bytes = json_bytes(reference)
    plan = {"schemaVersion": 1, "kind": "codesign-http-plan", "model": MODEL, "gpuCount": 2,
            "allocatedGpuCount": 4, "concurrency": 720, "windowUs": WINDOW_US,
            **{key: reference_plan[key] for key in ("ttftUs", "meanItlUs", "responseUs", "nativeCoreSha256",
                                                     "modelConfigSha256", "referenceEngineVersion")},
            "routerBaseline": "prefill-queue:off", "routerCandidate": "prefill-queue:off",
            "engineBaseline": ENGINE, "engineCandidate": COMPACT_ENGINE, "captureTokenIds": True,
            "calibrationOrder": CALIBRATION, "armOrder": ORDERS[sequence], "sglangDecodeGraph": True,
            "sglangCompactDecodeGraph": True, "sglangQwen8bCompactHoldout": True, "sglangKvPoolTokens": KV_TOKENS,
            "sglangDecodeCaptureSizes": CAPTURE_SIZES, "sglangRunnerSha256": stock["sglangRunnerSha256"],
            "referenceSlurmJobId": reference["slurmJobId"], "referenceReceiptSha256": sha256(ref_bytes),
            "frozenOffersSha256": reference["holdoutOffersSha256"], "requests": offers}
    validate(plan)
    files["plan.json"] = json_bytes(plan)
    files["reference-receipt.json"] = ref_bytes
    files["model-inputs.sha256"] = (reference_stage / "model-inputs.sha256").read_bytes()
    files["source-provenance.json"] = json_bytes({"measuredCompactSlurmJobId": measured_job,
                                                  "measuredCompactInputsSha256": sha256(manifest),
                                                  "referenceReceiptSha256": plan["referenceReceiptSha256"]})
    files["launch.sbatch"] = launch_script(files["launch.sbatch"])
    graph_runtime = "runner/experiments/sglang_graph_smoke.py"
    files[graph_runtime] = runtime_validation(files[graph_runtime])
    runtime = "runner/experiments/live_engine_codesign.py"
    files[runtime] = patch_source(files[runtime].decode(), (
        ('    return {**offer_fields(row), "status": status, "emittedTokens": len(output),',
         '    return {**offer_fields(row), "requestBodySha256": sha256(body),\n'
         '            "status": status, "emittedTokens": len(output),'),
    ), runtime)
    contract = "sglang_qwen8b_holdout_contract.py"
    files[f"runner/experiments/{contract}"] = (ROOT / "experiments" / contract).read_bytes()
    return files


def write_order(directory, files):
    directory.mkdir(mode=0o700)
    for name, raw in sorted(files.items()):
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        if path.suffix == ".py":
            compile(raw, name, "exec")
        if path.suffix == ".sbatch":
            subprocess.run(["bash", "-n", path], check=True, capture_output=True)
    manifest = "".join(f"{sha256(raw)}  {name}\n" for name, raw in sorted(files.items())).encode()
    (directory / "inputs.sha256").write_bytes(manifest)
    return {"planSha256": sha256(files["plan.json"]), "inputsManifestSha256": sha256(manifest)}


def stage(base, reference_stage, captures, manifest, job, output, lean):
    if output.exists():
        raise ValueError("use a fresh 8B comparison directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        check = work / "checked-reference"
        reference = verify_reference(captures, reference_stage, manifest, check, lean, job)
        if reference["status"] != "qualified":
            raise ValueError("the two isolated eager starts must match before staging any graph arms")
        offers = json.loads((check / "checked-holdout-offers.json").read_bytes())["offers"]
        packet = work / "comparison"
        packet.mkdir(mode=0o700)
        receipts = {seq: write_order(packet / seq, order_files(base / seq, reference_stage, reference, offers, seq))
                    for seq in ORDERS}
        result = {"kind": KIND + "-comparison-stage", "schemaVersion": 1, "referenceSlurmJobId": job,
                  "frozenOffersSha256": reference["holdoutOffersSha256"], "offersPerStart": len(offers),
                  "startsPerOrder": 6, "packets": receipts}
        (packet / "comparison-stage.json").write_bytes(json_bytes(result))
        packet.rename(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "reference-stage", "captures", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference-manifest-sha256", required=True)
    parser.add_argument("--reference-job-id", required=True)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    print(json_bytes(stage(args.base, args.reference_stage, args.captures, args.reference_manifest_sha256,
                           args.reference_job_id, args.output, args.lean)).decode(), end="")
