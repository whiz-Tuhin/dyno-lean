"""Seal the mixed-length Qwen3-8B SGLang holdout and its first GPU job."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .live_engine_codesign import request_body
from .prepare_early_receive import QWEN8B_METADATA, QWEN8B_WEIGHTS
from .prepare_sglang_graph_smoke import ROOT, baseline_files
from .vllm_nixl_receive_probe import patch_source


PANEL_SHA = "8a5fddc06085356dba884e06420d211f2fde68ebd56ddc94f9e1ce19ae1d3bd1"
LENGTHS = [64, 256, 263, 264, 265, 266, 512, 1024]
MODEL = "qwen3-8b-sglang-holdout"
CHECKPOINT = "/lustre/share/coreai_dlalgo_ci/artifacts/model/qwen_qwen3-8b/hf/hf-b968826_orig"
KV_TOKENS = 131072
WINDOW_US = 25_500_000
REFERENCE_WINDOW_US = 48_500_000
ENGINE = f"sglang-prefill-chunk:512/max-prefill-tokens:512/decode-cuda-graph:disabled/kv-tokens:{KV_TOKENS}"
COMPACT_ENGINE = ENGINE.replace("disabled", "full") + "/capture-bs:1,2,4,8,9,12,16"
REFERENCE_ARMS = {"baseline": "0", "routerOnly": "1"}
KIND = "gb300-sglang-qwen8b-compact-holdout"
SOURCE_RECEIPT = ROOT / "experiments/results/gb300-qwen8b-mixed-output-reference-4093646.json"


def body_seal(row):
    return {**row, "requestBodySha256": sha256(request_body(MODEL, row)),
            "inputTokenSha256": sha256(json_bytes(row["prompt"]))}


def workloads(source):
    raw = source.read_bytes()
    if sha256(raw) != PANEL_SHA:
        raise ValueError("expected the checked 48-prompt Qwen3-8B panel from GB300 job 4093646")
    rows = json.loads(raw)["requests"]
    if (Counter(len(row["prompt"]) for row in rows) != {length: 6 for length in LENGTHS}
            or len({tuple(row["prompt"]) for row in rows}) != 48 or len({row["id"] for row in rows}) != 48):
        raise ValueError("the mixed panel must contain six unique prompts per length")
    panel = []
    for length in LENGTHS:
        group = sorted((row for row in rows if len(row["prompt"]) == length), key=lambda row: row["id"])
        for index, row in enumerate(group):
            panel.append(body_seal({"id": row["id"], "prompt": row["prompt"], "outputTokens": 8 if index < 3 else 16}))

    schedule = []
    for epoch in range(24):
        clustered = (16, 18, 20)[epoch % 3]
        schedule.extend((epoch * 1_000_000 + position * 250, "cluster") for position in range(clustered))
        schedule.extend((epoch * 1_000_000 + 120_000 + position * 50_000, "tail") for position in range(30 - clustered))
    shuffled = [row for repetition in range(15) for row in sorted(panel, key=lambda row:
        sha256(f"sglang-qwen8b-burst-holdout-v1:{repetition}:{row['id']}".encode()))]
    offers = [{**row, "id": f"{index:04d}", "referenceId": row["id"], "arrivalUs": arrival, "stratum": stratum}
              for index, (row, (arrival, stratum)) in enumerate(zip(shuffled, schedule, strict=True))]
    if (Counter(row["stratum"] for row in offers) != {"cluster": 432, "tail": 288}
            or Counter((len(row["prompt"]), row["outputTokens"]) for row in offers)
            != {(length, tokens): 45 for length in LENGTHS for tokens in (8, 16)}
            or offers[-1]["arrivalUs"] != 23_570_000):
        raise ValueError("the generated offers differ from the declared mixed holdout")
    return panel, offers


def specialize_runner(raw):
    imports = "from dynosim.capture import json_bytes"
    worker = "    per_gpu = kv_blocks is not None or sglang_capacity is not None or topology is not None\n    devices ="
    validate = "    plan, digest = load_plan(args.plan)"
    return patch_source(raw.decode(), (
        (imports, imports + "\nfrom .sglang_decode_graph import decode_arguments"),
        ('    if args.disaggregation or arm not in ("routerOnly", "joint"):', '    if args.sglang_prefill_tokens is not None:'),
        (worker, "    worker = decode_arguments(worker, False, kv_pool_tokens=plan['sglangKvPoolTokens'])\n" + worker),
        ('            require_factors(plan, arm, runtime["router"], runtime["engine"])',
         f'            runtime["engine"] = {ENGINE!r}\n'
         '            runtime["referenceCudaDevice"] = common["CUDA_VISIBLE_DEVICES"]\n'
         '            if runtime["reportedKvBlocks"] != [8192]:\n'
         '                raise ValueError("SGLang did not register the sealed eager KV capacity")\n'
         '            require_factors(plan, arm, runtime["router"], runtime["engine"])'),
        ('    observed = [sample', '    metric_names.append("worker-0.log")\n    observed = [sample'),
        (validate, validate + f'''
    if (plan.get("sglangQwen8bEagerReference") is not True
            or (plan["model"], plan["gpuCount"], plan["allocatedGpuCount"], plan["windowUs"], plan["sglangKvPoolTokens"])
               != ({MODEL!r}, 1, 4, {REFERENCE_WINDOW_US}, {KV_TOKENS})
            or (args.base_budget, args.engine_budget, args.sglang_prefill_tokens, args.gpu_devices) != (512, 512, 512, "0")
            or (args.block_size, args.max_seqs, args.max_model_len, args.gpu_memory_utilization, args.warmup)
               != (16, 16, 4096, 0.35, 8)
            or args.disaggregation or args.split_role_budgets or args.arm_subset is not None):
        parser.error("expected the sealed single-worker Qwen3-8B eager reference")
'''.rstrip()),
        ("    launch_order = args.arm_subset or args.order", f"    launch_order = {list(REFERENCE_ARMS)!r}"),
        ('    for arm in args.order:\n        budget, kv_blocks = engine_settings(args, arm)',
         '    for arm in launch_order:\n        budget, kv_blocks = engine_settings(args, arm)'),
        ("engine_factor(budget, kv_blocks, sglang_capacity))", f"{ENGINE!r})"),
        ('    for arm in launch_order:\n        print(f"launching {arm}", flush=True)',
         '    if probe["engineVersion"] != "0.5.19":\n        raise ValueError("reference requires SGLang 0.5.19")\n'
         '    for arm in launch_order:\n        print(f"launching {arm}", flush=True)'),
        ('results[arm] = launch_arm(args, common, plan, digest, arm)',
         f'results[arm] = launch_arm(args, {{**common, "CUDA_VISIBLE_DEVICES": {REFERENCE_ARMS!r}[arm]}}, plan, digest, arm)'),
    ), "gb300_engine_codesign.py")


def specialize_capture(raw):
    return patch_source(raw.decode(), (
        ('    if plan["routerBaseline"] == plan["routerCandidate"] or plan["engineBaseline"] == plan["engineCandidate"]:',
         '    if not plan.get("sglangQwen8bEagerReference") and (plan["routerBaseline"] == plan["routerCandidate"]\n'
         '            or plan["engineBaseline"] == plan["engineCandidate"]):'),
        ('    return {**offer_fields(row), "status": status, "emittedTokens": len(output),',
         '    return {**offer_fields(row), "requestBodySha256": sha256(body),\n'
         '            "status": status, "emittedTokens": len(output),'),
    ), "live_engine_codesign.py")


def stage(base, source, output):
    if output.exists():
        raise ValueError("expected a fresh eager reference directory")
    panel, offers = workloads(source)
    checked = json.loads(SOURCE_RECEIPT.read_bytes())
    model = checked["modelFileDigests"]
    if (checked["planSha256"] != PANEL_SHA or checked["status"] != "qualified"
            or model.keys() != QWEN8B_METADATA.keys() | QWEN8B_WEIGHTS
            or any(model[name] != digest for name, digest in QWEN8B_METADATA.items())):
        raise ValueError("expected the checked Qwen3-8B model manifest")
    files = baseline_files(base)
    seed = json.loads(files["plan.json"])
    reference = {"schemaVersion": 1, "kind": "codesign-http-plan", "model": MODEL,
                 "gpuCount": 1, "allocatedGpuCount": 4, "windowUs": REFERENCE_WINDOW_US, "concurrency": 1,
                 "ttftUs": 150_000, "meanItlUs": 30_000, "responseUs": 400_000,
                 "routerBaseline": "prefill-queue:off", "routerCandidate": "prefill-queue:off",
                 "engineBaseline": ENGINE, "engineCandidate": COMPACT_ENGINE, "armOrder": seed["armOrder"],
                 "captureTokenIds": True, "nativeCoreSha256": seed["nativeCoreSha256"],
                 "modelConfigSha256": model["config.json"], "referenceEngineVersion": seed["referenceEngineVersion"],
                 "sglangQwen8bEagerReference": True, "sglangKvPoolTokens": KV_TOKENS,
                 "requests": [{**row, "arrivalUs": index * 1_000_000} for index, row in enumerate(panel)]}
    files["plan.json"] = json_bytes(reference)
    files["holdout-offers.json"] = json_bytes({"schemaVersion": 1, "kind": KIND + "-offers", "model": MODEL,
                                               "windowUs": WINDOW_US, "sourcePlanSha256": PANEL_SHA, "offers": offers})
    files["model-inputs.sha256"] = "".join(f"{digest}  {name}\n" for name, digest in sorted(model.items())).encode()
    launcher = "runner/experiments/gb300_engine_codesign.py"
    capture = "runner/experiments/live_engine_codesign.py"
    files[launcher] = specialize_runner(files[launcher])
    files[capture] = specialize_capture(files[capture])
    for name in ("sglang_decode_graph.py", "vllm_nixl_receive_probe.py"):
        files[f"runner/experiments/{name}"] = (ROOT / "experiments" / name).read_bytes()
    prefix, anchor, _ = files["launch.sbatch"].decode().partition('exec bash "$stage/engine.sbatch"')
    if not anchor:
        raise ValueError("expected the previously verified SGLang launch")
    prefix = prefix.replace("#SBATCH --time=00:08:00", "#SBATCH --time=00:16:00")
    prefix = prefix.replace("/lustre/share/coreai_dlalgo_ci/artifacts/model/qwen_qwen3-0.6b/hf/hf-c1899de_orig", CHECKPOINT)
    config, = (line for line in prefix.splitlines() if '"$model/config.json"' in line)
    prefix = prefix.replace(config, '(cd "$model" && sha256sum --strict -c "$stage/model-inputs.sha256")')
    files["launch.sbatch"] = (prefix + r'''export DYNO_LEAN_GB300_INPUT_MANIFEST="$stage/inputs.sha256"
bash "$stage/engine.sbatch" "$runtime_root" "$stage/runner" "$stage/plan.json" "$model" \
    --base-budget 512 --engine-budget 512 --sglang-prefill-tokens 512 --gpu-devices 0 \
    --order baseline engineOnly joint routerOnly
output="$runtime_root/codesign-$SLURM_JOB_ID"
cp "$stage/plan.json" "$stage/inputs.sha256" "$stage/model-inputs.sha256" "$output/"
(cd "$output" && sha256sum plan.json inputs.sha256 model-inputs.sha256 input-sha256.txt gpus.csv \
    arms/allocation.json arms/launch-receipt.json > trial.sha256)
''').encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        packet = Path(temp) / "packet"
        packet.mkdir(mode=0o700)
        for name, raw in files.items():
            path = packet / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            if path.suffix == ".py":
                compile(raw, name, "exec")
            if path.suffix == ".sbatch":
                subprocess.run(["bash", "-n", path], check=True, capture_output=True)
        manifest = "".join(f"{sha256(raw)}  {name}\n" for name, raw in sorted(files.items())).encode()
        (packet / "inputs.sha256").write_bytes(manifest)
        packet.rename(output)
    return {"kind": KIND + "-reference-stage", "schemaVersion": 1, "sourcePlanSha256": PANEL_SHA,
            "referencePlanSha256": sha256(files["plan.json"]), "holdoutOffersSha256": sha256(files["holdout-offers.json"]),
            "inputsManifestSha256": sha256(manifest), "referenceOffers": len(panel), "holdoutOffers": len(offers),
            "referenceCudaDevices": REFERENCE_ARMS, "windowUs": WINDOW_US, "kvTokensPerWorker": KV_TOKENS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json_bytes(stage(args.base, args.source, args.output)).decode(), end="")
