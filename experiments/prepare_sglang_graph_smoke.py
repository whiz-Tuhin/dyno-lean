"""Stage a decode-only SGLang graph crossover from the checked GB300 packet."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from . import sglang_decode_graph as graph
from .live_engine_codesign import load_plan
from .sglang_graph_smoke import CALIBRATION, KV_TOKENS, ORDERS, engine_factor, validate_plan
from .vllm_nixl_receive_probe import patch_source


ROOT = Path(__file__).resolve().parents[1]
BASE_MANIFEST = "341c08df769dbe041bee86d2ff8310d3d9ae837c11956cc3a0bc1b926cfa7d91"
BASE_JOB = "4082976"
MOUNTED_RUNNER = graph.MODEL_RUNNER_PATH


def baseline_files(source: Path) -> dict[str, bytes]:
    manifest = (source / "inputs.sha256").read_bytes()
    if sha256(manifest) != BASE_MANIFEST:
        raise ValueError("expected the original checked GB300 SGLang seed packet")
    result = {}
    for line in manifest.decode().splitlines():
        checksum, name = line.split(maxsplit=1)
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or name in result:
            raise ValueError("invalid path in SGLang seed manifest")
        contents = (source / path).read_bytes()
        if sha256(contents) != checksum:
            raise ValueError(f"SGLang seed supplied different bytes for {name}")
        result[name] = contents
    return result


def specialize_launcher(raw: bytes) -> bytes:
    imports = "from dynosim.capture import json_bytes"
    queue = 'if args.disaggregation or arm not in ("routerOnly", "joint"):'
    worker = "    per_gpu = kv_blocks is not None or sglang_capacity is not None or topology is not None\n    devices ="
    rank = '                workers.append(stack.enter_context(process(worker_args, engine_env, output / f"worker-{rank}.log")))'
    before = "            stop = Event()"
    after = '            if topology is not None:\n                # The capture window stays fixed.'
    runtime = '            require_factors(plan, arm, runtime["router"], runtime["engine"])'
    validate = "    plan, digest = load_plan(args.plan)"
    factor = "engine_factor(budget, kv_blocks, sglang_capacity))"
    allocation = '    if plan.get("bufferDecodeReadiness") or block_probe_enabled:\n        allocation'
    launch = "    results = {}\n    for arm in launch_order:"
    receipt = '"allocationSha256": file_sha256(allocation_path), "arms": results,'
    return patch_source(raw.decode(), (
        (imports, imports + "\nfrom . import sglang_decode_graph as graph, sglang_graph_smoke as graph_trial"),
        (queue, "if args.sglang_prefill_tokens is not None or " + queue.removeprefix("if ")),
        (worker, "    worker = graph.decode_arguments(worker, graph_trial.candidate(arm), kv_pool_tokens=graph_trial.KV_TOKENS)\n" + worker),
        ("            role_commands = {}", "            role_commands = {}\n            observers = []"),
        (rank, "                observers.append(graph_trial.start_observer(output, rank, engine_env))\n" + rank),
        (runtime, '            runtime["engine"] = graph_trial.engine_factor(arm)\n' + runtime),
        (before, "            metric_names.extend(graph_trial.flush_observers(observers, graph.BEFORE, children))\n" + before),
        (after, "            metric_names.extend(graph_trial.flush_observers(observers, graph.AFTER, children))\n" + after),
        ("    observed = [sample", '    metric_names.extend(f"worker-{rank}.log" for rank in range(len(devices)))\n    observed = [sample'),
        (validate, validate + """
    graph_trial.validate_plan(plan)
    if ((args.base_budget, args.engine_budget, args.sglang_prefill_tokens, args.gpu_devices)
            != (512, 512, 512, "0,1") or args.disaggregation or args.split_role_budgets
            or args.queue_threshold_tokens is not None or args.arm_subset is not None
            or (args.block_size, args.max_seqs, args.max_model_len, args.gpu_memory_utilization, args.warmup)
               != (16, 16, 4096, 0.35, 8)):
        parser.error("this SGLang runner requires the sealed queue-off 512-token geometry")
""".rstrip()),
        (factor, "graph_trial.engine_factor(arm))"),
        ('                "DYNO_LEAN_GB300_PROBE_RECEIPT"):', '                "DYNO_LEAN_GB300_PROBE_RECEIPT", graph.FIFO_ENV, graph.OUTPUT_ENV):'),
        (allocation, '''    actual_observer = file_sha256(Path(graph.MODEL_RUNNER_PATH))
    if actual_observer != plan["sglangRunnerSha256"] or probe["engineVersion"] != plan["referenceEngineVersion"]:
        raise ValueError("SGLang graph smoke imported a different engine or graph observer")
    allocation["sglangRunnerSha256"] = actual_observer
''' + allocation),
        (launch, '''    calibration_dir = args.output / "calibration"
    calibration_dir.mkdir()
    calibration_args = SimpleNamespace(**{**vars(args), "output": calibration_dir})
    calibration_allocation = calibration_dir / "allocation.json"
    calibration_allocation.write_bytes(json_bytes({**allocation, "order": plan["calibrationOrder"]}))
    calibration_start = time.monotonic_ns()
    controls = {}
    for arm in plan["calibrationOrder"]:
        print(f"launching eager calibration {arm}", flush=True)
        controls[arm] = launch_arm(calibration_args, common, plan, digest, arm)
    calibration_end = time.monotonic_ns()
    calibration_receipt = calibration_dir / "launch-receipt.json"
    calibration_receipt.write_bytes(json_bytes({
        "schemaVersion": 1, "kind": f"gb300-{backend}-codesign-launch", "planSha256": digest,
        "allocationSha256": file_sha256(calibration_allocation), "arms": controls,
    }))
    comparison_start = time.monotonic_ns()
''' + launch),
        (receipt, receipt + '''
        "calibrationLaunchSha256": file_sha256(calibration_receipt),
        "calibrationStartNs": calibration_start, "calibrationEndNs": calibration_end,
        "comparisonStartNs": comparison_start,'''),
    ), "gb300_engine_codesign.py")


def specialize_engine(raw: bytes) -> bytes:
    source = raw.decode()
    anchor = "nvidia-smi --query-gpu="
    if source.count(anchor) != 1:
        raise ValueError("expected one GB300 container mount hook")
    return source.replace(anchor, f'''test -f "$DYNO_LEAN_SGLANG_GRAPH_OBSERVER"
sha256sum "$DYNO_LEAN_SGLANG_GRAPH_OBSERVER" >> "$output/input-sha256.txt"
mounts+=",$DYNO_LEAN_SGLANG_GRAPH_OBSERVER:{MOUNTED_RUNNER}:ro"
{anchor}''', 1).encode()


def specialize_batch(raw: bytes, order: list[str]) -> bytes:
    source = raw.decode()
    prefix, separator, _ = source.partition('exec bash "$stage/engine.sbatch"')
    if not separator:
        raise ValueError("expected the sealed SGLang batch invocation")
    prefix = prefix.replace("#SBATCH --time=00:08:00", "#SBATCH --time=00:16:00")
    return (prefix + r'''
export DYNO_LEAN_GB300_INPUT_MANIFEST="$stage/inputs.sha256"
export DYNO_LEAN_SGLANG_GRAPH_OBSERVER="$stage/sglang-model-runner.py"
bash "$stage/engine.sbatch" "$runtime_root" "$stage/runner" "$stage/plan.json" "$model" \
  --base-budget 512 --engine-budget 512 --sglang-prefill-tokens 512 \
  --gpu-devices 0,1 --order ''' + shlex.join(order) + r'''
output="$runtime_root/codesign-$SLURM_JOB_ID"
cp "$stage/plan.json" "$stage/inputs.sha256" "$output/"
(cd "$output" && sha256sum plan.json inputs.sha256 input-sha256.txt gpus.csv arms/allocation.json \
  arms/launch-receipt.json arms/calibration/allocation.json arms/calibration/launch-receipt.json > trial.sha256)
''').encode()


def stage(source: Path, model_runner: Path, output: Path, sequence: str) -> dict:
    if output.exists() or sequence not in ORDERS:
        raise ValueError("expected a fresh packet location and an ABBA or BAAB sequence")
    files = baseline_files(source)
    base, base_sha = load_plan(source / "plan.json")
    checked = json.loads((ROOT / "experiments/results" / f"gb300-sglang-loaded-{BASE_JOB}.json").read_bytes())
    if (checked["planSha256"] != base_sha or checked["leanVerdict"]["status"] != "accepted"
            or checked["gb300"]["engineVersion"] != "0.5.19"
            or checked["gb300"]["arms"]["engineOnly"]["reportedKvBlocks"] != [KV_TOKENS // 16] * 2
            or checked["arms"]["engineOnly"]["qualityMismatches"] != 0
            or checked["arms"]["engineOnly"]["completed"] != len(base["requests"])):
        raise ValueError("expected the checked 512-token SGLang baseline and same KV pool")
    order = ORDERS[sequence]
    instrumented = graph.instrument_runner(model_runner)
    plan = {**base, "routerCandidate": base["routerBaseline"], "engineBaseline": engine_factor("baseline"),
            "engineCandidate": engine_factor("engineOnly"), "armOrder": order, "calibrationOrder": CALIBRATION,
            "sglangDecodeGraph": True, "sglangKvPoolTokens": KV_TOKENS, "sglangRunnerSha256": sha256(instrumented),
            "sglangBaselinePlanSha256": base_sha}
    validate_plan(plan)
    files["plan.json"] = json_bytes(plan)
    files["sglang-model-runner.py"] = instrumented
    files["engine.sbatch"] = specialize_engine(files["engine.sbatch"])
    files["launch.sbatch"] = specialize_batch(files["launch.sbatch"], order)
    files["runner/experiments/gb300_engine_codesign.py"] = specialize_launcher(files["runner/experiments/gb300_engine_codesign.py"])
    load_name = "runner/experiments/live_engine_codesign.py"
    anchor = '    if plan["routerBaseline"] == plan["routerCandidate"] or plan["engineBaseline"] == plan["engineCandidate"]:'
    files[load_name] = patch_source(files[load_name].decode(), (
        (anchor, '    if plan.get("sglangDecodeGraph") is True:\n'
                 '        from .sglang_graph_smoke import validate_plan\n\n'
                 '        validate_plan(plan)\n'
                 '    el' + anchor.lstrip()),
    ), load_name)
    for name in ("sglang_decode_graph.py", "sglang_graph_smoke.py", "vllm_nixl_receive_probe.py"):
        files[f"runner/experiments/{name}"] = (ROOT / "experiments" / name).read_bytes()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        packet = Path(work) / "packet"
        packet.mkdir()
        for name, contents in files.items():
            path = packet / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(".py"):
                compile(contents, name, "exec")
            path.write_bytes(contents)
            if name.endswith(".sbatch"):
                subprocess.run(["bash", "-n", path], check=True, capture_output=True)
        manifest = "".join(f"{sha256(contents)}  {name}\n" for name, contents in sorted(files.items())).encode()
        (packet / "inputs.sha256").write_bytes(manifest)
        packet.rename(output)
    return {"sequence": sequence, "inputsManifestSha256": sha256(manifest), "planSha256": sha256(files["plan.json"]),
            "sglangObserverSha256": sha256(instrumented), "kvTokensPerWorker": KV_TOKENS, "offersPerArm": len(base["requests"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="original checked 4082976 staged packet")
    parser.add_argument("model_runner", type=Path, help="exact pinned SGLang model_runner.py")
    parser.add_argument("output", type=Path, help="fresh staging directory")
    parser.add_argument("--sequence", choices=ORDERS, required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.source, args.model_runner, args.output, args.sequence), sort_keys=True))
