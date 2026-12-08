"""Stage a GPU-swapped, per-decode-step SGLang drift diagnostic."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .sglang_decode_graph import SOURCE_SHA256 as MODEL_RUNNER_SHA256, instrument_runner
from .sglang_token_drift import checked_bytes, load_burst_plan
from .vllm_nixl_receive_probe import patch_source


ROOT = Path(__file__).resolve().parents[1]
BASE_MANIFEST = "4184ceff6fd6905b8f24d5633c367f2b2f3d3b0cb9805b646c5cabd32056c863"
BURST_MANIFEST = "38645408cd0435dbbf0123db4f687766d43a7b3e01e80482b98598c34d4c41ff"
IMAGE = "dynamo-sglang-20260918-dyn20261009-pr15722-ft033.sqsh"
IMAGE_SHA256 = "c3ee78768ea6c2296581b620f57f81def82fd6035ea8b2f93f01f68a5138771e"
WORKSPACE = "/sgl-workspace/sglang/python/sglang/srt"
TP_WORKER = "managers/tp_worker.py"
SOURCE_SHA256 = {
    "model_executor/model_runner.py": MODEL_RUNNER_SHA256,
    "model_executor/forward_batch_info.py": "3210ef65a006211d17a642f75603d3929f24e2e12c2503baff6af978b90613b9",
    "model_executor/runner/decode_cuda_graph_runner.py": "4f9b185ed058b8a6fb1e1d803ab17840a618af5d5816e534fbcdb6f67878072d",
    "managers/scheduler.py": "3a12fdfb9c21571d8007ba60aedd7e84b67636583bac8243373c75d6a2ab324e",
    "managers/schedule_batch.py": "170f847aba6701d8d876a98c5edb8a66f188f5bc12fc30973596d132fcbb8c72",
    TP_WORKER: "f0ec1ac4f18dd9a550e95c67d567942884e999fd20b4c9ee40b10174fae2b360",
}
ORDERS = {"abba": ["baseline", "engineOnly", "joint", "routerOnly"],
          "baab": ["engineOnly", "baseline", "routerOnly", "joint"]}
GPU_FOR_ARM = {"baseline": "0", "engineOnly": "0", "joint": "1", "routerOnly": "1"}
BASE_LAUNCHER = "runner/experiments/gb300_engine_codesign.py"
GRAPH_OBSERVER = "runner/experiments/sglang_decode_graph.py"


def source_packet(base: Path) -> dict[str, bytes]:
    contents = {}
    for line in checked_bytes(base / "inputs.sha256", BASE_MANIFEST).decode().splitlines():
        digest, name = line.split(maxsplit=1)
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or name in contents:
            raise ValueError(f"invalid path in the sealed SGLang packet: {name}")
        contents[name] = checked_bytes(base / name, digest)
    if contents["runtime-inputs.sha256"].splitlines()[0].split()[0].decode() != IMAGE_SHA256:
        raise ValueError("unexpected SGLang image in the verified packet")
    return contents


def patch_tp_worker(raw: bytes) -> bytes:
    hook = "            logits_output, can_run_cuda_graph = out.logits_output, out.can_run_graph\n"
    return patch_source(raw.decode(), (
        ("import torch\n", "import torch\nfrom experiments import sglang_step_trace as _dyno_steps\n"),
        (hook, "            _dyno_steps.record(torch, self.model_runner, batch, forward_batch, out)\n" + hook),
    ), TP_WORKER)


def patch_graph_observer(raw: bytes) -> bytes:
    anchor = '            record = {"schemaVersion": 1, "workerPid": os.getpid()'
    return patch_source(raw.decode(), (
        (anchor, "            from . import sglang_step_trace as step_trace\n"
                 "            step_trace.snapshot(name, self.output)\n" + anchor),
    ), GRAPH_OBSERVER)


def patch_launcher(raw: bytes) -> bytes:
    arm_capture = '''                captured = capture(SimpleNamespace(arm=arm, port=port, router=runtime["router"],
                                                   engine=runtime["engine"]), plan, digest)'''
    capture_phase = '    calibration_dir = args.output / "calibration"'
    text = raw.decode()
    before, hit, after = text.partition(capture_phase)
    if not hit or capture_phase in after or '    results = {}\n    for arm in launch_order:' not in after:
        raise ValueError("expected the authenticated graph calibration block")
    text = before + '    results = {}\n    for arm in launch_order:' + after.split(
        '    results = {}\n    for arm in launch_order:', 1)[1]
    return patch_source(text, (
        ("from dynosim.capture import json_bytes",
         "from dynosim.capture import json_bytes\nfrom . import sglang_step_trace as step_trace\n"
         "from .sglang_token_drift import load_burst_plan, run_pass\n"),
        ('    expected_cards = plan["gpuCount"] if per_gpu else 1', '    expected_cards = 1'),
        ('    devices = common["CUDA_VISIBLE_DEVICES"].split(",") if per_gpu else [None]',
         '    devices = [plan["sglangTraceCudaDeviceForArm"][arm]]'),
        ('                observers.append(graph_trial.start_observer(output, rank, engine_env))',
         '                engine_env[step_trace.TRACE_ENV] = "1"\n'
         '                observers.append(graph_trial.start_observer(output, rank, engine_env))'),
        ('            runtime.update(frontendArgv=frontend, workerArgv=worker, warmupRequests=args.warmup)',
         '            graph_trial.worker_capacity(output / "worker-0.log")\n'
         '            if runtime["reportedKvBlocks"] != [graph_trial.KV_BLOCKS]:\n'
         '                raise ValueError("SGLang diagnostic KV cache differs from the pinned worker")\n'
         '            runtime.update(frontendArgv=frontend, workerArgv=worker, warmupRequests=args.warmup,\n'
         '                           cudaVisibleDevice=devices[0])'),
        (arm_capture,
         '                burst = load_burst_plan(Path("/runner/step-diagnostic"), plan["sglangBurstManifestSha256"])\n'
         '                captured = dict(schemaVersion=1, kind="sglang-decode-step-diagnostic-capture",\n'
         '                                planSha256=digest, arm=arm, outcomes=run_pass(burst, port, arm))'),
        ('    metric_names.extend(f"worker-{rank}.log" for rank in range(len(devices)))',
         '    metric_names.extend(("worker-0.log", "frontend.log", f"graph-rank-0/{step_trace.TRACE_NAME}"))'),
        ('    if "armOrder" in plan and args.order != plan["armOrder"]:',
         '    if args.order != plan["sglangTraceLaunchOrder"]:'),
        ('                "DYNO_LEAN_GB300_PROBE_RECEIPT", graph.FIFO_ENV, graph.OUTPUT_ENV):',
         '                "DYNO_LEAN_GB300_PROBE_RECEIPT", graph.FIFO_ENV, graph.OUTPUT_ENV, step_trace.TRACE_ENV):'),
        ('    allocation["sglangRunnerSha256"] = actual_observer',
         '    actual_tp = file_sha256(Path(plan["sglangTraceTpWorkerPath"]))\n'
         '    if actual_tp != plan["sglangTraceTpWorkerSha256"]:\n'
         '        raise ValueError("mounted SGLang membership observer differs from the sealed worker")\n'
         '    allocation.update(sglangRunnerSha256=actual_observer, sglangTraceTpWorkerSha256=actual_tp,\n'
         '                      sglangTraceCudaDeviceForArm=plan["sglangTraceCudaDeviceForArm"])'),
        ('"schemaVersion": 1, "kind": f"gb300-{backend}-codesign-launch", "planSha256": digest,',
         '"schemaVersion": 1, "kind": "gb300-sglang-step-diagnostic-launch", "planSha256": digest,'),
        ('        "calibrationLaunchSha256": file_sha256(calibration_receipt),\n'
         '        "calibrationStartNs": calibration_start, "calibrationEndNs": calibration_end,\n'
         '        "comparisonStartNs": comparison_start,\n', ''),
    ), BASE_LAUNCHER)


def patch_batch(files: dict[str, bytes], order: list[str]) -> None:
    def replace(filename: str, edits: tuple) -> None:
        script = files[filename].decode()
        for anchor, replacement in edits:
            if script.count(anchor) != 1:
                raise ValueError(f"expected one anchor in the pinned {filename} script")
            script = script.replace(anchor, replacement, 1)
        files[filename] = script.encode()

    engine = "engine.sbatch"
    replace(engine, (
        ("nvidia-smi --query-gpu=",
         'test -f "$DYNO_LEAN_SGLANG_TRACE_TP_WORKER"\n'
         'sha256sum "$DYNO_LEAN_SGLANG_TRACE_TP_WORKER" >> "$output/input-sha256.txt"\n'
         f'mounts+=",$DYNO_LEAN_SGLANG_TRACE_TP_WORKER:{WORKSPACE}/{TP_WORKER}:ro"\n'
         "nvidia-smi --query-gpu="),
    ))
    launch = "launch.sbatch"
    replace(launch, (
        ('export DYNO_LEAN_SGLANG_GRAPH_OBSERVER="$stage/sglang-model-runner.py"',
         'export DYNO_LEAN_SGLANG_GRAPH_OBSERVER="$stage/sglang-model-runner.py"\n'
         'export DYNO_LEAN_SGLANG_TRACE_TP_WORKER="$stage/sglang-tp-worker.py"'),
        ('--order baseline engineOnly joint routerOnly', f"--order {shlex.join(order)}"),
        ('  arms/launch-receipt.json arms/calibration/allocation.json arms/calibration/launch-receipt.json > trial.sha256)',
         '  arms/launch-receipt.json > trial.sha256)'),
    ))


def stage(base: Path, source: Path, burst: Path, output: Path, sequence: str) -> dict:
    if output.exists():
        raise ValueError("diagnostic output must be new")
    files = source_packet(base)
    pinned = {name: checked_bytes(source / name, digest) for name, digest in SOURCE_SHA256.items()}
    model_overlay = instrument_runner(source / "model_executor/model_runner.py")
    if model_overlay != files["sglang-model-runner.py"]:
        raise ValueError("exact pinned source did not reproduce the checked ModelRunner overlay")
    traced_worker = patch_tp_worker(pinned[TP_WORKER])
    burst_plan = load_burst_plan(burst, BURST_MANIFEST)
    plan = json.loads(files["plan.json"])
    if (burst_plan["engineVersion"] != plan["referenceEngineVersion"]
            or burst_plan["modelConfigSha256"] != plan["modelConfigSha256"]
            or burst_plan["eagerWorkerFactor"] != plan["engineBaseline"]
            or burst_plan["graphWorkerFactor"] != plan["engineCandidate"]):
        raise ValueError("burst differs from the checked model or worker factors")
    for name in ("audit.json", "burst-plan.json", "inputs.sha256"):
        files[f"runner/step-diagnostic/{name}"] = (burst / name).read_bytes()
    order = ORDERS[sequence]
    plan.update(sglangTraceSequence=sequence, sglangTraceLaunchOrder=order,
                sglangTraceCudaDeviceForArm=GPU_FOR_ARM, sglangBurstManifestSha256=BURST_MANIFEST,
                sglangTraceTpWorkerSha256=sha256(traced_worker), sglangTraceTpWorkerPath=f"{WORKSPACE}/{TP_WORKER}")
    files["plan.json"] = json_bytes(plan)
    files["sglang-tp-worker.py"] = traced_worker
    files[BASE_LAUNCHER] = patch_launcher(files[BASE_LAUNCHER])
    files[GRAPH_OBSERVER] = patch_graph_observer(files[GRAPH_OBSERVER])
    for module in ("sglang_step_trace.py", "sglang_token_drift.py"):
        files[f"runner/experiments/{module}"] = (ROOT / "experiments" / module).read_bytes()
    files["source-provenance.json"] = json_bytes({
        "baseInputsSha256": BASE_MANIFEST, "burstInputManifestSha256": BURST_MANIFEST,
        "image": IMAGE, "imageSha256": IMAGE_SHA256, "imageSourceRoot": WORKSPACE,
        "originalFileSha256": SOURCE_SHA256, "modelRunnerOverlaySha256": sha256(model_overlay),
        "tpWorkerOverlaySha256": sha256(traced_worker),
    })
    patch_batch(files, order)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        packet = Path(temporary) / "packet"
        packet.mkdir(mode=0o700)
        for name, raw in sorted(files.items()):
            path = packet / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(".py"):
                compile(raw, name, "exec")
            path.write_bytes(raw)
            if name.endswith(".sbatch"):
                subprocess.run(["bash", "-n", path], check=True, capture_output=True)
        manifest = "".join(f"{sha256(raw)}  {name}\n" for name, raw in sorted(files.items())).encode()
        (packet / "inputs.sha256").write_bytes(manifest)
        packet.rename(output)
    return {"order": order, "gpuForArm": GPU_FOR_ARM, "inputsManifestSha256": sha256(manifest),
            "planSha256": sha256(files["plan.json"]), "output": str(output)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="checked ABBA graph packet")
    parser.add_argument("--source", type=Path, required=True, help="pinned image source files under sglang/srt")
    parser.add_argument("--burst", type=Path, required=True, help="frozen 4093902/4093905 burst payload")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", choices=ORDERS, required=True)
    args = parser.parse_args()
    print(json_bytes(stage(args.base, args.source, args.burst, args.output, args.sequence)).decode(), end="")
