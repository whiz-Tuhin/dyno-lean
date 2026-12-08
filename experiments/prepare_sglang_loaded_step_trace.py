"""Attach the tested step trace to the exact two-worker SGLang crossover."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .check_sglang_step_trace import manifest_bytes
from .prepare_sglang_step_trace import (
    BASE_LAUNCHER, BASE_MANIFEST, BURST_MANIFEST, GRAPH_OBSERVER, IMAGE, IMAGE_SHA256, ROOT,
    SOURCE_SHA256, TP_WORKER, WORKSPACE, instrument_runner, patch_graph_observer, patch_tp_worker,
)
from .sglang_graph_smoke import ORDERS, validate_plan
from .sglang_token_drift import TARGET, checked_bytes, load_burst_plan
from .vllm_nixl_receive_probe import patch_source


BASE_PACKETS = {"abba": ("4093902", BASE_MANIFEST),
                "baab": ("4093905", "3a30fea69106bc11ec4e5a1014fad458902ba539cd96672f580849295f6b5e0e")}
BURST_STAGE_MANIFEST = "de0f384f69ab902eccc1d0104effdd36f423ad8af5b9c3c0cdd380ee6dafea64"
ORIGINAL_PAIR = "gb300-sglang-decode-graph-pair-4093902-4093905.json"
TRACE_INPUTS = "sglang-step-inputs.sha256"
STEP_MANIFEST = "sglang-step-trial.sha256"
KNOWN_ALTERNATE = "7cc12766ec43fd09419a9389c2f39480a2bf00c26693cb9a9c031f8e0f9b58e4"


def read_prior_evidence(sequence: str, expected_input: str) -> dict:
    job, _ = BASE_PACKETS[sequence]
    results = ROOT / "experiments/results"
    result = results / f"gb300-sglang-decode-graph-{sequence}-{job}.json"
    pair = results / ORIGINAL_PAIR
    burst = results / "gb300-sglang-step-trace-abba-4094222.json"
    original = json.loads(result.read_bytes())
    published_pair = json.loads(pair.read_bytes())
    if (original["planSha256"] != expected_input or original["slurmJobId"] != job
            or published_pair["slurmJobIds"] != [job_id for job_id, _ in BASE_PACKETS.values()]
            or published_pair["qualityClear"] is not False
            or json.loads(burst.read_bytes())["manifestSha256"] != BURST_STAGE_MANIFEST):
        raise ValueError("original drift or checked burst provenance differs")
    return {"originalJob": job, "originalOrderSha256": sha256(result.read_bytes()),
            "originalPair": {"file": ORIGINAL_PAIR, "sha256": sha256(pair.read_bytes()),
                             "status": published_pair["status"], "qualityClear": published_pair["qualityClear"]},
            "checkedObserverJob": "4094222", "checkedObserverResultSha256": sha256(burst.read_bytes())}


def specialize_launcher(raw: bytes, worker_sha: str) -> bytes:
    return patch_source(raw.decode(), (
        ("from dynosim.capture import json_bytes",
         "from dynosim.capture import json_bytes\nfrom . import sglang_step_trace as step_trace"),
        ('                observers.append(graph_trial.start_observer(output, rank, engine_env))',
         '                engine_env[step_trace.TRACE_ENV] = "1"\n'
         '                observers.append(graph_trial.start_observer(output, rank, engine_env))'),
        ('    metric_names.extend(f"worker-{rank}.log" for rank in range(len(devices)))',
         '    metric_names.append("frontend.log")\n'
         '    for rank in range(len(devices)):\n'
         '        metric_names.extend((f"worker-{rank}.log", f"graph-rank-{rank}/{step_trace.TRACE_NAME}"))'),
        ('                "DYNO_LEAN_GB300_PROBE_RECEIPT", graph.FIFO_ENV, graph.OUTPUT_ENV):',
         '                "DYNO_LEAN_GB300_PROBE_RECEIPT", graph.FIFO_ENV, graph.OUTPUT_ENV, step_trace.TRACE_ENV):'),
        ('    allocation["sglangRunnerSha256"] = actual_observer',
         f'    actual_tp = file_sha256(Path("{WORKSPACE}/{TP_WORKER}"))\n'
         f'    if actual_tp != "{worker_sha}":\n'
         '        raise ValueError("loaded step trace does not match the pinned SGLang TP worker")\n'
         '    allocation.update(sglangRunnerSha256=actual_observer, sglangTraceTpWorkerSha256=actual_tp)'),
    ), BASE_LAUNCHER)


def stage_scripts(files: dict[str, bytes]) -> None:
    def inject(name: str, anchor: str, addition: str) -> None:
        script = files[name].decode()
        if script.count(anchor) != 1:
            raise ValueError(f"expected one anchor in pinned {name}")
        files[name] = script.replace(anchor, addition + anchor, 1).encode()

    inject("engine.sbatch", "nvidia-smi --query-gpu=",
           'test -f "$DYNO_LEAN_SGLANG_TRACE_TP_WORKER"\n'
           f'sha256sum "$DYNO_LEAN_SGLANG_TRACE_TP_WORKER" > "$output/{TRACE_INPUTS}"\n'
           f'mounts+=",$DYNO_LEAN_SGLANG_TRACE_TP_WORKER:{WORKSPACE}/{TP_WORKER}:ro"\n')
    inject("launch.sbatch", 'bash "$stage/engine.sbatch"',
           'export DYNO_LEAN_SGLANG_TRACE_TP_WORKER="$stage/sglang-tp-worker.py"\n')
    files["launch.sbatch"] += b'\n' + (
        f'(cd "$output" && sha256sum trial.sha256 {TRACE_INPUTS} > {STEP_MANIFEST})\n').encode()


def stage(base: Path, source: Path, proven: Path, output: Path, sequence: str) -> dict:
    if output.exists():
        raise ValueError("expected a new continuous-trace staging path")
    _, base_digest = BASE_PACKETS[sequence]
    files = manifest_bytes(base, checked_bytes(base / "inputs.sha256", base_digest))
    if files["runtime-inputs.sha256"].splitlines()[0].split()[0].decode() != IMAGE_SHA256:
        raise ValueError("expected the original SGLang image")
    pinned = {name: checked_bytes(source / name, digest) for name, digest in SOURCE_SHA256.items()}
    original_plan = json.loads(files["plan.json"])
    plan_digest = sha256(files["plan.json"])
    validate_plan(original_plan)
    if original_plan["armOrder"] != ORDERS[sequence]:
        raise ValueError("requested order differs from the byte-identical source plan")
    prior = read_prior_evidence(sequence, plan_digest)
    already_exercised = manifest_bytes(proven, checked_bytes(proven / "inputs.sha256", BURST_STAGE_MANIFEST))
    burst = load_burst_plan(proven / "runner/step-diagnostic", BURST_MANIFEST)
    target = burst["vectors"][TARGET]
    matching = [offer for offer in original_plan["requests"] if offer["prompt"] == target["prompt"]]
    if (len(matching) != 15 or len(target["prompt"]) != 64 or target["outputTokens"] != 8
            or sha256(json_bytes(target["referenceTokenIds"])) != target["expectedTokenSha256"]
            or any(offer["expectedTokenSha256"] != target["expectedTokenSha256"] for offer in matching)):
        raise ValueError("the frozen burst prompt or reference differs from the original workload")
    tp = patch_tp_worker(pinned[TP_WORKER])
    step_module = (ROOT / "experiments/sglang_step_trace.py").read_bytes()
    graph_module = patch_graph_observer(files[GRAPH_OBSERVER])
    if (tp != already_exercised["sglang-tp-worker.py"]
            or step_module != already_exercised["runner/experiments/sglang_step_trace.py"]
            or graph_module != already_exercised[GRAPH_OBSERVER]
            or instrument_runner(source / "model_executor/model_runner.py") != files["sglang-model-runner.py"]
            or files["sglang-model-runner.py"] != already_exercised["sglang-model-runner.py"]):
        raise ValueError("continuous trial requires the exact same source-verified observer exercised by 4094222")
    tp_sha = sha256(tp)
    files.update({"sglang-tp-worker.py": tp, BASE_LAUNCHER: specialize_launcher(files[BASE_LAUNCHER], tp_sha),
                  GRAPH_OBSERVER: graph_module, "runner/experiments/sglang_step_trace.py": step_module})
    files["frozen-target.json"] = json_bytes({
        "offerIds": [offer["id"] for offer in matching],
        "promptSha256": sha256(json_bytes(target["prompt"])), "inputTokens": len(target["prompt"]),
        "referenceTokenIds": target["referenceTokenIds"], "referenceTokenSha256": target["expectedTokenSha256"],
        "knownAlternateTokenSha256": KNOWN_ALTERNATE,
    })
    files["source-provenance.json"] = json_bytes({
        **prior, "sequence": sequence, "baseInputsSha256": base_digest, "exactPlanSha256": plan_digest,
        "testedObserverStageSha256": BURST_STAGE_MANIFEST, "image": IMAGE, "imageSha256": IMAGE_SHA256,
        "imageSourceRoot": WORKSPACE, "originalFileSha256": SOURCE_SHA256, "tpWorkerOverlaySha256": tp_sha,
        "modelRunnerOverlaySha256": sha256(files["sglang-model-runner.py"]),
    })
    stage_scripts(files)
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
    return {"output": str(output), "sequence": sequence, "originalJob": prior["originalJob"],
            "inputsManifestSha256": sha256(manifest), "planSha256": plan_digest, "offersPerArm": 720}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="original checked SGLang graph stage for this order")
    parser.add_argument("--source", type=Path, required=True, help="six exact image source files under sglang/srt")
    parser.add_argument("--proven", type=Path, required=True, help="checked 4094222 ABBA burst stage")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", choices=ORDERS, required=True)
    args = parser.parse_args()
    print(json_bytes(stage(args.base, args.source, args.proven, args.output, args.sequence)).decode(), end="")
