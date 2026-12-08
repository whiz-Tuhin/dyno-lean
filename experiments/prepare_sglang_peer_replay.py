"""Stage a one-peer substitution under the reproduced GB300 decode profiles."""

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .check_sglang_loaded_step_trace import check as check_loaded, pair as pair_loaded
from .check_sglang_step_trace import manifest_bytes
from .live_engine_codesign import request_body
from .prepare_sglang_loaded_step_trace import KNOWN_ALTERNATE
from .prepare_sglang_step_trace import BASE_LAUNCHER, ROOT, SOURCE_SHA256, WORKSPACE, patch_tp_worker
from .sglang_peer_replay import SWAPPED_SLOT, TARGET_SLOT, fingerprint
from .sglang_token_drift import checked_bytes
from .vllm_nixl_receive_probe import patch_source


LOADED_RUNS = {"abba": ("4094397", "b7a3eacc2f84b77d77f6b5b9b6a2cd51210a1384d1cf05486012a309dd3ef068"),
               "baab": ("4094398", "cbfc0b0c1bcc44d6fee4b7f3f5544285674f2da10c87a3ec2d8ea04dd76e3045")}
BURST_RUNS = {"abba": "de0f384f69ab902eccc1d0104effdd36f423ad8af5b9c3c0cdd380ee6dafea64",
              "baab": "771d628da93f4c4f019132f3bd7f026b2729df6b33e5bcf73b992db0e92f9663"}
RESULT_NAME = "gb300-sglang-loaded-step-trace-pair.json"
RESULT_SHA = "e2071b6cf73fc7a3989f867eb448d22fde45eb5d96f04c2b44cadced19b6a284"
SCHEDULER = "managers/scheduler.py"
TP_WORKER = "managers/tp_worker.py"
OFFER_ID = re.compile(r"request-(\d{2})-r\d{2}")
REPLACEMENT = "23"
REPEATS = 8


def verify_loaded_pair(state: Path, loaded_stages: Path) -> tuple[dict, dict, dict]:
    expected = json.loads(checked_bytes(state / RESULT_NAME, RESULT_SHA))
    order_files = []
    with TemporaryDirectory() as temporary:
        for sequence, (job_id, manifest) in LOADED_RUNS.items():
            captures = state / f"gb300-sglang-loaded-step-trace-{sequence}" / job_id / "captures"
            output = Path(temporary) / sequence
            check_loaded(captures, loaded_stages / sequence, manifest, job_id, ROOT / ".lake/build/bin/dyno-lean", output)
            order_files.append(output / "step-results.json")
        actual = pair_loaded(*order_files)
        if actual != {key: value for key, value in expected.items() if key != "status"}:
            raise ValueError("raw loaded captures do not reproduce the sealed drift and quality verdict")
        frozen = json.loads(order_files[1].read_bytes())["frozenTarget"]
    return actual, json.loads((loaded_stages / "baab/plan.json").read_bytes()), frozen


def peer_plan(pair: dict, original: dict, frozen: dict) -> dict:
    cases = pair["knownAlternateObservations"]
    if (len(cases) != 2 or any(case["jobId"] != "4094398" or case["firstDifferentGeneratedToken"] != 5
                              or case["tokenSha256"] != KNOWN_ALTERNATE for case in cases)):
        raise ValueError("the two recorded token-five alternate outputs are required")
    reference_order = ["11", "12", "13", "17", "18", "21", "22", "25", "26"]
    offers = {row["id"]: row for row in original["requests"]}
    vectors = {}
    templates = []
    for case in cases:
        step = case["fifthTokenStep"]
        order = [OFFER_ID.fullmatch(row["offerId"])[1] for row in step["members"]]
        positions = [row["generatedTokenPosition"] for row in step["members"]]
        first = positions[0]
        if (order != reference_order or step["logicalBatchSize"] != 9 or step["actualGraphBucket"] != 12
                or step["replayMode"] != "FULL" or first not in (7, 8)
                or positions != [first] * 3 + [5, 5, 3, 3, 2, 2]):
            raise ValueError("actual loaded batches differ from the intended ordered profiles")
        for ordinal, member in zip(order, step["members"], strict=True):
            row = offers[member["offerId"]]
            previous = vectors.setdefault(ordinal, row)
            if any(previous[key] != row[key] for key in ("prompt", "outputTokens", "expectedTokenSha256")):
                raise ValueError("the loaded alternate outputs used different prompt bodies")
        templates.append({"jobId": case["jobId"], "arm": case["arm"], "offerId": case["offerId"],
                          "gpuUuid": case["gpuUuid"], "workerRank": case["workerRank"],
                          "ordinals": order, "positions": positions, "oldestPosition": first})
    if {template["oldestPosition"] for template in templates} != {7, 8} or reference_order[TARGET_SLOT] != "17":
        raise ValueError("missing a distinct traced decode profile or the exact frozen target")
    vectors[REPLACEMENT] = offers[f"request-{REPLACEMENT}-r00"]
    if len(vectors[REPLACEMENT]["prompt"]) != len(vectors[reference_order[SWAPPED_SLOT]]["prompt"]):
        raise ValueError("replacement changes the peer prompt length")
    vectors = {ordinal: {key: row[key] for key in ("prompt", "outputTokens", "expectedTokenSha256")} |
               {"promptSha256": fingerprint(row["prompt"]), "requestBodySha256": sha256(request_body(original["model"], row))}
               for ordinal, row in vectors.items()}
    warmups = {fingerprint(row["prompt"]) for row in original["requests"][:8]}
    fingerprints = {row["promptSha256"] for row in vectors.values()}
    if len(fingerprints) != len(vectors) or fingerprints & warmups or any(row["outputTokens"] != 8
                                                                         for row in vectors.values()):
        raise ValueError("controlled cohort must have distinct bodies disjoint from the warmup")
    if (vectors["17"]["promptSha256"] != frozen["promptSha256"]
            or vectors["17"]["expectedTokenSha256"] != frozen["referenceTokenSha256"]
            or fingerprint(frozen["referenceTokenIds"]) != frozen["referenceTokenSha256"]):
        raise ValueError("loaded target output and peer replay target differ")
    for start, end in ((0, 3), (3, 5), (5, 7), (7, 9)):
        if sum(len(vectors[ordinal]["prompt"]) for ordinal in reference_order[start:end]) > 512:
            raise ValueError("one admission group cannot fit the sealed SGLang prefill budget")
    waves = []
    for repeat in range(REPEATS):
        profiles = (7, 8) if repeat % 2 == 0 else (8, 7)
        for oldest in profiles:
            variants = ("original", "substitute") if (repeat + oldest) % 2 == 0 else ("substitute", "original")
            for variant in variants:
                order = reference_order.copy()
                if variant == "substitute":
                    order[SWAPPED_SLOT] = REPLACEMENT
                waves.append({"index": len(waves), "repeat": repeat, "variant": variant, "oldestPosition": oldest,
                              "ordinals": order, "positions": [oldest] * 3 + [5, 5, 3, 3, 2, 2]})
    return {
        "schemaVersion": 1, "kind": "sglang-peer-replay-plan", "model": original["model"], "vectors": vectors,
        "waves": waves, "templates": templates, "seedPairSha256": RESULT_SHA,
        "priorServingGate": pair["originalServingQuality"], "originalServingGate": pair["priorServingGate"],
        "knownAlternateTokenSha256": KNOWN_ALTERNATE, "logicalBatchSize": 9, "graphBucket": 12,
        "targetReferenceTokenIds": frozen["referenceTokenIds"],
        "targetSlot": TARGET_SLOT, "substitutedSlot": SWAPPED_SLOT, "oldPeerOrdinal": reference_order[SWAPPED_SLOT],
        "newPeerOrdinal": REPLACEMENT, "runtimeImageConfigSha256": original["modelConfigSha256"],
    }


def patch_native(files: dict[str, bytes], source: Path) -> tuple[str, str]:
    scheduler = checked_bytes(source / SCHEDULER, SOURCE_SHA256[SCHEDULER])
    tp = patch_tp_worker(checked_bytes(source / TP_WORKER, SOURCE_SHA256[TP_WORKER]))
    if tp != files["sglang-tp-worker.py"]:
        raise ValueError("TP worker is not the pinned observer from the checked native diagnostic")
    files["sglang-scheduler.py"] = patch_source(scheduler.decode(), (
        ("import torch\n",
         "import torch\nfrom experiments import sglang_peer_replay as _dyno_peers, sglang_step_trace as _dyno_steps\n"),
        ("    def process_input_requests(self, recv_reqs: List):\n",
         "    def process_input_requests(self, recv_reqs: List):\n"
         "        recv_reqs = _dyno_peers.schedule(recv_reqs, TokenizedGenerateReqInput,\n"
         "                                         BatchTokenizedGenerateReqInput, is_health_check_generate_req,\n"
         "                                         measuring=_dyno_steps.peer_window_active())\n"),
    ), SCHEDULER)
    witness = "            _dyno_steps.record(torch, self.model_runner, batch, forward_batch, out)\n"
    files["sglang-tp-worker.py"] = patch_source(tp.decode(), (
        ("from experiments import sglang_step_trace as _dyno_steps\n",
         "from experiments import sglang_step_trace as _dyno_steps, sglang_peer_replay as _dyno_peers\n"),
        (witness, witness + "            _dyno_peers.observe_forward(batch, forward_batch)\n"),
    ), TP_WORKER)
    files["runner/experiments/sglang_step_trace.py"] += (
        b"\n\ndef peer_window_active() -> bool:\n"
        b"    return _rows is not None\n")
    return sha256(files["sglang-scheduler.py"]), sha256(files["sglang-tp-worker.py"])


def specialize_launcher(raw: bytes) -> bytes:
    old_capture = '''                burst = load_burst_plan(Path("/runner/step-diagnostic"), plan["sglangBurstManifestSha256"])
                captured = dict(schemaVersion=1, kind="sglang-decode-step-diagnostic-capture",
                                planSha256=digest, arm=arm, outcomes=run_pass(burst, port, arm))'''
    return patch_source(raw.decode(), (
        ("from .sglang_token_drift import load_burst_plan, run_pass",
         "from . import sglang_peer_replay as peer_replay"),
        ('                engine_env[step_trace.TRACE_ENV] = "1"',
         '                engine_env[step_trace.TRACE_ENV] = "1"\n'
         '                engine_env[peer_replay.REPLAY_ENV] = peer_replay.REPLAY_PATH'),
        (old_capture,
         '                cohort = peer_replay.load_plan(Path(peer_replay.REPLAY_PATH), plan["sglangPeerProgramSha256"])\n'
         '                captured = dict(schemaVersion=1, kind="sglang-peer-replay-capture",\n'
         '                                planSha256=digest, arm=arm, outcomes=peer_replay.run_client(cohort, port, arm))'),
        ('graph.FIFO_ENV, graph.OUTPUT_ENV, step_trace.TRACE_ENV):',
         'graph.FIFO_ENV, graph.OUTPUT_ENV, step_trace.TRACE_ENV, peer_replay.REPLAY_ENV):'),
        ('    allocation_path = args.output / "allocation.json"',
         '    actual_scheduler = file_sha256(Path(plan["sglangPeerSchedulerPath"]))\n'
         '    if actual_scheduler != plan["sglangPeerSchedulerSha256"]:\n'
         '        raise ValueError("mounted SGLang peer scheduler differs from the cohort stage")\n'
         '    allocation["sglangPeerSchedulerSha256"] = actual_scheduler\n'
         '    peer_replay.load_plan(Path(peer_replay.REPLAY_PATH), plan["sglangPeerProgramSha256"])\n'
         '    allocation_path = args.output / "allocation.json"'),
        ('"kind": "gb300-sglang-step-diagnostic-launch"', '"kind": "gb300-sglang-peer-replay-launch"'),
    ), BASE_LAUNCHER)


def stage_scripts(files: dict[str, bytes]) -> None:
    def inject(name: str, anchor: str, addition: str) -> None:
        text = files[name].decode()
        if text.count(anchor) != 1:
            raise ValueError(f"expected one anchor in pinned {name}")
        files[name] = text.replace(anchor, addition + anchor, 1).encode()

    inject("engine.sbatch", "nvidia-smi --query-gpu=",
           'test -f "$DYNO_LEAN_SGLANG_PEER_SCHEDULER"\n'
           'sha256sum "$DYNO_LEAN_SGLANG_PEER_SCHEDULER" >> "$output/input-sha256.txt"\n'
           f'mounts+=",$DYNO_LEAN_SGLANG_PEER_SCHEDULER:{WORKSPACE}/{SCHEDULER}:ro"\n')
    inject("launch.sbatch", 'bash "$stage/engine.sbatch"', 'export DYNO_LEAN_SGLANG_PEER_SCHEDULER="$stage/sglang-scheduler.py"\n')


def stage(state: Path, loaded_stages: Path, burst: Path, source: Path, output: Path, sequence: str) -> dict:
    if output.exists():
        raise ValueError("expected a new SGLang peer replay stage")
    pair, original, frozen = verify_loaded_pair(state, loaded_stages)
    program = peer_plan(pair, original, frozen)
    files = manifest_bytes(burst, checked_bytes(burst / "inputs.sha256", BURST_RUNS[sequence]))
    for name in tuple(files):
        if name.startswith("runner/step-diagnostic/") or name == "runner/experiments/sglang_token_drift.py":
            del files[name]
    files["runner/peer-replay.json"] = json_bytes(program)
    files["runner/experiments/sglang_peer_replay.py"] = (ROOT / "experiments/sglang_peer_replay.py").read_bytes()
    plan = json.loads(files["plan.json"])
    if plan["modelConfigSha256"] != program["runtimeImageConfigSha256"] or plan["sglangTraceSequence"] != sequence:
        raise ValueError("the seed and device diagnostic do not use the same pinned model and requested sequence")
    scheduler_sha, tp_sha = patch_native(files, source)
    plan.pop("sglangBurstManifestSha256")
    plan.update(sglangPeerProgramSha256=sha256(files["runner/peer-replay.json"]),
                sglangTraceTpWorkerSha256=tp_sha, sglangPeerSchedulerSha256=scheduler_sha,
                sglangPeerSchedulerPath=f"{WORKSPACE}/{SCHEDULER}")
    files["plan.json"] = json_bytes(plan)
    files[BASE_LAUNCHER] = specialize_launcher(files[BASE_LAUNCHER])
    provenance = json.loads(files["source-provenance.json"])
    provenance.update(seedLoadedPairSha256=RESULT_SHA, sourceDeviceStageManifestSha256=BURST_RUNS[sequence],
                      schedulerOverlaySha256=scheduler_sha, tpWorkerOverlaySha256=tp_sha)
    files["source-provenance.json"] = json_bytes(provenance)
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
    return {"output": str(output), "sequence": sequence, "inputsManifestSha256": sha256(manifest),
            "planSha256": sha256(files["plan.json"]), "wavesPerArm": len(program["waves"]),
            "offersPerArm": len(program["waves"]) * 9}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=ROOT / ".lake/agent-campaign")
    parser.add_argument("--loaded-stages", type=Path, default=ROOT / ".lake/gb300-sglang-loaded-step-trace")
    parser.add_argument("--burst", type=Path, required=True, help="checked single-GPU burst packet of this sequence")
    parser.add_argument("--source", type=Path, required=True, help="pinned SGLang files under sglang/srt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", choices=LOADED_RUNS, required=True)
    args = parser.parse_args()
    print(json_bytes(stage(args.state, args.loaded_stages, args.burst, args.source, args.output, args.sequence)).decode(), end="")
