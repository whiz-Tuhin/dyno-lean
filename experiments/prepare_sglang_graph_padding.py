"""Stage nine logical SGLang requests with either nine or twelve graph slots."""

import argparse
import ast
import bisect
from collections import Counter
import __future__
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from dynosim.capture import json_bytes, sha256
from .check_sglang_peer_replay import check as check_peer_replay
from .check_sglang_step_trace import manifest_bytes
from .prepare_sglang_step_trace import BASE_LAUNCHER, ROOT, SOURCE_SHA256
from .sglang_graph_padding import replay_bucket_for, sizes_for
from .sglang_graph_smoke import KV_TOKENS
from .sglang_token_drift import checked_bytes
from .vllm_nixl_receive_probe import patch_source


PEER_RUNS = {"abba": ("4094595", "d1ca0a242c3a03f0f069fd857b86bf80421b44be3fb3e368ed7876414f1d1c9e"),
             "baab": ("4094598", "360c01b3700b09c536373d39f46f5a1e6a2d431edd5eb2b460da5eb38239936f")}
PEER_PAIR = "gb300-sglang-peer-replay-pair.json"
PEER_PAIR_SHA = "fb12bdaf846b4e8477280e610b2e840bb9323ff2a58a8655e4ae6259805fdbb6"
BASE_RUNNER = "model_executor/runner/base_cuda_graph_runner.py"
DECODE_RUNNER = "model_executor/runner/decode_cuda_graph_runner.py"
ALIGNMENT = "utils/common.py"
GRAPH_SOURCES = {
    BASE_RUNNER: "03098df21a963d28f8075e0630a2bc1c356560449f9ca5f9e74dfb5f9892b7ed",
    DECODE_RUNNER: SOURCE_SHA256[DECODE_RUNNER],
    "model_executor/cuda_graph_config.py": "9f9250e3c4f9a36e6bd95aea9b57e76068b780ef38a6317c3b6240c0fcd3916d",
    "server_args.py": "204fe57ba81acc25b7badcabf3b4b741021767c91f1d64e0df949cb175464b7c",
    "model_executor/runner_backend/full_cuda_graph_backend.py":
        "85521714a91d4db345dab931eb99950a796d3ae2b57df457adf5ccb1627b1aec",
    ALIGNMENT: "86ba460333a7f80b0adf648d29fe2e7cda4d6c3886ebc55acb9bf6b0b2fa5e87",
    "arg_groups/overrides.py": "af4086d5c3bbfc8789d82b196240226785c104809c48cb1f9a24f6962cafe4ac",
}
ARMS = ("baseline", "engineOnly", "joint", "routerOnly")


def native_bucket_check(root: Path) -> dict:
    pinned = {name: checked_bytes(root / name, digest) for name, digest in GRAPH_SOURCES.items()}
    syntax = ast.parse(pinned[BASE_RUNNER])
    capture = next(node for node in syntax.body if isinstance(node, ast.FunctionDef)
                   and node.name == "get_batch_sizes_to_capture")
    cls = next(node for node in syntax.body if isinstance(node, ast.ClassDef) and node.name == "BaseCudaGraphRunner")
    bucket = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_pad_to_bucket")
    bucket.decorator_list = []
    names = {"get_cuda_graph_batch_size_alignment", "get_cuda_graph_max_batch_size", "ceil_align", "ceil_div"}
    sizing = [node for node in ast.parse(pinned[ALIGNMENT]).body
              if isinstance(node, ast.FunctionDef) and node.name in names]
    current = SimpleNamespace(
        graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(bs=None))),
        overlap=SimpleNamespace(enable_two_batch_overlap=False),
    )
    scope = {"bisect": bisect, "get_exec": lambda: current, "require_gathered_buffer": lambda: True,
             "get_parallel": lambda: SimpleNamespace(attn_tp_size=1, attn_cp_size=1),
             "get_flags": lambda: SimpleNamespace(capture=SimpleNamespace(enable_torch_compile=False))}
    exec(compile(ast.Module(body=[*sizing, capture, bucket], type_ignores=[]), BASE_RUNNER, "exec",
                 flags=__future__.annotations.compiler_flag), scope)
    support = {}
    for arm in ("baseline", "engineOnly"):
        capture_sizes = sizes_for(arm)
        current.graph.cuda_graph_config.decode.bs = capture_sizes
        retained, _ = scope[capture.name](SimpleNamespace(req_to_token_pool=SimpleNamespace(size=16)))
        chosen = scope[bucket.name](9, retained)
        if tuple(retained) != capture_sizes or chosen != replay_bucket_for(arm):
            raise ValueError("the exact pinned capture filter or selector does not yield the requested 9/12 comparison")
        support[arm] = {"requested": capture_sizes, "retained": retained, "logicalBatchSize": 9, "selectedSlots": chosen,
                        "alignment": scope["get_cuda_graph_batch_size_alignment"](), "requestPoolLimit": 16}
    return support


def seed_program(state: Path, peer_stages: Path, sequence: str) -> tuple[dict, dict]:
    prior = json.loads(checked_bytes(state / PEER_PAIR, PEER_PAIR_SHA))
    totals = Counter()
    for seq, (job, manifest) in PEER_RUNS.items():
        captures = state / f"gb300-sglang-peer-replay-{seq}" / job / "captures"
        results = check_peer_replay(captures, peer_stages / seq, manifest, job)
        if (results["programSha256"] != prior["programSha256"] or results["priorServingGate"] != prior["priorServingGate"]
                or results["originalServingGate"] != prior["originalServingGate"]):
            raise ValueError("rechecked peer replay differs from the sealed two-job prior")
        for panel in results["contrasts"]:
            for row in panel["matchedPrefixContrasts"]:
                totals[(panel["mode"], row["original"], row["substitute"])] += row["pairs"]
    expected = {("FULL", "known-alternate", "known-alternate"): 64, ("NONE", "exact", "exact"): 64}
    receipt = {(row["mode"], row["original"], row["substitute"]): row["pairs"] for row in prior["matchedPrefixContrasts"]}
    if dict(totals) != expected or receipt != expected:
        raise ValueError("the raw peer replay does not reproduce the declared 64 graph and 64 eager matched pairs")
    files = manifest_bytes(peer_stages / sequence, checked_bytes(
        peer_stages / sequence / "inputs.sha256", PEER_RUNS[sequence][1]))
    original = checked_bytes(peer_stages / sequence / "runner/peer-replay.json", prior["programSha256"])
    program = json.loads(original)
    waves = [wave for wave in program["waves"] if wave["variant"] == "original"]
    if len(waves) != 16 or {wave["oldestPosition"] for wave in waves} != {7, 8}:
        raise ValueError("padding comparison requires the 16 unchanged original peer cohorts")
    program["waves"] = [{**wave, "index": index} for index, wave in enumerate(waves)]
    active = {ordinal for wave in waves for ordinal in wave["ordinals"]}
    program["vectors"] = {ordinal: vector for ordinal, vector in program["vectors"].items() if ordinal in active}
    program["graphBucketsByArm"] = {arm: replay_bucket_for(arm) for arm in ARMS}
    program["captureSizesByArm"] = {arm: sizes_for(arm) for arm in ARMS}
    program["peerReplaySeed"] = {"slurmJobIds": prior["slurmJobIds"], "sha256": PEER_PAIR_SHA,
                                 "matchedPrefixContrasts": prior["matchedPrefixContrasts"]}
    return program, files


def factor(arm: str) -> str:
    sizes = ",".join(map(str, sizes_for(arm)))
    return f"sglang-prefill-chunk:512/max-prefill-tokens:512/decode-cuda-graph:full/kv-tokens:{KV_TOKENS}/capture-bs:{sizes}"


def patch_stage(files: dict[str, bytes]) -> None:
    graph = "runner/experiments/sglang_graph_smoke.py"
    original_factor = '''def engine_factor(arm: str) -> str:
    mode = "full" if candidate(arm) else "disabled"
    return f"sglang-prefill-chunk:512/max-prefill-tokens:512/decode-cuda-graph:{mode}/kv-tokens:{KV_TOKENS}"'''
    files[graph] = patch_source(files[graph].decode(), (
        (original_factor, '''def engine_factor(arm: str) -> str:
    from .sglang_graph_padding import sizes_for

    sizes = ",".join(map(str, sizes_for(arm)))
    return f"sglang-prefill-chunk:512/max-prefill-tokens:512/decode-cuda-graph:full/kv-tokens:{KV_TOKENS}/capture-bs:{sizes}"'''),
    ), graph)
    files[BASE_LAUNCHER] = patch_source(files[BASE_LAUNCHER].decode(), (
        ("from . import sglang_peer_replay as peer_replay",
         "from . import sglang_peer_replay as peer_replay\nfrom . import sglang_graph_padding as padding"),
        ('    worker = graph.decode_arguments(worker, graph_trial.candidate(arm), kv_pool_tokens=graph_trial.KV_TOKENS)',
         '    worker = padding.full_worker_arguments(worker, arm, graph_trial.KV_TOKENS)'),
        ('"kind": "gb300-sglang-peer-replay-launch"', '"kind": "gb300-sglang-graph-padding-launch"'),
        ('kind="sglang-peer-replay-capture"', 'kind="sglang-graph-padding-capture"'),
    ), BASE_LAUNCHER)
    trace = "runner/experiments/sglang_step_trace.py"
    files[trace] = patch_source(files[trace].decode(), (
        ('_worker_uuid = None\n\n\ndef snapshot', '_worker_uuid = None\n_native_capture_sizes = None\n\n\ndef snapshot'),
        ('    global _rows, _worker_uuid', '    global _rows, _worker_uuid, _native_capture_sizes'),
        ('"gpuUuid": _worker_uuid, "steps": _rows}',
         '"gpuUuid": _worker_uuid, "nativeDecodeCaptureSizes": _native_capture_sizes, "steps": _rows}'),
        ('        _worker_uuid = None\n    path =', '        _worker_uuid = None\n        _native_capture_sizes = None\n    path ='),
        ('    global _worker_uuid\n', '    global _worker_uuid, _native_capture_sizes\n'),
        ('            _worker_uuid = "GPU-" + uuid[1].lower()',
         '            _worker_uuid = "GPU-" + uuid[1].lower()\n'
         '            _native_capture_sizes = list(runner.decode_cuda_graph_runner.capture_bs)'),
        ('bucket not in CAPTURE_SIZES', 'bucket not in _native_capture_sizes'),
    ), trace)


def stage(state: Path, peer_stages: Path, source: Path, output: Path, sequence: str) -> dict:
    if output.exists():
        raise ValueError("expected a new graph-padding stage directory")
    native = native_bucket_check(source)
    program, files = seed_program(state, peer_stages, sequence)
    files["runner/peer-replay.json"] = json_bytes(program)
    files["runner/experiments/sglang_graph_padding.py"] = (ROOT / "experiments/sglang_graph_padding.py").read_bytes()
    plan = json.loads(files["plan.json"])
    if plan["sglangTraceSequence"] != sequence:
        raise ValueError("the archived launcher and requested reciprocal order differ")
    plan.update(sglangPeerProgramSha256=sha256(files["runner/peer-replay.json"]),
                engineBaseline=factor("baseline"), engineCandidate=factor("engineOnly"))
    files["plan.json"] = json_bytes(plan)
    patch_stage(files)
    provenance = json.loads(files["source-provenance.json"])
    provenance.update(paddingSeedPairSha256=PEER_PAIR_SHA, pinnedGraphSourceSha256=GRAPH_SOURCES,
                      pinnedCpuCaptureSelection=native)
    files["source-provenance.json"] = json_bytes(provenance)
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
            "planSha256": sha256(files["plan.json"]), "offersPerArm": len(program["waves"]) * 9}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=ROOT / ".lake/agent-campaign")
    parser.add_argument("--peer-stages", type=Path, default=ROOT / ".lake/gb300-sglang-peer-replay-v3")
    parser.add_argument("--source", type=Path, required=True, help="exact pinned SGLang image sources under sglang/srt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", choices=PEER_RUNS, required=True)
    args = parser.parse_args()
    print(json_bytes(stage(args.state, args.peer_stages, args.source, args.output, args.sequence)).decode(), end="")
