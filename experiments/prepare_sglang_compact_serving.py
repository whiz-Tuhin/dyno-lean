"""Stage full-load compact decode against the original isolated eager reference."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from . import sglang_decode_graph as graph
from .check_sglang_graph_padding import check as check_padding
from .check_sglang_step_trace import manifest_bytes
from .prepare_sglang_loaded import prompt_key, sglang_reference
from .prepare_sglang_loaded_step_trace import BASE_PACKETS
from .prepare_sglang_step_trace import GRAPH_OBSERVER, IMAGE_SHA256, ROOT
from .sglang_compact_serving import CAPTURE_SIZES, engine_factor, validate_plan
from .sglang_graph_smoke import ORDERS
from .sglang_token_drift import checked_bytes
from .vllm_nixl_receive_probe import patch_source


PADDING_RUNS = {"abba": ("4094734", "f3334a69364d437b1490318bed913e3d8ecd2f07baa4a4ca2ee163e2499a8f5a"),
                "baab": ("4094736", "b587d1d96bcf1585c1714f2a890368511f3aaa71de979b190433b869577260d3")}
PADDING_PAIR = "gb300-sglang-graph-padding-pair.json"
PADDING_PAIR_SHA256 = "c27a884e17c0d219bb6b906dd1016b67d5ff6f9ff6e980a4506609cd6d14e835"
REFERENCE_PLAN = ROOT / ".lake/live-transfer-6019ef/gb300-engine-codesign/sglang-sustained-48rps-native-reference.json"
REFERENCE_CAPTURES = ROOT / ".lake/agent-campaign/gb300-codesign/4081486-captures"


def verify_padding_seed(state: Path, stages: Path) -> dict:
    pair = json.loads(checked_bytes(state / PADDING_PAIR, PADDING_PAIR_SHA256))
    counts = Counter()
    for sequence, (job_id, manifest) in PADDING_RUNS.items():
        captured = state / f"gb300-sglang-graph-padding-{sequence}" / job_id / "captures"
        result = check_padding(captured, stages / sequence, manifest, job_id)
        if (result["programSha256"] != pair["programSha256"]
                or result["originalServingGate"] != pair["originalServingGate"]):
            raise ValueError("checked graph-padding source differs from the sealed device pair")
        for panel in result["matchedContrasts"]:
            for match in panel["matchedFullPrefixPairs"]:
                counts[(match["twelveSlots"], match["nineSlots"])] += match["pairs"]
    if (dict(counts) != {("known-alternate", "exact"): 64}
            or pair["slurmJobIds"] != [job for job, _ in PADDING_RUNS.values()]
            or pair["matchedFullPrefixPairs"] != [{"twelveSlots": "known-alternate", "nineSlots": "exact", "pairs": 64}]):
        raise ValueError("both checked padding orders must support the 64-pair compact replay treatment")
    return pair


def patch_runner(raw: bytes) -> bytes:
    constructor_arm = (
        "        if _dyno_graph.enabled and not self.is_draft_worker:\n"
        "            if (self.device != 'cuda' or self.ps.tp_size != 1 or self.ps.pp_size != 1\n"
        "                    or not self.spec_algorithm.is_none()):\n"
        "                raise RuntimeError('SGLang decode graph counters require a single-rank CUDA target')\n"
        "            _dyno_graph.arm(get_exec().graph.cuda_graph_config)\n"
    )
    graph_capture_end = "        self.graph_time_usage = capture.time_usage\n\n    def init_routed_experts_capturer"
    capture_arm = constructor_arm.replace("_dyno_graph.arm(get_exec().graph.cuda_graph_config)",
                                          "_dyno_graph.arm(get_exec().graph.cuda_graph_config,\n"
                                          "                            self.decode_cuda_graph_runner)")
    return patch_source(raw.decode(), (
        (constructor_arm, ""),
        (graph_capture_end, "        self.graph_time_usage = capture.time_usage\n" + capture_arm
         + "\n    def init_routed_experts_capturer"),
        ('            _dyno_graph.record(output.can_run_graph)',
         '            logical_size = forward_batch.batch_size\n'
         '            actual_bucket = 0\n'
         '            if output.can_run_graph:\n'
         '                decode_runner = self.decode_cuda_graph_runner\n'
         '                actual_bucket = decode_runner._replay_graph_key.size\n'
         '                if decode_runner.raw_bs != logical_size or decode_runner.bs != actual_bucket:\n'
         '                    raise RuntimeError("SGLang logical batch and actual replay key disagree")\n'
         '            _dyno_graph.record(logical_size, actual_bucket)'),
    ), "sglang-model-runner.py")


def patch_observer(raw: bytes) -> bytes:
    return patch_source(raw.decode(), (
        (f"CAPTURE_SIZES = {graph.CAPTURE_SIZES}", f"CAPTURE_SIZES = {CAPTURE_SIZES}"),
        ("def __init__(self, fifo: Path, output: Path, prefill: str, decode: str):",
         "def __init__(self, fifo: Path, output: Path, prefill: str, decode: str, native_capture_sizes: tuple):"),
        ("        self.counts = (0, 0)", "        self.shapes = {}\n"
         "        self.capture_sizes = native_capture_sizes"),
        ('            record = {"schemaVersion": 1, "workerPid": os.getpid(), "prefill": self.prefill, "decode": self.decode,\n'
         '                      "counts": dict(zip(MODES, self.counts, strict=True))}',
         '            snapshot = self.shapes.copy()\n'
         '            eager = sum(count for (_, bucket), count in snapshot.items() if bucket == 0)\n'
         '            record = {"schemaVersion": 1, "workerPid": os.getpid(), "prefill": self.prefill, "decode": self.decode,\n'
         '                      "counts": {"NONE": eager, "FULL": sum(snapshot.values()) - eager},\n'
         '                      "nativeCaptureSizes": self.capture_sizes, "decodeShapes": [\n'
         '                          {"logicalSize": logical, "actualGraphBucket": bucket or None, "steps": count}\n'
         '                          for (logical, bucket), count in sorted(snapshot.items())]}'),
        ("def arm(graph) -> None:", "def arm(graph, runner) -> None:"),
        ('    _counters = DecodeGraphCounters(Path(os.environ[FIFO_ENV]), Path(os.environ[OUTPUT_ENV]),\n'
         '                                    graph.prefill.backend, graph.decode.backend)',
         '    native_sizes = tuple(getattr(runner, "capture_bs", ()))\n'
         '    expected = CAPTURE_SIZES if graph.decode.backend == "full" else ()\n'
         '    if native_sizes != expected:\n'
         '        raise RuntimeError("native SGLang options did not create the exact compact graph list")\n'
         '    _counters = DecodeGraphCounters(Path(os.environ[FIFO_ENV]), Path(os.environ[OUTPUT_ENV]),\n'
         '                                    graph.prefill.backend, graph.decode.backend, native_sizes)'),
        ("def record(replayed: bool) -> None:", "def record(logical_size: int, actual_bucket: int) -> None:"),
        ("        eager, full = _counters.counts\n        _counters.counts = eager + (not replayed), full + replayed",
         "        if (not 1 <= logical_size <= 16 or (actual_bucket and\n"
         "                (actual_bucket not in _counters.capture_sizes or actual_bucket < logical_size))):\n"
         "            raise RuntimeError('SGLang measured shape exceeds the sealed worker bounds')\n"
         "        shape = (logical_size, actual_bucket)\n"
         "        _counters.shapes[shape] = _counters.shapes.get(shape, 0) + 1"),
    ), GRAPH_OBSERVER)


def patch_runtime_validation(raw: bytes) -> bytes:
    return patch_source(raw.decode(), (
        ('    return f"sglang-prefill-chunk:512/max-prefill-tokens:512/decode-cuda-graph:{mode}/kv-tokens:{KV_TOKENS}"',
         '    base = f"sglang-prefill-chunk:512/max-prefill-tokens:512/decode-cuda-graph:{mode}/kv-tokens:{KV_TOKENS}"\n'
         '    return base + "/capture-bs:" + ",".join(map(str, graph.CAPTURE_SIZES)) if candidate(arm) else base'),
        ('    if (plan.get("sglangDecodeGraph") is not True or plan.get("sglangKvPoolTokens") != KV_TOKENS',
         '    if (plan.get("sglangCompactDecodeGraph") is not True\n'
         '            or plan.get("sglangDecodeCaptureSizes") != list(graph.CAPTURE_SIZES)\n'
         '            or plan.get("sglangDecodeGraph") is not True or plan.get("sglangKvPoolTokens") != KV_TOKENS'),
    ), "runner/experiments/sglang_graph_smoke.py")


def stage(base: Path, original_runner: Path, output: Path, sequence: str, *, state: Path, padding_stages: Path,
          reference_plan: Path, reference_captures: Path) -> dict:
    if output.exists():
        raise ValueError("choose a new compact serving stage directory")
    old_job, base_manifest = BASE_PACKETS[sequence]
    files = manifest_bytes(base, checked_bytes(base / "inputs.sha256", base_manifest))
    old_plan = json.loads(files["plan.json"])
    old_plan_sha = sha256(files["plan.json"])
    if (old_plan["armOrder"] != ORDERS[sequence]
            or files["runtime-inputs.sha256"].splitlines()[0].split()[0].decode() != IMAGE_SHA256
            or graph.instrument_runner(original_runner) != files["sglang-model-runner.py"]):
        raise ValueError("compact serving requires the original pinned workload, image, and ModelRunner")
    reference, _, reference_seal = sglang_reference(reference_plan, reference_captures)
    keys = {prompt_key(offer) for offer in old_plan["requests"]}
    if (len(keys) != 48 or keys != reference.keys()
            or any(old_plan[key] != value for key, value in reference_seal.items())
            or any(offer["expectedTokenSha256"] != reference[prompt_key(offer)] for offer in old_plan["requests"])):
        raise ValueError("the frozen graph serving plan changed its independent eager outputs")
    prior = verify_padding_seed(state, padding_stages)
    files["sglang-model-runner.py"] = patch_runner(files["sglang-model-runner.py"])
    files[GRAPH_OBSERVER] = patch_observer(files[GRAPH_OBSERVER])
    smoke = "runner/experiments/sglang_graph_smoke.py"
    files[smoke] = patch_runtime_validation(files[smoke])
    plan = {**old_plan, "engineCandidate": engine_factor("engineOnly"), "sglangCompactDecodeGraph": True,
            "sglangDecodeCaptureSizes": list(CAPTURE_SIZES), "sglangRunnerSha256": sha256(files["sglang-model-runner.py"])}
    validate_plan(plan)
    files["plan.json"] = json_bytes(plan)
    files["source-provenance.json"] = json_bytes({
        "originalServingJob": old_job, "originalServingPlanSha256": old_plan_sha,
        "originalServingInputsSha256": base_manifest, "originalServingGate": prior["originalServingGate"],
        "referenceJob": old_plan["referenceSlurmJobId"], **reference_seal,
        "frozenRequestsSha256": sha256(json_bytes(old_plan["requests"])),
        "priorPaddingProbe": {"jobs": prior["slurmJobIds"], "sha256": PADDING_PAIR_SHA256,
                              "matchedFullPrefixPairs": prior["matchedFullPrefixPairs"]},
    })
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
    return {"sequence": sequence, "output": str(output), "planSha256": sha256(files["plan.json"]),
            "inputsManifestSha256": sha256(manifest), "frozenOffersPerArm": len(old_plan["requests"]),
            "starts": 6, "referenceJob": old_plan["referenceSlurmJobId"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="original two-worker graph stage for this order")
    parser.add_argument("--source", type=Path, required=True, help="exact pinned SGLang model_runner.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", choices=ORDERS, required=True)
    parser.add_argument("--state", type=Path, default=ROOT / ".lake/agent-campaign")
    parser.add_argument("--padding-stages", type=Path, default=ROOT / ".lake/gb300-sglang-graph-padding")
    parser.add_argument("--reference-plan", type=Path, default=REFERENCE_PLAN)
    parser.add_argument("--reference-captures", type=Path, default=REFERENCE_CAPTURES)
    args = parser.parse_args()
    print(json_bytes(stage(args.base, args.source, args.output, args.sequence, state=args.state,
                           padding_stages=args.padding_stages, reference_plan=args.reference_plan,
                           reference_captures=args.reference_captures)).decode(), end="")
