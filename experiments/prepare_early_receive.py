"""Stage the sealed GB300 early-receive A/B experiment in both orders."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from . import vllm_decode_graph, vllm_token_production
from .campaign_loop import DEFAULT_STATE
from .graph_attribution import freeze_tail_offers
from .guarded_graph_workload import mixed_graph_prompts, shuffled_mixed_graph_offers
from .live_engine_codesign import (EARLY_RECEIVE_HOLDOUT_LOAD, EARLY_RECEIVE_ORDERS, EARLY_RECEIVE_QWEN8B_LOAD,
                                  FIXED_DECODE_LIMIT, SHA256, early_receive_factors, load_plan)
from .prepare_nixl_receive_diagnostic import ROOT, RUNNER_FILES, RUNTIME_FILES, SOURCE_PLAN
from .vllm_early_receive import compose_core
from .vllm_decode_gpu_trace import PROFILE_OFFERS, add_model_submission_markers
from .vllm_passive_handoff import instrument_worker
from .vllm_forward_events import instrument_runner
from .vllm_first_output import instrument_async_output


QWEN8B_MODEL = "qwen3-8b-codesign"
QWEN8B_REFERENCE_KIND = "gb300-qwen8b-early-receive-reference"
QWEN8B_METADATA = {
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model.safetensors.index.json": "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
}
QWEN8B_WEIGHTS = {f"model-{index:05d}-of-00005.safetensors" for index in range(1, 6)}
REFERENCE_INTERVAL_US = 500_000


def holdout_requests(source: list[dict]) -> list[dict]:
    count = 10 * EARLY_RECEIVE_HOLDOUT_LOAD
    offers = source + [{**row, "id": row["id"] + "-load96"} for row in source[:count - len(source)]]
    return [{**row, "arrivalUs": i * 1_000_000 // EARLY_RECEIVE_HOLDOUT_LOAD} for i, row in enumerate(offers)]


def reference_plan(plan: dict) -> dict:
    stripped = {key: value for key, value in plan.items() if key not in (
        "referenceCaptureSha256", "readinessPhaseReceiptSha256", "readinessSlurmJobId")}
    source = plan["requests"][:48]
    if plan.get("decodeGraphMixedWorkload"):
        source = mixed_graph_prompts(source)
    if len({(tuple(row["prompt"]), row["outputTokens"]) for row in source}) != 48:
        raise ValueError("the larger-model reference requires the 48 unique source prompts")
    requests = [{**{key: value for key, value in row.items() if key != "expectedTokenSha256"},
                 "arrivalUs": i * REFERENCE_INTERVAL_US} for i, row in enumerate(source)]
    return {**stripped, "model": QWEN8B_MODEL, "modelConfigSha256": QWEN8B_METADATA["config.json"],
            "earlyReceiveReference": True, "concurrency": 1, "requests": requests,
            "windowUs": (len(requests) + 1) * REFERENCE_INTERVAL_US}


def qwen8b_planned_load(plan: dict, reference_bytes: bytes) -> dict:
    receipt = json.loads(reference_bytes)
    files = receipt["modelFileDigests"]
    if (receipt["kind"] != QWEN8B_REFERENCE_KIND or receipt["status"] != "qualified" or receipt["model"] != QWEN8B_MODEL
            or any(files.get(name) != checksum for name, checksum in QWEN8B_METADATA.items())
            or files.keys() != QWEN8B_METADATA.keys() | QWEN8B_WEIGHTS
            or any(not isinstance(checksum, str) or not SHA256.fullmatch(checksum) for checksum in files.values())):
        raise ValueError("expected a qualified Qwen3-8B stock reference with all five weight shards")
    if receipt.get("decodeGraphMixedWorkload", False) is not plan.get("decodeGraphMixedWorkload", False):
        raise ValueError("Qwen3-8B eager reference belongs to a different workload cohort")
    if plan.get("decodeGraphMixedWorkload") and receipt.get("eagerContextTokens") != vllm_decode_graph.SERVICE_CONTEXT_TOKENS:
        raise ValueError("the mixed Qwen3-8B eager reference requires the stock context limit")
    isolated = reference_plan(plan)
    refs = []
    for prompt, old in zip(isolated["requests"], receipt["references"], strict=True):
        tokens = old["tokenIds"]
        if (prompt["id"] != old["offerId"] or sha256(json_bytes(prompt["prompt"])) != old["promptSha256"]
                or not isinstance(tokens, list) or len(tokens) != prompt["outputTokens"]
                or not SHA256.fullmatch(old["expectedTokenSha256"])
                or sha256(json_bytes(tokens)) != old["expectedTokenSha256"]):
            raise ValueError("larger-model reference does not match the sealed prompt and raw token sequence")
        refs.append({**prompt, "expectedTokenSha256": old["expectedTokenSha256"]})
    rate = EARLY_RECEIVE_QWEN8B_LOAD
    requests = []
    for index in range(rate * 10):
        repeat, position = divmod(index, len(refs))
        source = refs[position]
        requests.append({**source, "id": f"{source['id']}-load{rate}-repeat{repeat}", "arrivalUs": index * 1_000_000 // rate})
    return {**{key: value for key, value in isolated.items() if key != "earlyReceiveReference"},
            "concurrency": plan["concurrency"], "requests": requests, "windowUs": plan["windowUs"],
            "earlyReceiveLoadRps": rate, "earlyReceiveModelReferenceSha256": sha256(reference_bytes)}


def stage(source_plan: Path, core_source: Path, output: Path, *, holdout_load: bool = False,
          qwen8b_reference: bool = False, qwen8b_inputs: Path | None = None,
          decode_capacity: bool = False, fixed_decode_crossover: bool = False, stream_timing: bool = False,
          device_trace: bool = False, passive_handoff: Path | None = None, forward_events: Path | None = None,
          first_output: Path | None = None, priority_output: bool = False, graph_runner: Path | None = None,
          native_graph_attention: bool = False, graph_context_cap: int | None = None,
          graph_without_early_receive: bool = False, mixed_graph_workload: bool = False,
          graph_capture_bound: int | None = None, graph_model_state: Path | None = None,
          graph_batch_scheduler: Path | None = None, graph_ready_batches: bool = False,
          graph_attribution: Path | None = None, native_graph_attribution: Path | None = None,
          shuffled_length_offers: bool = False) -> None:
    source, source_sha = load_plan(source_plan)
    if source_sha != SOURCE_PLAN or output.exists():
        raise ValueError("expected the pinned 4082922 workload and a fresh staging directory")
    if forward_events is not None and passive_handoff is None:
        raise ValueError("forward events require the pinned passive handoff worker")
    if first_output is not None and forward_events is None:
        raise ValueError("first output requires the pinned forward runner")
    if graph_runner is not None and qwen8b_inputs is None:
        raise ValueError("decode graph comparison requires the qualified Qwen3-8B reference")
    if native_graph_attention and graph_runner is None:
        raise ValueError("native FlashInfer attention requires a sealed graph runner")
    if graph_context_cap is not None and (graph_runner is None or native_graph_attention):
        raise ValueError("the context cap test uses the original FlashInfer attention path")
    if mixed_graph_workload and not (qwen8b_reference or qwen8b_inputs is not None):
        raise ValueError("the mixed graph workload requires a Qwen3-8B reference stage or its qualified receipt")
    guarded = graph_capture_bound is not None
    if guarded != (graph_model_state is not None):
        raise ValueError("a guarded decode graph requires both a capture bound and the pinned model state source")
    if graph_batch_scheduler is not None and not guarded:
        raise ValueError("length batching requires the guarded graph comparison")
    if graph_ready_batches and graph_batch_scheduler is None:
        raise ValueError("ready-aware batching requires the pinned length scheduler source")
    if shuffled_length_offers and not graph_ready_batches:
        raise ValueError("the shuffled holdout compares the same strict and ready schedulers")
    if graph_attribution is not None and native_graph_attribution is not None:
        raise ValueError("choose either Torch profiling or native checkpoints")
    timing_source = native_graph_attribution or graph_attribution
    if timing_source is not None and (graph_context_cap != 272 or not graph_without_early_receive or qwen8b_reference
            or any((device_trace, passive_handoff, forward_events, first_output, priority_output, decode_capacity,
                    fixed_decode_crossover, stream_timing, mixed_graph_workload, holdout_load))):
        raise ValueError("graph attribution requires the isolated short-graph reference and its own timing probes")
    if guarded and (not mixed_graph_workload or not graph_without_early_receive or qwen8b_reference
                    or graph_runner is None or qwen8b_inputs is None or graph_context_cap is not None or native_graph_attention):
        raise ValueError("a guarded decode graph uses the mixed qualified reference, original attention, and early receive disabled")
    fixed_limit = FIXED_DECODE_LIMIT if any((fixed_decode_crossover, stream_timing, device_trace, passive_handoff,
                                           priority_output)) else None
    with TemporaryDirectory(dir=output.parent) as folder:
        common = Path(folder) / "common"
        common.mkdir()
        core = compose_core(core_source, capture_capacity=decode_capacity or fixed_limit is not None or timing_source is not None,
                            device_trace=device_trace or graph_attribution is not None,
                            passive_handoff=passive_handoff is not None,
                            first_output=first_output is not None, priority_output=priority_output)
        if graph_attribution is not None:
            core = vllm_token_production.instrument_core(core_source, core)
        if native_graph_attribution is not None:
            from . import vllm_native_token_timeline

            core = vllm_native_token_timeline.instrument_core(core_source, core)
        (common / "core.py").write_bytes(core)
        worker = instrument_worker(passive_handoff) if passive_handoff is not None else None
        if worker is not None:
            (common / "base_worker.py").write_bytes(worker)
        runner = instrument_runner(forward_events) if forward_events is not None else None
        if runner is not None:
            (common / "model_runner.py").write_bytes(runner)
        graph = vllm_decode_graph.instrument_runner(graph_runner, guarded=guarded) if graph_runner is not None else None
        if graph_attribution is not None:
            graph = add_model_submission_markers(graph, graph_runner.name)
            graph = vllm_token_production.instrument_runner(graph_runner, graph)
        if native_graph_attribution is not None:
            graph = vllm_native_token_timeline.instrument_runner(graph_runner, graph)
        if graph is not None:
            (common / "graph_model_runner.py").write_bytes(graph)
        graph_state = vllm_decode_graph.instrument_model_state(graph_model_state) if guarded else None
        if graph_state is not None:
            (common / "graph_model_state.py").write_bytes(graph_state)
        graph_scheduler = None
        if graph_batch_scheduler is not None:
            from .vllm_length_batch import instrument_scheduler

            graph_scheduler = instrument_scheduler(graph_batch_scheduler)
            (common / "graph_scheduler.py").write_bytes(graph_scheduler)
        output_runner = instrument_async_output(first_output) if first_output is not None else None
        if output_runner is not None:
            (common / "async_utils.py").write_bytes(output_runner)
        if timing_source is not None:
            overlay = vllm_native_token_timeline if native_graph_attribution is not None else vllm_token_production
            token_output = overlay.instrument_async_output(timing_source)
            (common / "token_async_utils.py").write_bytes(token_output)
        (common / "runtime-inputs.sha256").write_text("".join(
            f"{source['runtimeInputSha256'][key]}  {name}\n" for key, name in RUNTIME_FILES.items()))
        for name in (*RUNNER_FILES, "experiments/vllm_early_receive.py", "experiments/vllm_decode_gpu_trace.py",
                     "experiments/vllm_passive_handoff.py", "experiments/vllm_forward_events.py",
                     "experiments/vllm_first_output.py", "experiments/vllm_decode_graph.py"):
            target = common / "runner" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        for name, target in (("gb300_engine_codesign.sbatch", "engine.sbatch"), ("gb300_early_receive.sbatch", "launch.sbatch")):
            shutil.copyfile(ROOT / "experiments/ops" / name, common / target)
        if graph_scheduler is not None:
            name = "experiments/vllm_length_batch.py"
            shutil.copyfile(ROOT / name, common / "runner" / name)
        if timing_source is not None:
            name = "experiments/vllm_token_production.py"
            shutil.copyfile(ROOT / name, common / "runner" / name)
        if native_graph_attribution is not None:
            name = "experiments/vllm_native_token_timeline.py"
            shutil.copyfile(ROOT / name, common / "runner" / name)
        if shuffled_length_offers:
            name = "experiments/guarded_graph_workload.py"
            shutil.copyfile(ROOT / name, common / "runner" / name)
        packet = Path(folder) / "packet"
        packet.mkdir()
        variant = {"priority_trial": priority_output, "graph_trial": graph is not None,
                   "native_graph_attention": native_graph_attention, "graph_context_cap": graph_context_cap,
                   "graph_without_early_receive": graph_without_early_receive}
        if guarded:
            variant["graph_capture_bound"] = graph_capture_bound
        if graph_scheduler is not None:
            variant["graph_length_batches"] = True
            variant["graph_ready_batches"] = graph_ready_batches
        router, engine_baseline = early_receive_factors("baseline", decode_capacity, fixed_limit, **variant)
        _, engine_candidate = early_receive_factors("engineOnly", decode_capacity, fixed_limit, **variant)
        orders = {"reference": EARLY_RECEIVE_ORDERS["abba"]} if qwen8b_reference else EARLY_RECEIVE_ORDERS
        for sequence, order in orders.items():
            phase = packet / sequence
            shutil.copytree(common, phase)
            plan = {key: value for key, value in source.items() if key not in ("prefillReadinessCrossover", "probeReceiptSha256")}
            plan.update(armOrder=order, calibrationOrder=["baseline", "routerOnly"],
                        routerBaseline=router, routerCandidate=router, engineBaseline=engine_baseline,
                        engineCandidate=engine_candidate, earlyReceiveCoreSha256=sha256(core), earlyReceiveSourcePlanSha256=source_sha)
            if holdout_load or decode_capacity or fixed_limit is not None:
                plan.update(earlyReceiveLoadRps=EARLY_RECEIVE_HOLDOUT_LOAD, requests=holdout_requests(plan["requests"]))
            if decode_capacity:
                plan["earlyReceiveDecodeCapacity"] = True
            if fixed_limit is not None:
                plan["earlyReceiveFixedDecodeLimit"] = fixed_limit
            if priority_output:
                plan["earlyReceivePriorityTrial"] = True
            if stream_timing:
                plan["captureStreamDetails"] = True
            if device_trace:
                plan["earlyReceiveDeviceTrace"] = PROFILE_OFFERS
            if worker is not None:
                plan["earlyReceiveHandoffWorkerSha256"] = sha256(worker)
            if runner is not None:
                plan["earlyReceiveForwardRunnerSha256"] = sha256(runner)
            if output_runner is not None:
                plan["earlyReceiveFirstOutputSha256"] = sha256(output_runner)
            if graph is not None:
                plan["earlyReceiveGraphRunnerSha256"] = sha256(graph)
            if native_graph_attention:
                plan["earlyReceiveGraphNativeAttention"] = True
            if graph_context_cap is not None:
                plan["earlyReceiveGraphContextCap"] = graph_context_cap
            if graph_without_early_receive:
                plan["decodeGraphWithoutEarlyReceive"] = True
            if mixed_graph_workload:
                plan["decodeGraphMixedWorkload"] = True
            if graph_state is not None:
                plan["decodeGraphCaptureBound"] = graph_capture_bound
                plan["decodeGraphModelStateSha256"] = sha256(graph_state)
            if graph_scheduler is not None:
                plan["decodeGraphCohortSchedulerSha256"] = sha256(graph_scheduler)
            if graph_ready_batches:
                plan["decodeGraphReadyLengthBatches"] = True
            if qwen8b_reference:
                plan = reference_plan(plan)
            if qwen8b_inputs is not None:
                reference = qwen8b_inputs.read_bytes()
                plan = qwen8b_planned_load(plan, reference)
                (phase / "stock-output-reference.json").write_bytes(reference)
                (phase / "model-inputs-expected.sha256").write_text("".join(
                    f"{digest}  {name}\n" for name, digest in json.loads(reference)["modelFileDigests"].items()))
            if timing_source is not None:
                cohort = freeze_tail_offers(DEFAULT_STATE, ROOT / "experiments/results",
                                            [row["id"] for row in plan["requests"]])
                plan.update(captureStreamDetails=True, decodeGraphAttribution=cohort,
                            decodeGraphTokenOutputSha256=sha256(token_output))
            if native_graph_attribution is not None:
                plan["decodeGraphNativeCheckpoints"] = True
            if shuffled_length_offers:
                plan["requests"], plan["decodeGraphShuffledLengthOffers"] = shuffled_mixed_graph_offers(plan["requests"])
            if qwen8b_reference or qwen8b_inputs is not None:
                (phase / "model-metadata.sha256").write_text("".join(
                    f"{digest}  {name}\n" for name, digest in QWEN8B_METADATA.items()))
            (phase / "plan.json").write_bytes(json_bytes(plan))
            load_plan(phase / "plan.json")
            (phase / "order.txt").write_text("\n".join(order) + "\n")
            (phase / "inputs.sha256").write_text("".join(f"{sha256(path.read_bytes())}  {path.relative_to(phase)}\n"
                for path in sorted(phase.rglob("*")) if path.is_file()))
        packet.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source_plan", "core_source", "output"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--holdout-load", action="store_true")
    mode.add_argument("--qwen8b-reference", action="store_true")
    mode.add_argument("--qwen8b-inputs", type=Path)
    mode.add_argument("--decode-capacity", action="store_true")
    mode.add_argument("--fixed-decode-crossover", action="store_true")
    mode.add_argument("--stream-timing", action="store_true")
    mode.add_argument("--device-trace", action="store_true")
    mode.add_argument("--passive-handoff", type=Path, metavar="PINNED_BASE_WORKER")
    mode.add_argument("--priority-output", action="store_true")
    parser.add_argument("--forward-events", type=Path, metavar="PINNED_GPU_MODEL_RUNNER")
    parser.add_argument("--first-output", type=Path, metavar="PINNED_ASYNC_UTILS")
    parser.add_argument("--graph-runner", type=Path, metavar="PINNED_GPU_MODEL_RUNNER")
    parser.add_argument("--native-graph-attention", action="store_true")
    parser.add_argument("--graph-context-cap", type=int)
    parser.add_argument("--graph-without-early-receive", action="store_true")
    parser.add_argument("--graph-attribution", type=Path, metavar="PINNED_ASYNC_UTILS")
    parser.add_argument("--native-graph-attribution", type=Path, metavar="PINNED_ASYNC_UTILS")
    parser.add_argument("--mixed-graph-workload", action="store_true")
    parser.add_argument("--graph-capture-bound", type=int, metavar="TOKENS")
    parser.add_argument("--graph-model-state", type=Path, metavar="PINNED_DEFAULT_MODEL_STATE")
    parser.add_argument("--graph-batch-scheduler", type=Path, metavar="PINNED_SCHEDULER")
    parser.add_argument("--graph-ready-length-batches", action="store_true")
    parser.add_argument("--shuffle-length-offers", action="store_true")
    args = parser.parse_args()
    stage(args.source_plan, args.core_source, args.output, holdout_load=args.holdout_load,
          qwen8b_reference=args.qwen8b_reference, qwen8b_inputs=args.qwen8b_inputs, decode_capacity=args.decode_capacity,
          fixed_decode_crossover=args.fixed_decode_crossover, stream_timing=args.stream_timing,
          device_trace=args.device_trace, passive_handoff=args.passive_handoff, forward_events=args.forward_events,
          first_output=args.first_output, priority_output=args.priority_output, graph_runner=args.graph_runner,
          native_graph_attention=args.native_graph_attention, graph_context_cap=args.graph_context_cap,
          graph_without_early_receive=args.graph_without_early_receive, mixed_graph_workload=args.mixed_graph_workload,
          graph_capture_bound=args.graph_capture_bound, graph_model_state=args.graph_model_state,
          graph_batch_scheduler=args.graph_batch_scheduler, graph_ready_batches=args.graph_ready_length_batches,
          graph_attribution=args.graph_attribution, native_graph_attribution=args.native_graph_attribution,
          shuffled_length_offers=args.shuffle_length_offers)
