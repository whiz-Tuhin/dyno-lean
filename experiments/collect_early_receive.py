"""Verify and collect the two matched GB300 EngineCore early-receive jobs."""

import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import json
from pathlib import Path
from statistics import mean
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from time import sleep
from types import SimpleNamespace

from dynosim.capture import json_bytes, sha256
from .campaign_loop import DEFAULT_STATE, ROOT, now, write_json
from .collect_conditional_length_holdout import RUNTIME, SSH, TERMINAL
from .graph_attribution import ArmTrace, compare_short_graph_attribution, measured_host_clock_envelope
from .live_engine_codesign import (DECODE_RUNNER_SLOTS, EARLY_RECEIVE_HOLDOUT_LOAD, EARLY_RECEIVE_ORDERS,
                                  EARLY_RECEIVE_QWEN8B_LOAD, PROBE_ON_ARMS, compare, graph_batch_policy, load_plan, metrics,
                                  request_body)
from .live_http_ab import percentile
from .prepare_nixl_receive_diagnostic import SOURCE_PLAN
from .vllm_decode_gpu_trace import RECEIPT as DEVICE_RECEIPT, summarize as summarize_device
from .vllm_decode_graph import FIELDS as GRAPH_MODES, SERVICE_CONTEXT_TOKENS, output_profile, paired_outputs
from .vllm_early_receive import AFTER as RECEIVE_AFTER, BEFORE as RECEIVE_BEFORE
from .check_handoff_isolation import frontend_trace
from .check_passive_handoff import check_phase as check_handoff_phase, compare_pairs as compare_handoff_pairs


PREFIX = "gb300-early-receive-"
QWEN8B_COHORT = PREFIX + "qwen8b-"
GRAPH_COHORT = PREFIX + "qwen8b-graph-"
NATIVE_GRAPH_COHORT = PREFIX + "qwen8b-native-graph-"
CONTEXT_GRAPH_COHORT = PREFIX + "qwen8b-context-graph-"
ISOLATED_GRAPH_COHORT = PREFIX + "qwen8b-isolated-graph-"
GRAPH_ATTRIBUTION_COHORT = PREFIX + "qwen8b-graph-attribution-"
NATIVE_CHECKPOINT_COHORT = PREFIX + "qwen8b-native-checkpoints-"
GRAPH_ATTRIBUTION_COHORTS = {GRAPH_ATTRIBUTION_COHORT, NATIVE_CHECKPOINT_COHORT}
GUARDED_GRAPH_COHORT = PREFIX + "qwen8b-guarded-graph-"
LENGTH_BATCH_COHORT = PREFIX + "qwen8b-length-batches-"
READY_LENGTH_BATCH_COHORT = PREFIX + "qwen8b-ready-length-batches-"
SHUFFLED_LENGTH_BATCH_COHORT = PREFIX + "qwen8b-shuffled-length-batches-"
READY_LENGTH_BATCH_COHORTS = {READY_LENGTH_BATCH_COHORT, SHUFFLED_LENGTH_BATCH_COHORT}
LENGTH_BATCH_COHORTS = {LENGTH_BATCH_COHORT, *READY_LENGTH_BATCH_COHORTS}
CONTEXT_GRAPH_COHORTS = {CONTEXT_GRAPH_COHORT, ISOLATED_GRAPH_COHORT, *GRAPH_ATTRIBUTION_COHORTS}
GUARDED_GRAPH_COHORTS = {GUARDED_GRAPH_COHORT, *LENGTH_BATCH_COHORTS}
GRAPH_COHORTS = {GRAPH_COHORT, NATIVE_GRAPH_COHORT, *GUARDED_GRAPH_COHORTS, *CONTEXT_GRAPH_COHORTS}
CAPACITY_COHORT = PREFIX + "capacity96-"
FIXED24_COHORT = PREFIX + "fixed24-"
STREAM_COHORT = PREFIX + "fixed24-stream-"
DEVICE_COHORT = PREFIX + "fixed24-device-"
PASSIVE_COHORT = PREFIX + "fixed24-passive-"
FORWARD_COHORT = PREFIX + "fixed24-forward-"
OUTPUT_COHORT = PREFIX + "fixed24-output-"
PRIORITY_COHORT = PREFIX + "fixed24-priority-"
COHORTS = {PREFIX: None, PREFIX + "load96-": EARLY_RECEIVE_HOLDOUT_LOAD, QWEN8B_COHORT: EARLY_RECEIVE_QWEN8B_LOAD,
           GRAPH_COHORT: EARLY_RECEIVE_QWEN8B_LOAD, NATIVE_GRAPH_COHORT: EARLY_RECEIVE_QWEN8B_LOAD,
           CONTEXT_GRAPH_COHORT: EARLY_RECEIVE_QWEN8B_LOAD, ISOLATED_GRAPH_COHORT: EARLY_RECEIVE_QWEN8B_LOAD,
           GRAPH_ATTRIBUTION_COHORT: EARLY_RECEIVE_QWEN8B_LOAD,
           NATIVE_CHECKPOINT_COHORT: EARLY_RECEIVE_QWEN8B_LOAD,
           GUARDED_GRAPH_COHORT: EARLY_RECEIVE_QWEN8B_LOAD, LENGTH_BATCH_COHORT: EARLY_RECEIVE_QWEN8B_LOAD,
           READY_LENGTH_BATCH_COHORT: EARLY_RECEIVE_QWEN8B_LOAD,
           SHUFFLED_LENGTH_BATCH_COHORT: EARLY_RECEIVE_QWEN8B_LOAD,
           CAPACITY_COHORT: EARLY_RECEIVE_HOLDOUT_LOAD, FIXED24_COHORT: EARLY_RECEIVE_HOLDOUT_LOAD,
           STREAM_COHORT: EARLY_RECEIVE_HOLDOUT_LOAD, DEVICE_COHORT: EARLY_RECEIVE_HOLDOUT_LOAD,
           PASSIVE_COHORT: EARLY_RECEIVE_HOLDOUT_LOAD, FORWARD_COHORT: EARLY_RECEIVE_HOLDOUT_LOAD,
           OUTPUT_COHORT: EARLY_RECEIVE_HOLDOUT_LOAD, PRIORITY_COHORT: EARLY_RECEIVE_HOLDOUT_LOAD}
TRIAL = {"plan.json", "inputs.sha256", "input-sha256.txt", "gpus.csv", "arms/allocation.json", "arms/launch-receipt.json"}
TAILS = ("ttftMs", "meanItlMs", "responseMs", "dispatchDelayMs")
PAIRS = (("baseline", "engineOnly"), ("routerOnly", "joint"))


def digest(path: Path) -> str:
    return sha256(path.read_bytes())


def guarded_graph_receipt(directory: Path, bound: int, modes: dict, candidate: bool,
                          output: Path, checker: Path, *, token_coverage: bool = False) -> dict:
    before, after = [json.loads((directory / name).read_bytes())["graphContext"]
                     for name in (RECEIVE_BEFORE, RECEIVE_AFTER)]
    calls = before["captureCalls"]
    if (any(row["bound"] != bound for row in (before, after)) or type(calls) is not int
            or calls < 0 or after["captureCalls"] != calls or bool(calls) != candidate
            or after["batches"][:len(before["batches"])] != before["batches"]):
        raise ValueError("the recorded graph context differs from the sealed capture and warmup")
    observed_modes = Counter()
    proof_batches = []
    oversized = mixed = 0
    scheduled_tokens = replayed_tokens = 0
    for mode, computed, scheduled in after["batches"][len(before["batches"]):]:
        if (mode not in GRAPH_MODES or not computed or len(computed) != len(scheduled)
                or any(type(old) is not int or type(new) is not int or old < 0 or new <= 0
                       or old + new > SERVICE_CONTEXT_TOKENS for old, new in zip(computed, scheduled, strict=True))):
            raise ValueError("invalid decode batch in the graph context evidence")
        fits = [old + new <= bound for old, new in zip(computed, scheduled, strict=True)]
        oversized += not all(fits)
        mixed += any(fits) and not all(fits)
        observed_modes[mode] += 1
        scheduled_tokens += sum(scheduled)
        if mode == "FULL":
            replayed_tokens += sum(scheduled)
        proof_batches.append({"replayed": mode == "FULL", "requests": [
            {"computedUpperBound": old, "scheduled": new} for old, new in zip(computed, scheduled, strict=True)]})
    if {mode: observed_modes[mode] for mode in GRAPH_MODES} != modes:
        raise ValueError("decode graph context trace does not account for every measured model forward")
    artifact = output / (directory.name + "-graph-context.json")
    artifact.write_bytes(json_bytes({"schemaVersion": 1, "kind": "decode-graph-context-bound",
                                     "captureContextTokens": bound, "batches": proof_batches}))
    checked = subprocess.run([checker, "check-decode-graph-bound", artifact], capture_output=True, timeout=15)
    verdict = json.loads(checked.stdout)
    if (checked.returncode, verdict["status"]) not in {(0, "accepted"), (1, "rejected")}:
        raise ValueError("Lean could not verify the captured context trace")
    return {"captureCalls": calls, "oversizedBatches": oversized, "mixedBatches": mixed,
            "forwardCount": len(proof_batches), "traceSha256": digest(artifact), "leanVerdict": verdict,
            **({"scheduledTokens": scheduled_tokens, "replayedTokens": replayed_tokens} if token_coverage else {})}


def length_batch_receipt(directory: Path, bound: int, enabled: bool, output: Path, checker: Path,
                         policy: str | None = None) -> dict:
    from .vllm_length_batch import ACTIVE_LIMIT

    before, after = [json.loads((directory / name).read_bytes())["lengthBatching"]
                     for name in (RECEIVE_BEFORE, RECEIVE_AFTER)]
    warmup = len(before["rows"])
    if (any(row["bound"] != bound or row["enabled"] is not enabled for row in (before, after))
            or after["rows"][:warmup] != before["rows"]):
        raise ValueError("the length-batching scheduler did not match its sealed arm")
    steps = after["rows"][warmup:]
    readiness = {}
    if policy is not None:
        keys = ("readyAttempts", "emptyReadyAttempts", "fallbackAttempts")
        for snapshot in (before, after):
            if snapshot["policy"] != policy or any(type(snapshot[key]) is not int or snapshot[key] < 0 for key in keys):
                raise ValueError("invalid scheduler policy or readiness counters")
        deltas = {key: after[key] - before[key] for key in keys}
        if (any(value < 0 for value in deltas.values())
                or any(deltas[key] > deltas["readyAttempts"] for key in keys[1:])
                or any(snapshot[key] > snapshot["readyAttempts"] for snapshot in (before, after) for key in keys[1:])
                or policy == "strict" and after["fallbackAttempts"]
                or any(type(row.get(key)) is not bool for row in steps for key in ("readyShort", "readyLong"))):
            raise ValueError("inconsistent length-batching readiness trace")
        if deltas["readyAttempts"] != deltas["emptyReadyAttempts"] + sum(
                row["readyShort"] or row["readyLong"] for row in steps):
            raise ValueError("readiness counters do not match the scheduler steps")
        readiness = {"policy": policy, **deltas}
    graph = json.loads((output / (directory.name + "-graph-context.json")).read_bytes())["batches"]
    if (len(steps) != len(graph) or any(front["step"] >= following["step"] for front, following in zip(steps, steps[1:]))
            or any(row["shortScheduled"] + row["longScheduled"] != len(batch["requests"])
                   for row, batch in zip(steps, graph, strict=True))):
        raise ValueError("the length-batching scheduler steps do not match the measured worker forwards")
    artifact = output / (directory.name + "-length-batches.json")
    artifact.write_bytes(json_bytes({"schemaVersion": 1, "kind": "decode-length-batches",
                                     "activeLimit": ACTIVE_LIMIT, "enabled": enabled, "steps": steps,
                                     **({"readyPolicy": policy == "ready"} if readiness else {})}))
    checked = subprocess.run([checker, "check-decode-length-batches", artifact], capture_output=True, timeout=15)
    verdict = json.loads(checked.stdout)
    if (checked.returncode, verdict["status"]) not in {(0, "accepted"), (1, "rejected")}:
        raise ValueError("Lean could not verify the captured length-batching scheduler trace")
    return {"enabled": enabled, "shortSteps": sum(row["shortScheduled"] > 0 for row in steps),
            "longSteps": sum(row["longScheduled"] > 0 for row in steps),
            "mixedSteps": sum(row["shortScheduled"] > 0 and row["longScheduled"] > 0 for row in steps),
            "traceSha256": digest(artifact), "leanVerdict": verdict, **readiness}


def stream_timing(rows: list[dict]) -> dict:
    completed = [row for row in rows if row["status"] == "completed"]

    def summarize(group: list[dict]) -> dict:
        gaps = defaultdict(list)
        multi_token_streams = 0
        for row in group:
            chunks = row["tokenChunks"]
            multi_token_streams += any(chunk["count"] > 1 for chunk in chunks)
            tokens = chunks[0]["count"]
            for previous, following in zip(chunks, chunks[1:]):
                gaps[tokens + 1].append((following["atUs"] - previous["atUs"]) * 1000)
                tokens += following["count"]
        return {"completed": len(group), "streamsWithMultiTokenChunks": multi_token_streams,
                "gapsByNextToken": {str(position): {"samples": len(values), "p50Ms": percentile(values, .50),
                                                  "p95Ms": percentile(values, .95)}
                                    for position, values in sorted(gaps.items())}}

    return {"fullWindow": summarize(completed),
            "steadyOffers": summarize([row for row in completed if 1_000_000 <= row["arrivalUs"] < 9_000_000])}


def first_token_crossings(plan: dict, observations: dict) -> list[dict]:
    offers = plan["requests"]
    prefix = plan["decodeGraphShuffledLengthOffers"]["fixedPrefixOffers"]
    threshold = plan["ttftUs"]
    comparisons = []
    for baseline, candidate in PAIRS:
        old, new = ({row["id"]: row for row in observations[name]} for name in (baseline, candidate))
        groups = defaultdict(Counter)
        for predecessor, offer in zip(offers[prefix - 1:-1], offers[prefix:], strict=True):
            key = len(predecessor["prompt"]), len(offer["prompt"])
            counts = groups[key]
            counts["offers"] += 1
            before, after = (row[offer["id"]]["firstTokenUs"] for row in (old, new))
            if before is None or after is None:
                counts["withoutPairedFirstToken"] += 1
                continue
            limit = offer["arrivalUs"] + threshold
            if before <= limit < after:
                counts["newMisses"] += 1
            if after <= limit < before:
                counts["recovered"] += 1
        comparisons.append({"baseline": baseline, "candidate": candidate, "ttftLimitUs": threshold,
                            "predecessorCells": [{"predecessorTokens": predecessor, "promptTokens": prompt,
                                                  **{field: counts[field] for field in
                                                     ("offers", "newMisses", "recovered", "withoutPairedFirstToken")}}
                                                 for (predecessor, prompt), counts in sorted(groups.items())]})
    return comparisons


def native_checkpoint_gaps(timing: dict, receipt: dict, client: list[dict], produced: list[dict],
                           tail: list[str], mode: str, *, include_forward_windows=False) -> dict:
    if (timing.get("kind") != "vllm-native-token-timeline" or timing.get("invalid") is not False
            or any(timing[key] != receipt[key] for key in ("enginePid", "produced", "dynamoRequestIdsByAttempt"))):
        raise ValueError(f"native checkpoint capture incomplete: {timing.get('error')}")
    batches = {row["batch"]: row for row in timing["batches"]}
    if len(batches) != len(timing["batches"]) or any(row["mode"] != mode for row in batches.values()):
        raise ValueError("duplicate native forward or unexpected decode mode")
    tokens = {row["id"]: [] for row in client}
    for row in produced:
        tokens[row["offerId"]].append(row)
    gaps = defaultdict(list)
    tail_paths = {}
    for row in client:
        output = tokens[row["id"]]
        native = [batches[token["batch"]] for token in output]
        if ([token["ordinal"] for token in output] != list(range(1, len(row["tokenIds"]) + 1))
                or len(output) != 8 or [token["tokenId"] for token in output] != row["tokenIds"]
                or any(a["batch"] >= b["batch"] for a, b in zip(native, native[1:]))):
            raise ValueError(f"native decode batches do not reproduce client offer {row['id']}")
        if row["id"] not in tail:
            continue
        if include_forward_windows:
            tail_paths[row["id"]] = {"offerId": row["id"], "tokenIds": row["tokenIds"],
                                     "batchIds": [step["batch"] for step in native]}
        gaps["client"].append((row["lastTokenUs"] - row["firstTokenUs"]) / 7)
        for name, key in (("modelCall", "modelCallBeginNs"), ("deviceForward", "deviceForwardBeginOffsetNs"),
                          ("deviceCopy", "deviceCopyCheckpointOffsetNs"), ("engineRetrieved", "engineRetrievedNs")):
            if any(a[key] >= b[key] for a, b in zip(native, native[1:])):
                raise ValueError(f"{name} checkpoints are out of order")
            gaps[name].append((native[-1][key] - native[0][key]) / 7000)
    if len(gaps["client"]) != len(tail):
        raise ValueError("native decode checkpoint coverage is incomplete on the fixed tail")
    result = {"coveredOffers": len(tokens), "tailOffers": len(tail), "batches": len(batches),
              "meanTailGapsUs": {key: mean(values) for key, values in gaps.items()}}
    if include_forward_windows:
        result["forwardWindows"] = {
            "steps": [{"batch": row["batch"], "beginNs": row["deviceForwardBeginOffsetNs"],
                       "endNs": row["deviceForwardEndOffsetNs"]} for row in batches.values()],
            "tail": [tail_paths[offer] for offer in tail],
        }
    return result


def graph_attribution_receipt(arms: Path, launch: dict, plan: dict, *, include_native_windows=False) -> dict:
    from .vllm_token_production import FILE, join_offer_ids
    from .vllm_native_token_timeline import FILE as NATIVE_TIMELINE

    offers = {row["id"]: row for row in plan["requests"]}
    tail = plan["decodeGraphAttribution"]["tailOffers"]
    checkpoints = plan.get("decodeGraphNativeCheckpoints", False)
    trace_file = NATIVE_TIMELINE if checkpoints else DEVICE_RECEIPT
    native_observations, clock_bounds, sources = [], {}, {}
    native_results = {}
    for arm in ("baseline", "engineOnly"):
        folder = arms / arm
        expected = launch["arms"][arm]["files"]
        names = ("capture.json", trace_file, FILE, "frontend-request")
        sources[arm] = {}
        for name in names:
            checksum = digest(folder / name)
            if expected.get(name) != checksum:
                raise ValueError(f"{arm} attribution input {name} differs from its launch receipt")
            sources[arm][name] = checksum
        timing = json.loads((folder / trace_file).read_bytes())
        if not checkpoints and timing.get("kind") != "vllm-decode-device-trace":
            raise ValueError(f"{arm} profiler capture incomplete: {timing.get('error')}")
        receipt = json.loads((folder / FILE).read_bytes())
        client = json.loads((folder / "capture.json").read_bytes())["outcomes"]
        for row in client:
            request = offers[row["id"]]
            if (row["requestBodySha256"] != sha256(request_body(plan["model"], request))
                    or row["tokenSha256"] != request["expectedTokenSha256"]):
                raise ValueError(f"{arm} request or exact output differs from its sealed reference")
        frontend, _ = frontend_trace(folder / "frontend-request", offers)
        mapped = {row["request_id"]: offer for offer, row in frontend.items()}
        if len(mapped) != len(offers):
            raise ValueError(f"{arm} frontend request-to-offer mapping is incomplete")
        produced = join_offer_ids(receipt, mapped)
        if checkpoints:
            native_results[arm] = native_checkpoint_gaps(timing, receipt, client, produced, tail,
                                                        "EAGER" if arm == "baseline" else "FULL",
                                                        include_forward_windows=include_native_windows)
            continue
        batches = [{**row, "members": [[attempt, mapped.get(request), scheduled]
                                       for attempt, request, scheduled in row["members"]]}
                   for row in timing["batches"]]
        clock_bounds[arm] = measured_host_clock_envelope(timing["hostClockAnchors"], batches)
        native_observations.append(ArmTrace(client, batches, produced))
    if checkpoints:
        eager, graph = (native_results[name]["meanTailGapsUs"] for name in ("baseline", "engineOnly"))
        return {"status": "checked", "sources": sources, "fixedTailOffers": tail, "checkpoints": native_results,
                "meanTailGapReductionUs": {key: eager[key] - graph[key] for key in eager}}
    comparison = compare_short_graph_attribution(*native_observations, offer_ids=list(offers), tail_offer_ids=tail,
                                                  profiler_timestamp_error_us=max(clock_bounds.values()),
                                                  duration_rate_error_ppm=0)
    return {"status": "checked", "empiricalHostClockEnvelopeUs": clock_bounds, "sources": sources, **comparison}


def device_timing(arms: Path, plan: dict, launch: dict, output: Path, checker: Path) -> dict:
    offers = {row["id"]: row for row in plan["requests"][:plan["earlyReceiveDeviceTrace"]]}
    arm_samples = {}
    diagnostics = {}
    for arm in ("baseline", "engineOnly"):
        path = arms / arm / DEVICE_RECEIPT
        raw = path.read_bytes()
        if sha256(raw) != launch["arms"][arm]["files"][DEVICE_RECEIPT]:
            raise ValueError("decode device evidence changed after capture")
        observed = json.loads(raw)
        if observed["kind"] != "vllm-decode-device-trace" or observed["schemaVersion"] != 1:
            raise ValueError("unrecognized device profiler receipt")
        completed = {row["id"] for row in json.loads((arms / arm / "capture.json").read_bytes())["outcomes"]
                     if row["id"] in offers and row["status"] == "completed"
                     and row["tokenSha256"] == offers[row["id"]]["expectedTokenSha256"]}
        traces, _ = frontend_trace(arms / arm / "frontend-request", {offer: offers[offer] for offer in completed})
        context_to_offer = {trace["request_id"]: offer for offer, trace in traces.items()}
        if len(context_to_offer) != len(traces):
            raise ValueError("multiple offers share a Dynamo frontend request ID")
        first = {}
        for batch in observed["batches"]:
            members = batch["members"]
            if (len({attempt for attempt, _, _ in members}) != len(members)
                    or any(type(tokens) is not int or tokens <= 0 for _, _, tokens in members)
                    or sum(tokens for _, _, tokens in members) != batch["tokens"]):
                raise ValueError("invalid scheduled device batch membership")
            for attempt, context, _ in members:
                offer = context_to_offer.get(context)
                if offer in completed:
                    previous = first.setdefault(offer, (attempt, batch))
                    if previous[0] != attempt:
                        raise ValueError("a frontend request maps to multiple device attempts")
        samples = {}
        for offer in offers:
            if offer not in first:
                continue
            attempt, batch = first[offer]
            ready = observed["readyByAttempt"].get(attempt)
            if ready is None or "deviceStartUs" not in batch:
                continue
            scheduled, launch_time, start, end = (batch[field] for field in
                                                  ("schedulerUs", "launchUs", "deviceStartUs", "deviceEndUs"))
            samples[offer] = {"offerId": offer, "attemptId": attempt, "batchId": batch["batch"],
                              "kvUsableNs": round(ready * 1000), "scheduledNs": round(scheduled * 1000),
                              "launchNs": round(launch_time * 1000), "deviceStartNs": round(start * 1000),
                              "deviceEndNs": round(end * 1000), "kvToBatchUs": scheduled - ready,
                              "batchToCudaApiUs": launch_time - scheduled, "cudaApiToDeviceUs": start - launch_time,
                              "kvToDeviceUs": start - ready}
        expected = output / f"device-{arm}-workload.json"
        expected.write_bytes(json_bytes({"schemaVersion": 1, "kind": "decode-device-workload", "offerIds": list(samples)}))
        evidence = output / f"device-{arm}-observations.json"
        evidence.write_bytes(json_bytes({"schemaVersion": 1, "kind": "decode-device-observations",
                                         "samples": list(samples.values())}))
        checked = subprocess.run([checker, "check-device-timeline", expected, evidence], capture_output=True, timeout=30)
        verdict = json.loads(checked.stdout)
        if checked.returncode or verdict.get("details", {}).get("checkedOffers") != len(samples):
            raise ValueError(f"Lean rejected the joined device timeline for {arm}")
        arm_samples[arm] = samples
        diagnostics[arm] = {"batchMarkers": len(observed["batches"]),
                            "batchesWithDevice": sum("deviceStartUs" in batch for batch in observed["batches"]),
                            "firstScheduledOffers": len(first), "joinedOffers": len(samples),
                            "rawTraceSha256": observed["rawTraceSha256"], "leanVerdict": verdict}
    common = [offer for offer in offers if all(offer in samples for samples in arm_samples.values())]
    return {"offered": len(offers), "pairedOffers": len(common), "coverageClear": len(common) * 10 >= len(offers) * 9,
            "arms": diagnostics,
            "pairedMediansMs": {arm: summarize_device([samples[offer] for offer in common])
                                for arm, samples in arm_samples.items()} if common else {}}


def verify(capture: Path, stage: Path, output: Path, checker: Path, job: str, sequence: str, *,
           backend_log_readback: dict[str, str] | None = None) -> dict:
    plan, plan_sha = load_plan(capture / "plan.json")
    trial = [line.split(maxsplit=1) for line in (capture / "trial.sha256").read_text().splitlines()]
    weight_receipt = "model-inputs.sha256"
    model_reference = plan.get("earlyReceiveModelReferenceSha256")
    trial_files = TRIAL | {weight_receipt} if model_reference else TRIAL
    if (plan_sha != digest(stage / "plan.json") or digest(capture / "inputs.sha256") != digest(stage / "inputs.sha256")
            or plan["armOrder"] != EARLY_RECEIVE_ORDERS[sequence] or plan["earlyReceiveSourcePlanSha256"] != SOURCE_PLAN
            or len(trial) != len(trial_files) or {name for _, name in trial} != trial_files
            or any(digest(capture / name) != checksum for checksum, name in trial)):
        raise ValueError("early-receive trial does not match the sealed plan and order")
    if model_reference:
        reference = stage / "stock-output-reference.json"
        reference_document = json.loads(reference.read_bytes())
        model_files = {name: checksum for checksum, name in (
            line.split(maxsplit=1) for line in (capture / weight_receipt).read_text().splitlines())}
        if (digest(reference) != model_reference or model_files != reference_document["modelFileDigests"]
                or digest(capture / weight_receipt) != digest(stage / "model-inputs-expected.sha256")
                or reference_document.get("decodeGraphMixedWorkload", False) != plan.get("decodeGraphMixedWorkload", False)):
            raise ValueError("loaded Qwen3-8B weights do not match the qualified stock reference")
    arms = capture / "arms"
    launch_path = arms / "launch-receipt.json"
    alloc = json.loads((arms / "allocation.json").read_bytes())
    launch = json.loads(launch_path.read_bytes())
    calibration = arms / "calibration/launch-receipt.json"
    calibration_alloc = json.loads(calibration.with_name("allocation.json").read_bytes())
    with (capture / "gpus.csv").open() as stream:
        cards = list(csv.DictReader(stream, skipinitialspace=True))
    hashes = [line.split()[0] for line in (capture / "input-sha256.txt").read_text().splitlines()]
    handoff_worker = plan.get("earlyReceiveHandoffWorkerSha256")
    forward_runner = plan.get("earlyReceiveForwardRunnerSha256")
    output_runner = plan.get("earlyReceiveFirstOutputSha256")
    graph_runner = plan.get("earlyReceiveGraphRunnerSha256")
    native_graph_attention = plan.get("earlyReceiveGraphNativeAttention", False)
    graph_context_cap = plan.get("earlyReceiveGraphContextCap")
    graph_capture_bound = plan.get("decodeGraphCaptureBound")
    graph_model_state = plan.get("decodeGraphModelStateSha256")
    graph_length_scheduler = plan.get("decodeGraphCohortSchedulerSha256")
    graph_ready_batches = plan.get("decodeGraphReadyLengthBatches", False)
    graph_attribution = plan.get("decodeGraphAttribution")
    expected_hashes = [*(plan["runtimeInputSha256"][name] for name in ("image", "frontendWheel", "runtimeWheel")),
                       plan["earlyReceiveCoreSha256"]]
    if handoff_worker:
        expected_hashes.append(handoff_worker)
    if forward_runner:
        expected_hashes.append(forward_runner)
    if output_runner:
        expected_hashes.append(output_runner)
    if graph_runner:
        expected_hashes.append(graph_runner)
    if graph_model_state:
        expected_hashes.append(graph_model_state)
    if graph_length_scheduler:
        expected_hashes.append(graph_length_scheduler)
    if graph_attribution:
        expected_hashes.append(plan["decodeGraphTokenOutputSha256"])
    if (alloc["slurmJobId"] != job or alloc["cudaVisibleDevices"] != "0,1" or alloc["vllm"] != "0.34.0"
            or (alloc["usedGpuCount"], alloc["allocatedGpuCount"]) != (2, 4) or len(cards) != 4
            or len({card["uuid"] for card in cards if "GB300" in card["name"]}) != 4
            or alloc["modelConfigSha256"] != plan["modelConfigSha256"]
            or calibration_alloc != {**alloc, "order": plan["calibrationOrder"]}
            or launch["calibrationLaunchSha256"] != digest(calibration)
            or not 0 < launch["calibrationStartNs"] < launch["calibrationEndNs"] <= launch["comparisonStartNs"]
            or hashes != expected_hashes or alloc.get("earlyReceiveHandoffWorkerSha256") != handoff_worker
            or alloc.get("earlyReceiveForwardRunnerSha256") != forward_runner
            or alloc.get("earlyReceiveFirstOutputSha256") != output_runner
            or alloc.get("earlyReceiveGraphRunnerSha256") != graph_runner
            or alloc.get("decodeGraphModelStateSha256") != graph_model_state
            or alloc.get("decodeGraphCohortSchedulerSha256") != graph_length_scheduler
            or alloc.get("decodeGraphTokenOutputSha256") != plan.get("decodeGraphTokenOutputSha256")
            or any("Probe" in key for key in alloc)):
        raise ValueError("early-receive A/A and A/B did not share a pinned probe-off GB300 runtime")

    has_stream = plan.get("captureStreamDetails", False)
    streams = {}
    graph_quality = {}
    attention_matches = {}
    graph_guard = {}
    arrival_crossings = []
    if graph_capture_bound is not None:
        fits_entire_offer = {row["id"] for row in plan["requests"]
                             if len(row["prompt"]) + row["outputTokens"] <= graph_capture_bound}

    def checked(path: Path, names: list[str], calibration_only: bool) -> dict:
        phase = "calibration" if calibration_only else "comparison"
        captures = [path.parent / name / "capture.json" for name in names]
        observations = {name: json.loads(file.read_bytes())["outcomes"]
                        for name, file in zip(names, captures, strict=True)}
        for rows in observations.values():
            for row in rows:
                if row["status"] == "completed" and (len(row["tokenIds"]) != row["emittedTokens"]
                        or sha256(json_bytes(row["tokenIds"])) != row["tokenSha256"]):
                    raise ValueError("a captured completion digest is inconsistent with its raw token IDs")
        args = SimpleNamespace(captures=captures, checker=checker,
                               output=output / ("calibration" if calibration_only else "comparison"))
        backend_hashes = ({name: backend_log_readback[str((path.parent / name / "worker-1.log").relative_to(capture))]
                           for name in names} if backend_log_readback is not None else None)
        checked_result = compare(args, plan, plan_sha, path, calibration_only=calibration_only,
                                 backend_log_readback=backend_hashes)
        if "decodeGraphShuffledLengthOffers" in plan and not calibration_only:
            arrival_crossings.extend(first_token_crossings(plan, observations))
        if has_stream:
            streams[phase] = {name: stream_timing(rows) for name, rows in observations.items()}
        if graph_runner:
            graph_quality[phase] = {name: output_profile(reference_document["references"], rows)
                                    for name, rows in observations.items()}
        if native_graph_attention or graph_context_cap is not None or graph_capture_bound is not None:
            pairs = (("baseline", "routerOnly"),) if calibration_only else PAIRS
            attention_matches[phase] = [{"baseline": a, "candidate": b,
                                         **paired_outputs(observations[a], observations[b])} for a, b in pairs]
        if graph_capture_bound is not None:
            graph_guard[phase] = {}
            for name, rows in observations.items():
                modes = checked_result["gb300"]["arms"][name]["earlyReceive"]["decodeGraphs"]
                arm_directory = path.parent / name
                guard = guarded_graph_receipt(arm_directory, graph_capture_bound, modes,
                                              bool(graph_length_scheduler) or name in PROBE_ON_ARMS,
                                              args.output, checker, token_coverage=bool(graph_length_scheduler))
                if graph_length_scheduler:
                    policy = graph_batch_policy(name, True) if graph_ready_batches else None
                    guard["lengthBatching"] = length_batch_receipt(arm_directory, graph_capture_bound,
                                                                 graph_ready_batches or name in PROBE_ON_ARMS,
                                                                 args.output, checker, policy)
                short = [row for row in rows if row["id"] in fits_entire_offer]
                long = [row for row in rows if row["id"] not in fits_entire_offer]
                guard["cohortTiming"] = {"fitsEntireOffer": metrics(short), "largerOffer": metrics(long)}
                graph_guard[phase][name] = guard
        return checked_result

    aa = checked(calibration, plan["calibrationOrder"], True)
    ab = checked(launch_path, plan["armOrder"], False)
    attribution = None
    if graph_attribution:
        try:
            attribution = graph_attribution_receipt(arms, launch, plan)
        except (OSError, ValueError, KeyError) as error:
            attribution = {"status": "inconclusive", "reason": str(error)}
    device = device_timing(arms, plan, launch, output, checker) if plan.get("earlyReceiveDeviceTrace") else None
    handoff = None
    if handoff_worker:
        all_offers = len(plan["requests"])
        reference = check_handoff_phase(calibration.parent, plan, plan["calibrationOrder"],
                                        json.loads(calibration.read_bytes()), output / "calibration", checker)
        trial = check_handoff_phase(arms, plan, plan["armOrder"], launch, output / "comparison", checker)
        traces = {"forward_events": bool(forward_runner), "output_events": bool(output_runner)}
        handoff = {"offered": all_offers,
                   "calibration": compare_handoff_pairs(reference, (tuple(plan["calibrationOrder"]),), all_offers,
                                                        **traces),
                   "comparison": compare_handoff_pairs(trial, PAIRS, all_offers, **traces)}
    quality = all(score["qualityReferenceComplete"] and all(row["qualityMismatches"] == 0
                  for row in score["arms"].values()) for score in (aa, ab))
    if plan.get("earlyReceivePriorityTrial") or graph_runner:
        quality = quality and all(row["completed"] == len(plan["requests"]) and row["failed"] == 0
                                  for trial in (aa, ab) for row in trial["arms"].values())
    engagement = {arm: result["earlyReceive"] for arm, result in ab["gb300"]["arms"].items()}
    graph_logs_sealed = all(arm["earlyReceive"].get("backendLogSealed", True)
                            for score in (aa, ab) for arm in score["gb300"]["arms"].values())
    capacity_evidence = {}
    fixed_limit = plan.get("earlyReceiveFixedDecodeLimit")
    if plan.get("earlyReceiveDecodeCapacity") or fixed_limit:
        def over_16_tokens(arm: dict) -> int:
            decode = next(worker for worker in arm["handoffCounters"] if worker["role"] == "decode")
            return decode["engineIterations"] - decode["iterationsLe16"]

        comparison_steps = {arm: over_16_tokens(result) for arm, result in ab["gb300"]["arms"].items()}
        calibration_steps = {arm: over_16_tokens(result) for arm, result in aa["gb300"]["arms"].items()}
        cache_layouts = {tuple(arm["reportedKvBlocks"]) for trial in (aa, ab) for arm in trial["gb300"]["arms"].values()}
        if fixed_limit:
            deployed = all(value > 0 for value in (*comparison_steps.values(), *calibration_steps.values()))
            evidence_key = "fixedDecodeCapacity"
        else:
            deployed = all(comparison_steps[baseline] == 0 < comparison_steps[candidate] for baseline, candidate in PAIRS)
            deployed = deployed and not any(calibration_steps.values())
            evidence_key = "decodeCapacity"
        capacity_evidence = {"comparisonStepsAbove16Tokens": comparison_steps, "calibrationStepsAbove16Tokens": calibration_steps,
                             "engaged": deployed, "matchedKvBlocks": len(cache_layouts) == 1}
        if fixed_limit:
            capacity_evidence.update(activeLimit=fixed_limit, runnerSlots=DECODE_RUNNER_SLOTS)
    return {"schemaVersion": 1, "kind": PREFIX + "order", "slurmJobId": job, "sequence": sequence, "planSha256": plan_sha,
            "matchedInputs": {key: plan[key] for key in ("earlyReceiveCoreSha256", "earlyReceiveSourcePlanSha256",
                                                        "nativeCoreSha256", "modelConfigSha256", "runtimeInputSha256",
                                                        "earlyReceiveModelReferenceSha256", "captureStreamDetails",
                                                        "earlyReceiveDeviceTrace", "earlyReceiveHandoffWorkerSha256",
                                                        "earlyReceiveForwardRunnerSha256", "earlyReceiveFirstOutputSha256",
                                                        "earlyReceivePriorityTrial", "earlyReceiveGraphRunnerSha256",
                                                        "earlyReceiveGraphNativeAttention", "earlyReceiveGraphContextCap",
                                                        "decodeGraphWithoutEarlyReceive", "decodeGraphCaptureBound",
                                                        "decodeGraphModelStateSha256", "decodeGraphMixedWorkload",
                                                        "decodeGraphCohortSchedulerSha256", "decodeGraphReadyLengthBatches",
                                                        "decodeGraphAttribution", "decodeGraphTokenOutputSha256",
                                                        "decodeGraphNativeCheckpoints",
                                                        "decodeGraphShuffledLengthOffers")
                              if key in plan},
            "gpuUuids": [card["uuid"] for card in cards], "qualityClear": quality, "engagement": engagement,
            "signedAa": aa["leanVerdict"]["details"]["secondMinusFirst"],
            "signedContrasts": [ab["leanVerdict"]["details"][name] for name in ("firstEngineContrast", "secondEngineContrast")],
            "calibration": aa, "comparison": ab,
            **({"streamTiming": streams} if has_stream else {}),
            **({"decodeGraphQuality": graph_quality} if graph_runner else {}),
            **({"withinDecodeAttention": attention_matches} if attention_matches else {}),
            **({"graphBackendLogsSealed": graph_logs_sealed} if native_graph_attention or graph_context_cap is not None
                or graph_capture_bound is not None else {}),
            **({"graphContextGuard": graph_guard} if graph_guard else {}),
            **({"shuffledArrivalTtftCrossings": arrival_crossings} if arrival_crossings else {}),
            **({"shortGraphAttribution": attribution} if attribution is not None else {}),
            **({"backendLogReadback": {"source": "completed Lyris Slurm job directory", "sha256": backend_log_readback}}
               if backend_log_readback is not None else {}),
            **({"deviceTiming": device} if device is not None else {}),
            **({"passiveTiming": handoff} if handoff is not None else {}),
            **({evidence_key: capacity_evidence} if capacity_evidence else {}),
            **({"offeredRate": plan["earlyReceiveLoadRps"]} if "earlyReceiveLoadRps" in plan else {})}


def check_latency_gate(trial: dict, command: str) -> dict:
    with TemporaryDirectory() as directory:
        input_file = Path(directory) / "comparison.json"
        input_file.write_bytes(json_bytes(trial))
        checked = subprocess.run([ROOT / ".lake/build/bin/dyno-lean", command, input_file],
                                 capture_output=True, timeout=15)
        verdict = json.loads(checked.stdout)
        if (checked.returncode, verdict["status"]) not in {(0, "accepted"), (3, "inconclusive")}:
            raise ValueError(f"Lean could not verify {trial['kind']}")
        return verdict


def length_batch_comparison(records: list[dict], *, ready: bool = False) -> dict:
    phases = [row["graphContextGuard"] for row in records]
    guards = [arm["lengthBatching"] for phase in phases for arms in phase.values() for arm in arms.values()]
    scheduler_clear = all(guard["leanVerdict"]["status"] == "accepted"
                          and guard["shortSteps"] > 0 and guard["longSteps"] > 0 for guard in guards)
    replay_controls = []
    replay_candidates = []
    for phase in phases:
        arms = phase["comparison"]
        for baseline, candidate in PAIRS:
            old, new = (arms[name]["replayedTokens"] / arms[name]["scheduledTokens"] for name in (baseline, candidate))
            replay_controls.append(old)
            replay_candidates.append(new)
    longer_tails = {}
    for metric in TAILS:
        changes = {"calibration": [], "comparison": []}
        for phase in phases:
            for key, pairs in (("calibration", (("baseline", "routerOnly"),)), ("comparison", PAIRS)):
                for baseline, candidate in pairs:
                    old, new = (phase[key][name]["cohortTiming"]["largerOffer"][metric]["p95"]
                                for name in (baseline, candidate))
                    changes[key].append(new - old if old is not None and new is not None else None)
        longer_tails[metric] = changes
    tails_clear = all(None not in row["calibration"] + row["comparison"]
                      and max(row["comparison"]) <= max(map(abs, row["calibration"])) for row in longer_tails.values())
    mechanism = {"replayImproved": all(
        after - before >= .15 for before, after in zip(replay_controls, replay_candidates, strict=True))}
    if ready:
        replay_aa = []
        empty_aa = []
        empty_ab = []
        fallback = []
        for phase in phases:
            control = phase["calibration"]
            rounds = [control[name] for name in ("baseline", "routerOnly")]
            first, second = (arm["replayedTokens"] / arm["scheduledTokens"] for arm in rounds)
            replay_aa.append(second - first)
            first, second = (arm["lengthBatching"]["emptyReadyAttempts"] for arm in rounds)
            empty_aa.append(second - first)
            for baseline, candidate in PAIRS:
                old, new = (phase["comparison"][name]["lengthBatching"] for name in (baseline, candidate))
                empty_ab.append(new["emptyReadyAttempts"] - old["emptyReadyAttempts"])
                fallback.append(new["fallbackAttempts"])
        mechanism = {
            "replayPreserved": all(after - before >= -max(map(abs, replay_aa))
                                   for before, after in zip(replay_controls, replay_candidates, strict=True)),
            "controlReplayFractionDifferences": replay_aa,
            "fewerReadyEmptyAttempts": max(empty_ab) < -max(map(abs, empty_aa)),
            "readyEmptyDifferences": {"calibration": empty_aa, "comparison": empty_ab},
            "candidateFallbackAttempts": fallback,
        }
    return {"schedulerClear": scheduler_clear, **mechanism,
            "replayFractionByScheduledToken": {"baseline": replay_controls, "candidate": replay_candidates},
            "largerOfferP95ChangeMs": longer_tails, "largerOfferTailsClear": tails_clear}


def combine(records: list[dict]) -> dict:
    if ([row["sequence"] for row in records] != list(EARLY_RECEIVE_ORDERS)
            or len({row["slurmJobId"] for row in records}) != len(EARLY_RECEIVE_ORDERS)
            or records[0]["matchedInputs"] != records[1]["matchedInputs"]
            or ("decodeCapacity" in records[0]) != ("decodeCapacity" in records[1])
            or ("fixedDecodeCapacity" in records[0]) != ("fixedDecodeCapacity" in records[1])
            or records[0].get("offeredRate") != records[1].get("offeredRate")
            or records[0]["comparison"]["measurement"] != records[1]["comparison"]["measurement"]):
        raise ValueError("paired evidence must use both allocations and one sealed runtime and workload")
    drift = max(abs(row["signedAa"]) for row in records)
    engaged = all(row["engagement"][candidate]["earlyDispatchedRequests"] > 0
                  for row in records for _, candidate in PAIRS)
    capacity_trial = "decodeCapacity" in records[0]
    fixed_capacity = "fixedDecodeCapacity" in records[0]
    capacity_label = "decodeCapacity" if capacity_trial else "fixedDecodeCapacity"
    capacity_engaged = not (capacity_trial or fixed_capacity) or all(
        row[capacity_label]["engaged"] and row[capacity_label]["matchedKvBlocks"] for row in records)
    quality = all(row["qualityClear"] for row in records)
    disjoint = not set(records[0]["gpuUuids"]).intersection(records[1]["gpuUuids"])
    pairs = [delta for row in records for delta in row["signedContrasts"]]

    def change(arms: dict, metric: str, baseline: str, candidate: str) -> float | None:
        old, new = (arms[name][metric]["p95"] for name in (baseline, candidate))
        return None if old is None or new is None else new - old

    tail_deltas = {}
    for metric in TAILS:
        for row in records:
            counts = tail_deltas.setdefault(metric, {"calibration": [], "comparison": []})
            counts["calibration"].append(change(row["calibration"]["arms"], metric, "baseline", "routerOnly"))
            counts["comparison"].extend(change(row["comparison"]["arms"], metric, *pair) for pair in PAIRS)
    tails_clear = all(None not in row["comparison"] + row["calibration"]
                      and max(row["comparison"]) <= max(map(abs, row["calibration"])) for row in tail_deltas.values())
    device_diagnostic = records[0]["matchedInputs"].get("earlyReceiveDeviceTrace")
    priority_trial = records[0]["matchedInputs"].get("earlyReceivePriorityTrial", False)
    graph_trial = bool(records[0]["matchedInputs"].get("earlyReceiveGraphRunnerSha256"))
    native_graph_attention = bool(records[0]["matchedInputs"].get("earlyReceiveGraphNativeAttention"))
    graph_context_cap = records[0]["matchedInputs"].get("earlyReceiveGraphContextCap")
    graph_without_early_receive = records[0]["matchedInputs"].get("decodeGraphWithoutEarlyReceive", False)
    graph_capture_bound = records[0]["matchedInputs"].get("decodeGraphCaptureBound")
    graph_length_batches = "decodeGraphCohortSchedulerSha256" in records[0]["matchedInputs"]
    graph_ready_batches = records[0]["matchedInputs"].get("decodeGraphReadyLengthBatches", False)
    graph_attribution = records[0]["matchedInputs"].get("decodeGraphAttribution")
    passive_diagnostic = records[0]["matchedInputs"].get("earlyReceiveHandoffWorkerSha256")
    forward_diagnostic = records[0]["matchedInputs"].get("earlyReceiveForwardRunnerSha256")
    output_diagnostic = records[0]["matchedInputs"].get("earlyReceiveFirstOutputSha256")
    handoff_coverage = not passive_diagnostic or all(
        pair["coverageClear"] and (not forward_diagnostic or pair["forwardEvents"]["coverageClear"])
        and (not output_diagnostic or pair["outputEvents"]["coverageClear"])
        for row in records for phase in ("calibration", "comparison")
        for pair in row["passiveTiming"][phase])
    ready_first = None
    if priority_trial:
        counters = {row["sequence"]: {arm: evidence["firstOutput"] for arm, evidence in row["engagement"].items()}
                    for row in records}
        emissions = [arms[candidate]["emittedRequests"] for arms in counters.values() for _, candidate in PAIRS]
        ttft = {phase: [round(delta * 1_000) for delta in values] if None not in values else []
                for phase, values in tail_deltas["ttftMs"].items()}
        controls, deltas = ttft["calibration"], ttft["comparison"]
        trial = {"schemaVersion": 1, "kind": "ready-first-token-comparison", "tailsClear": tails_clear,
                 "runtimeClear": quality and engaged and capacity_engaged and disjoint,
                 "firstTokenControlsUs": controls, "goodputControls": [row["signedAa"] for row in records],
                 "contrasts": [{"emitted": count, "firstTokenDeltaUs": delta, "goodputDelta": goodput}
                               for count, delta, goodput in zip(emissions, deltas, pairs)]}
        ready_first = {"engaged": min(emissions) > 0, "arms": counters,
                       "controlP95TtftMs": max(map(abs, controls)) / 1_000 if len(controls) == 2 else None,
                       "p95TtftImprovedBeyondControls": len(controls) == 2 and len(deltas) == 4
                           and max(deltas) < -max(map(abs, controls)),
                       "goodputWithinControls": min(pairs) >= -drift, "leanInputs": trial,
                       "leanVerdict": check_latency_gate(trial, "check-ready-first")}
    decode_graph = None
    if graph_trial:
        counters = {row["sequence"]: {arm: evidence["decodeGraphs"] for arm, evidence in row["engagement"].items()}
                    for row in records}
        replays = [arms[candidate] for arms in counters.values() for _, candidate in PAIRS]
        replay_engaged = all(mode["FULL"] > 0 and mode["FULL"] >= mode["NONE"] for mode in replays)
        graph_logs_sealed = all(row.get("graphBackendLogsSealed", True) for row in records)
        profiles = [row["decodeGraphQuality"]["comparison"][arm] for row in records for _, arm in PAIRS]
        itl = {phase: [round(delta * 1_000_000) for delta in values] if None not in values else []
               for phase, values in tail_deltas["meanItlMs"].items()}
        controls, deltas = itl["calibration"], itl["comparison"]
        if graph_without_early_receive:
            receive_clear = all(arm["receiveBatches"] == 0 for row in records for arm in row["engagement"].values())
        else:
            receive_clear = engaged
        guard_clear = True
        if graph_capture_bound is not None:
            guard_clear = all(
                proof["leanVerdict"]["status"] == "accepted"
                for row in records for phase in row["graphContextGuard"].values() for proof in phase.values()
            ) and all(row["graphContextGuard"]["comparison"][candidate]["oversizedBatches"] > 0
                      for row in records for _, candidate in PAIRS)
        batch_comparison = None
        if graph_length_batches:
            batch_comparison = length_batch_comparison(records, ready=graph_ready_batches)
            if graph_ready_batches:
                mechanism_clear = (batch_comparison["replayPreserved"] and batch_comparison["fewerReadyEmptyAttempts"]
                                   and all(batch_comparison["candidateFallbackAttempts"]))
            else:
                mechanism_clear = batch_comparison["replayImproved"]
            guard_clear = guard_clear and batch_comparison["schedulerClear"] and mechanism_clear
            tails_clear = tails_clear and batch_comparison["largerOfferTailsClear"]
        trial = {"schemaVersion": 1, "kind": "decode-graph-comparison", "tailsClear": tails_clear,
                 "runtimeClear": quality and receive_clear and disjoint and replay_engaged and graph_logs_sealed and guard_clear,
                 "meanItlControlsNs": controls, "goodputControls": [row["signedAa"] for row in records],
                 "contrasts": [{"fullGraphBatches": mode["FULL"], "meanItlDeltaNs": delta, "goodputDelta": goodput}
                               for mode, delta, goodput in zip(replays, deltas, pairs)]}
        decode_graph = {"engaged": replay_engaged, "arms": counters,
                        "graphOutputsStableAcrossOrders": all(profile["stableAcrossRepeats"] for profile in profiles)
                            and len({profile["profileSha256"] for profile in profiles}) == 1,
                        "candidateMismatchProfiles": [profile["changedPrompts"] for profile in profiles],
                        "controlP95MeanItlMs": max(map(abs, controls)) / 1_000_000 if len(controls) == 2 else None,
                        "goodputWithinControls": min(pairs) >= -drift, "leanInputs": trial,
                        "leanVerdict": check_latency_gate(trial, "check-decode-graph")}
        if native_graph_attention:
            decode_graph["withinAttention"] = {row["sequence"]: row["withinDecodeAttention"] for row in records}
        if graph_context_cap is not None:
            decode_graph["captureContextCap"] = graph_context_cap
            decode_graph["withinCaptureBound"] = {row["sequence"]: row["withinDecodeAttention"] for row in records}
        if native_graph_attention or graph_context_cap is not None or graph_capture_bound is not None:
            decode_graph["backendLogsSealed"] = graph_logs_sealed
        if graph_without_early_receive:
            decode_graph["earlyReceiveDisabled"] = receive_clear
        if graph_capture_bound is not None:
            decode_graph["captureBoundTokens"] = graph_capture_bound
            decode_graph["serviceContextTokens"] = SERVICE_CONTEXT_TOKENS
            decode_graph["withinCaptureBound"] = {row["sequence"]: row["withinDecodeAttention"] for row in records}
            decode_graph["guardClear"] = guard_clear
            decode_graph["guardedArms"] = {row["sequence"]: row["graphContextGuard"] for row in records}
        if batch_comparison is not None:
            decode_graph["lengthBatching"] = batch_comparison
    attribution = None
    if graph_attribution:
        evidence = {row["sequence"]: row["shortGraphAttribution"] for row in records}
        verdicts = {row.get("halfShareVerdict") for row in evidence.values()}
        checked = quality and disjoint and receive_clear and graph_logs_sealed and all(
            row.get("status") == "checked" for row in evidence.values())
        verdict = next(iter(verdicts)) if checked and len(verdicts) == 1 else "inconclusive"
        profile_pairs = (("routerOnly", "baseline"), ("joint", "engineOnly"))
        profile_tails = {metric: [change(row["comparison"]["arms"], metric, *pair) for row in records for pair in profile_pairs]
                         for metric in TAILS}
        profile_counts = {}
        for metric in ("qualityQualified", "qualified"):
            values = []
            for row in records:
                arms = row["comparison"]["arms"]
                for unprofiled, profiled in profile_pairs:
                    before, after = arms[unprofiled][metric], arms[profiled][metric]
                    values.append(None if before is None or after is None else after - before)
            profile_counts[metric] = values
        profile_goodput = profile_counts["qualityQualified"]
        profile_clear = (None not in profile_goodput and max(map(abs, profile_goodput)) <= drift
                         and all(None not in changes + tail_deltas[metric]["calibration"]
                                 and max(map(abs, changes)) <= max(map(abs, tail_deltas[metric]["calibration"]))
                                 for metric, changes in profile_tails.items()))
        status = "checked_device_diagnostic" if checked else "inconclusive"
        attribution = {"halfShareVerdict": verdict or "inconclusive", "orders": evidence,
                       "profileVsUnprofiled": {"withinAa": profile_clear, **profile_counts,
                                               "p95ChangeMs": profile_tails}}
        if records[0]["matchedInputs"].get("decodeGraphNativeCheckpoints"):
            unprofiled = tail_deltas["meanItlMs"]["comparison"][1::2]
            aa = tail_deltas["meanItlMs"]["calibration"]
            replicated = None not in unprofiled + aa and max(unprofiled) < -max(map(abs, aa))
            attribution.update(timingProbe="native_checkpoints",
                               agreesWithUninstrumentedControls=checked and profile_clear and replicated)
    elif device_diagnostic:
        status = ("checked_device_diagnostic" if quality and engaged and capacity_engaged and disjoint
                  and all(row["deviceTiming"]["coverageClear"] for row in records) else "inconclusive")
    elif ready_first is not None:
        status = "qualified_gain" if ready_first["leanVerdict"]["status"] == "accepted" else "inconclusive"
    elif decode_graph is not None:
        status = "qualified_gain" if decode_graph["leanVerdict"]["status"] == "accepted" else "inconclusive"
    elif quality and engaged and capacity_engaged and disjoint and handoff_coverage and tails_clear and all(delta > drift for delta in pairs):
        status = "qualified_gain"
    elif quality and engaged and capacity_engaged and disjoint and handoff_coverage and all(delta < -drift for delta in pairs):
        status = "qualified_regression"
    else:
        status = "inconclusive"
    return {"kind": PREFIX + "pair", "status": status, "jobs": [row["slurmJobId"] for row in records],
            "matchedInputs": records[0]["matchedInputs"],
            "qualityClear": quality, "allCandidateStartsDispatchedEarly": engaged, "distinctGpuSets": disjoint,
            "maxAbsAa": drift, "signedContrasts": pairs, "p95ChangeMs": tail_deltas, "p95WithinAa": tails_clear,
            **({"decodeCapacityEngaged": capacity_engaged} if capacity_trial else {}),
            **({"fixedDecodeCapacityEngaged": capacity_engaged} if fixed_capacity else {}),
            **({"streamTimingChecked": True} if records[0]["matchedInputs"].get("captureStreamDetails") else {}),
            **({"deviceTiming": {row["sequence"]: row["deviceTiming"] for row in records}} if device_diagnostic else {}),
            **({"passiveTiming": {row["sequence"]: row["passiveTiming"] for row in records}} if passive_diagnostic else {}),
            **({"readyFirstToken": ready_first} if ready_first is not None else {}),
            **({"decodeGraph": decode_graph} if decode_graph is not None else {}),
            **({"shortGraphAttribution": attribution} if attribution is not None else {}),
            **({"shuffledArrivalTtftCrossings": {row["sequence"]: row["shuffledArrivalTtftCrossings"] for row in records}}
               if "decodeGraphShuffledLengthOffers" in records[0]["matchedInputs"] else {}),
            **({"offeredRate": records[0]["offeredRate"]} if "offeredRate" in records[0] else {})}


def matches_cohort(receipt: dict, prefix: str) -> bool:
    return (receipt.get("offeredRate") == COHORTS[prefix]
            and ("decodeCapacity" in receipt) == (prefix == CAPACITY_COHORT)
            and ("fixedDecodeCapacity" in receipt) == (prefix in {FIXED24_COHORT, STREAM_COHORT, DEVICE_COHORT,
                                                                   PASSIVE_COHORT, FORWARD_COHORT, OUTPUT_COHORT, PRIORITY_COHORT})
            and ("streamTiming" in receipt) == (prefix in {STREAM_COHORT, *GRAPH_ATTRIBUTION_COHORTS})
            and ("deviceTiming" in receipt) == (prefix == DEVICE_COHORT)
            and ("passiveTiming" in receipt) == (prefix in {PASSIVE_COHORT, FORWARD_COHORT, OUTPUT_COHORT})
            and ("earlyReceiveForwardRunnerSha256" in receipt["matchedInputs"]) == (prefix in {FORWARD_COHORT, OUTPUT_COHORT})
            and ("earlyReceiveFirstOutputSha256" in receipt["matchedInputs"]) == (prefix == OUTPUT_COHORT)
            and bool(receipt["matchedInputs"].get("earlyReceivePriorityTrial")) == (prefix == PRIORITY_COHORT)
            and bool(receipt["matchedInputs"].get("earlyReceiveGraphRunnerSha256")) == (prefix in GRAPH_COHORTS)
            and bool(receipt["matchedInputs"].get("earlyReceiveGraphNativeAttention")) == (prefix == NATIVE_GRAPH_COHORT)
            and bool(receipt["matchedInputs"].get("earlyReceiveGraphContextCap")) == (prefix in CONTEXT_GRAPH_COHORTS)
            and bool(receipt["matchedInputs"].get("decodeGraphWithoutEarlyReceive")) == (prefix in {ISOLATED_GRAPH_COHORT, *GRAPH_ATTRIBUTION_COHORTS, *GUARDED_GRAPH_COHORTS})
            and bool(receipt["matchedInputs"].get("decodeGraphCaptureBound")) == (prefix in GUARDED_GRAPH_COHORTS)
            and bool(receipt["matchedInputs"].get("decodeGraphCohortSchedulerSha256")) == (prefix in LENGTH_BATCH_COHORTS)
            and bool(receipt["matchedInputs"].get("decodeGraphReadyLengthBatches")) == (prefix in READY_LENGTH_BATCH_COHORTS)
            and ("decodeGraphShuffledLengthOffers" in receipt["matchedInputs"]) == (prefix == SHUFFLED_LENGTH_BATCH_COHORT)
            and ("shortGraphAttribution" in receipt) == (prefix in GRAPH_ATTRIBUTION_COHORTS)
            and ("decodeGraphNativeCheckpoints" in receipt["matchedInputs"]) == (prefix == NATIVE_CHECKPOINT_COHORT))


def collect_order(state: Path, sequence: str, prefix: str = PREFIX) -> dict | None:
    tracker = state / (prefix + sequence + ".json")
    if not tracker.is_file():
        return None
    job = json.loads(tracker.read_bytes())
    identifier = job["jobId"]
    if not identifier.isascii() or not identifier.isdecimal() or job["sequence"] != sequence:
        raise ValueError("invalid early-receive allocation tracker")
    target = state / (prefix + sequence) / identifier
    target.mkdir(parents=True, exist_ok=True)
    with (target / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        job = json.loads(tracker.read_bytes())
        if job["jobId"] != identifier or job["collection"] in {"check_failed", "job_failed"}:
            return None
        saved = target / "checked/results.json"
        if job["collection"] == "checked":
            if digest(saved) != job["resultSha256"]:
                raise ValueError("retained early-receive result digest changed")
            checked = json.loads(saved.read_bytes())
            if not matches_cohort(checked, prefix):
                raise ValueError("retained receipt belongs to a different offered load")
            return checked
        stage = Path(job["staging"])
        if digest(stage / "inputs.sha256") != job["inputsManifestSha256"] or digest(stage / "plan.json") != job["planSha256"]:
            raise ValueError("the tracked early-receive packet changed")
        raw = subprocess.run([*SSH, f"sacct -X -j {identifier} -n -P -o JobIDRaw,State,ExitCode,NodeList"],
                             capture_output=True, check=True, text=True, timeout=90).stdout
        rows = [line.split("|") for line in raw.splitlines() if line.startswith(identifier + "|")]
        if len(rows) != 1:
            return None
        _, status, code, node = rows[0]
        status = status.split()[0].rstrip("+")
        job.update(state=status, node=node, exitCode=code, updatedAt=now())
        if status in TERMINAL and (status, code) != ("COMPLETED", "0:0"):
            job["collection"] = "job_failed"
        write_json(tracker, job)
        if (status, code) != ("COMPLETED", "0:0"):
            return None
        captures = target / "captures"
        with TemporaryDirectory(dir=target) as folder:
            temp = Path(folder)
            if not captures.exists():
                archive = temp / "capture.tar.gz"
                files = (TRIAL | {"model-inputs.sha256"} if prefix in {QWEN8B_COHORT, *GRAPH_COHORTS} else TRIAL)
                with archive.open("wb") as output:
                    subprocess.run([*SSH, f"cd {RUNTIME}/codesign-{identifier} && sha256sum --strict -c trial.sha256 >/dev/null "
                                    f"&& tar -czf - trial.sha256 {' '.join(sorted(files))} arms"],
                                   stdout=output, stderr=subprocess.PIPE, check=True, timeout=240)
                with tarfile.open(archive) as bundle:
                    bundle.extractall(temp / "captures", filter="data")
                (temp / "captures").rename(captures)
            checked = temp / "checked"
            try:
                result = verify(captures, stage, checked, ROOT / ".lake/build/bin/dyno-lean", identifier, sequence)
                if not matches_cohort(result, prefix):
                    raise ValueError("collected early-receive receipt belongs to a different offered load")
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                write_json(target / "error.json", {"message": str(error)})
                job.update(collection="check_failed", updatedAt=now())
            else:
                write_json(checked / "results.json", result)
                checked.rename(saved.parent)
                job.update(collection="checked", result=str(saved), resultSha256=digest(saved), updatedAt=now())
            write_json(tracker, job)
        return result if job["collection"] == "checked" else None


def collect_pair(state: Path, prefix: str) -> dict | None:
    rows = [collect_order(state, sequence, prefix) for sequence in EARLY_RECEIVE_ORDERS]
    if not all(rows):
        return None
    result = combine(rows)
    pair = state / (prefix + "pair.json")
    if not pair.exists() or json.loads(pair.read_bytes()) != result:
        write_json(pair, result)
    return result


def collect(state: Path) -> None:
    for prefix in COHORTS:
        collect_pair(state, prefix)


def watch(state: Path, prefix: str) -> int:
    trackers = [state / (prefix + sequence + ".json") for sequence in EARLY_RECEIVE_ORDERS]
    while True:
        try:
            if result := collect_pair(state, prefix):
                print("Checked pair", result["jobs"], result["status"], flush=True)
                return 0
        except (OSError, subprocess.SubprocessError) as error:
            print(f"Temporary collection error ({type(error).__name__})", flush=True)
        jobs = [json.loads(path.read_bytes()) for path in trackers]
        print([(job["jobId"], job["state"], job["collection"]) for job in jobs], flush=True)
        if any(job["collection"] in {"check_failed", "job_failed"} for job in jobs):
            return 1
        sleep(25)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--watch", choices=COHORTS, help="monitor a single submitted pair until both receipts are checked")
    args = parser.parse_args()
    if args.watch:
        raise SystemExit(watch(args.state, args.watch))
    collect(args.state)
