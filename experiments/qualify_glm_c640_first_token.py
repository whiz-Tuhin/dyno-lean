"""Audit first-token evidence in the archived c640 run and replay its pinned engine branch."""

import argparse
import ast
from bisect import bisect_left
from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
from zipfile import ZipFile

from dynosim.capture import json_bytes
from . import audit_glm_c640 as audit
from .check_glm_pair_witness import LEAN
from .glm_c640_tail_coverage import crossing_window
from .glm_phase_profile_control import NS as NS_PER_SECOND
from .prepare_glm_c640_capture import BASELINE_SHA, read_baseline
from .qualify_glm_c640_workspace import native_function
from .stage_glm_prefill_trace import EXECUTOR, RESULT_SHA256, REVISION, SOURCES


CHECK = "check-serving-first-token"
CHECK_STAGES = "check-serving-stage-advance"
TARGET_NS = 8_110_000_000
ILLUSTRATIVE_DECODE_CAP_NS = 78_934_774
REFERENCE = Path(__file__).with_name("results") / "glm53-c640-serving-trace-tail.json"


def source_replay(source, draft_width):
    executor = source / "py_executor.py"
    result = source / "result.py"
    digests = {path.name: audit.sha256(path) for path in (executor, result)}
    if digests != {executor.name: SOURCES[EXECUTOR], result.name: RESULT_SHA256}:
        raise ValueError("first-token replay requires the pinned executor and result sources")

    method = next(node for node in ast.walk(ast.parse(result.read_bytes()))
                  if isinstance(node, ast.FunctionDef) and node.name == "_handle_response")
    handoff = next(node for node in ast.walk(method) if isinstance(node, ast.If)
                   and ast.unparse(node.test) == "context_phase_params is not None")
    copy_handoff = compile(ast.Module(body=[handoff], type_ignores=[]), result, "exec")
    committed = 9329
    context = NS(first_gen_tokens=[committed], draft_tokens=[51, 52], req_id=8, opaque_state=b"fixture",
                 ctx_dp_rank=0, disagg_info_endpoint="fixture")

    def make_handoff(remote_tail_start):
        sink = NS(disaggregated_params=None)
        exec(copy_handoff, {"dataclasses": NS(replace=lambda old, **fields: NS(**(vars(old) | fields))),
                            "DisaggregatedParams": NS, "context_phase_params": context, "self": sink,
                            "response_result": NS(remote_tail_start=remote_tail_start)})
        return sink._disaggregated_params

    metadata = make_handoff(None)
    remote_tail = make_handoff(8192)
    if metadata.first_gen_tokens != [committed] or remote_tail.first_gen_tokens or remote_tail.draft_tokens:
        raise ValueError("the pinned context handoff disagrees with the first-token fixture")

    import_token = native_function(executor, "_import_first_gen_tokens", {"LlmRequest": object})
    pending = []
    enqueue = Mock()
    request = NS(py_request_id=27, py_batch_idx=None, py_beam_width=1, context_phase_params=metadata)
    imported_tokens = []
    request.add_new_token = lambda token, beam: imported_tokens.append((token, beam))
    prepare = native_function(executor, "_prepare_disagg_gen_transmission_complete", {
        "ScheduledRequests": NS, "ResourceManagerType": NS(SEQ_SLOT_MANAGER="seq", KV_CACHE_MANAGER="kv"),
        "_rebuild_disagg_imported_cache": Mock(), "_import_first_gen_tokens": import_token,
        "disagg_diagnostics": NS(DISAGG_TRANSFER_DIAGNOSTICS_ENABLED=False, suppress_diagnostic_errors=nullcontext),
    }, "PyExecutor")
    emit = native_function(executor, "_handle_first_token_response", {
        "logger": Mock(), "prepare_response": lambda req, **_: [token for token, _ in imported_tokens],
    }, "PyExecutor")
    disagg = NS(completed_gen_receives=lambda _: [], try_finish_gen_receive=Mock(return_value=False))
    fixture = NS(disagg=disagg, resource_manager=NS(resource_managers={"seq": Mock()}), _setup_sampler_step=Mock(),
                 enable_spec_decode=True, model_engine=NS(max_total_draft_tokens=draft_width), draft_model_engine=None,
                 _update_sampler_state_for_disagg_gen_request=Mock(return_value=True),
                 _maybe_prepend_logprobs_and_logits=Mock(), enable_attention_dp=True, dist=NS(world_size=32),
                 _pending_transfer_responses=pending, _enqueue_responses=enqueue, _has_prepended_logits=Mock())
    scheduled = NS(generation_requests=[request])
    prepare(fixture, scheduled)
    disagg.try_finish_gen_receive.assert_not_called()
    disagg.completed_gen_receives = lambda _: [request]
    prepare(fixture, scheduled)
    disagg.try_finish_gen_receive.assert_called_once_with(request)
    if imported_tokens:
        raise ValueError("decode imported a token before the receive could finish")
    disagg.try_finish_gen_receive.return_value = True
    fixture._update_sampler_state_for_disagg_gen_request.return_value = False
    prepare(fixture, scheduled)
    if imported_tokens:
        raise ValueError("decode imported a token after sampler state rejected it")
    fixture._update_sampler_state_for_disagg_gen_request.return_value = True
    prepare(fixture, scheduled)
    emit(fixture, scheduled, ride_transfer_flush=True)
    enqueue.assert_not_called()
    if imported_tokens != [(committed, 0)] or pending != [(27, [committed])] or len(request.py_draft_tokens) != draft_width:
        raise ValueError("the pinned executor changed the token or emitted through an unexpected path")
    request.py_batch_idx = 0  # The first decode step ran in an earlier overlap-loop pass.
    emit(fixture, scheduled, ride_transfer_flush=True)
    if len(pending) != 1:
        raise ValueError("a later scheduled iteration enqueued the first token again")
    return {"sourceSha256": digests, "completedReceiveRequired": True, "samplerStateAcceptanceRequired": True,
            "remoteTailClearsContextTokens": True, "contextToken": committed, "attentionDpQueuesForFlush": True,
            "oneResponseQueuedAcrossBothIterations": True, "mtpDraftWidth": draft_width}


def verify_replay(lean):
    def event(earliest, latest):
        return dict(offerId="offer", attemptId="attempt", tokenId=9329, position=0,
                    earliestNs=earliest, latestNs=latest)

    path = dict(committed=event(10, 14), handedOff=event(19, 21), imported=event(50, 58),
                emitted=event(93, 97), received=event(99, 101), fixedReleaseReadyLatestNs=70,
                fixedReleaseReadyEarliestNs=63)
    row = dict(offerId="offer", clientTtftNs=100, decodeIntervalNs=65, transfer=path)
    payload = dict(schemaVersion=1, kind="serving-first-token", targetNs=80, offers=[row])
    verdict = audit.check(lean, payload, "accepted", command=CHECK)
    details = verdict["details"]
    if (details["p90ModelingEarlierEmissionAfterImportNs"], details["afterImportCrossings"]) != (77, 1):
        raise ValueError("replay ignored the independent readiness floor or clock uncertainty")
    decision = details["directReleaseDecision"]
    if (decision["classification"], decision["coveredOptimisticP90Ns"]) != (
            "covered_conservative_model_reaches_target", 66):
        raise ValueError("the certified release interval does not include both clock bounds")
    for target, expected in ((70, "clock_or_release_bounds_straddle_target"),
                             (60, "optimistic_joined_decode_misses_target")):
        narrowed = audit.check(lean, {**payload, "targetNs": target}, "accepted", command=CHECK)["details"]
        if narrowed["directReleaseDecision"]["classification"] != expected:
            raise ValueError("first-token target decision ignored the optimistic release bound")
    controls = {}
    for name, stage, field, value in (
            ("differentToken", "received", "tokenId", 64),
            ("differentAttempt", "handedOff", "attemptId", "stale-attempt"),
            ("differentOffer", "imported", "offerId", "different"),
            ("overlappingClockBounds", "imported", "earliestNs", 20),
            ("laterToken", "emitted", "position", 1),
            ("unboundClientTtft", "received", "latestNs", 99)):
        changed = deepcopy(row)
        changed["transfer"][stage][field] = value
        controls[name] = audit.check(lean, {**payload, "offers": [changed]}, "rejected", command=CHECK)["reason"]
    unobserved = {**row, "offerId": "unobserved", "transfer": None}
    partial = audit.check(lean, {**payload, "offers": [row, unobserved]}, "accepted", command=CHECK)["details"]
    if (partial["p90ModelingEarlierEmissionAfterImportNs"] != 100 or partial["offersWithModeledAdvance"] != 1
            or partial["directReleaseDecision"]["classification"] != "unobserved_paths_can_change_target_decision"):
        raise ValueError("replay assigned a reduction to an unobserved path")
    screen_payload = {**payload, "decodeAdvanceCapsNs": [19, 20, 40], "offers": [row, {
        **unobserved, "clientTtftNs": 82, "decodeIntervalNs": None,
    }]}
    budget = audit.check(lean, screen_payload, "accepted", command=CHECK)["details"]["decodeAdvanceBudget"]
    if (budget["additionalCrossingsRequired"] != 2 or budget["joinedDecode"]["minimumCapForTargetNs"] is not None
            or [cap["additionalCrossings"] for cap in budget["joinedDecode"]["caps"]] != [0, 1, 1]):
        raise ValueError("capped screen mishandled an exact crossing or an unjoined late offer")
    single = audit.check(lean, {**screen_payload, "offers": [row]}, "accepted", command=CHECK)["details"]["decodeAdvanceBudget"]
    if single["joinedDecode"]["minimumCapForTargetNs"] != 20:
        raise ValueError("capped screen misidentified the threshold for a crossing")
    controls["duplicateOffer"] = audit.check(lean, {**payload, "offers": [row, row]}, "rejected", command=CHECK)["reason"]
    controls["outputPrecedesFirstContent"] = audit.check(
        lean, {**payload, "offers": [{**row, "clientTtfoNs": 99}]}, "rejected", command=CHECK)["reason"]
    later = audit.check(lean, {**payload, "offers": [{**row, "clientTtfoNs": 113}]}, "accepted", command=CHECK)["details"]
    if later["firstOutputDelayP90Ns"] != 13 or later["offersWithLaterFirstOutput"] != 1:
        raise ValueError("replay did not preserve the paired delay from first content to first output")
    joint = {"schemaVersion": 1, "kind": "serving-stage-advance", "targetNs": 80,
             "prefillCapsNs": [9, 10], "decodeCapsNs": [0, 10],
             "offers": [{"offerId": "offer", "clientTtftNs": 100, "prefillBudgetNs": 10, "decodeBudgetNs": 15}]}
    joint_verdict = audit.check(lean, joint, "accepted", command=CHECK_STAGES)["details"]["screen"]
    if (joint_verdict["decodeCases"][0]["prefillAfterDecode"]["minimumCapForTargetNs"] is not None
            or joint_verdict["decodeCases"][1]["prefillAfterDecode"]["minimumCapForTargetNs"] != 10):
        raise ValueError("joint replay assigned savings to different requests or exceeded a per-stage cap")
    impossible = {**joint, "offers": [{**joint["offers"][0], "prefillBudgetNs": 95}]}
    controls["combinedBudgetsExceedTtft"] = audit.check(lean, impossible, "rejected", command=CHECK_STAGES)["reason"]
    return {"leanVerdict": verdict, "rejectionControls": controls, "unobservedOfferRetained": True}


def prefill_worker_advance(offers, payload, screen, lean):
    """Count disjoint target crossings by the physical worker that served each offer."""
    by_worker = {}
    offer_rows = payload["offers"]
    illustrative = next(case for case in screen["decodeCases"] if case["decodeCapNs"] == ILLUSTRATIVE_DECODE_CAP_NS)
    all_caps = illustrative["prefillAfterDecode"]["caps"]
    workers = sorted({offer["prefillWorker"] for offer in offers.values() if offer["stages"] is not None})
    for worker in workers:
        rows = [{**row, "prefillBudgetNs": row["prefillBudgetNs"]
                 if offers[row["offerId"]].get("prefillWorker") == worker else 0} for row in offer_rows]
        verdict = audit.check(lean, {**payload, "offers": rows, "decodeCapsNs": [ILLUSTRATIVE_DECODE_CAP_NS]},
                              "accepted", command=CHECK_STAGES)
        worker_case, = verdict["details"]["screen"]["decodeCases"]
        if worker_case["remainingCrossingsRequired"] != illustrative["remainingCrossingsRequired"]:
            raise ValueError("a prefill worker projection changed the decode-only control")
        by_worker[worker] = worker_case["prefillAfterDecode"]["caps"]
    needed = illustrative["remainingCrossingsRequired"]
    sweep = []
    for index, overall in enumerate(all_caps):
        counts = {worker: caps[index]["additionalCrossings"] for worker, caps in by_worker.items()}
        if sum(counts.values()) != overall["additionalCrossings"]:
            raise ValueError("physical prefill worker crossings do not partition the all-worker result")
        ordered = sorted(counts.values(), reverse=True)
        best = [sum(ordered[:count]) for count in range(len(ordered) + 1)]
        sweep.append({"prefillCapNs": overall["capNs"], "crossingsByWorker": counts,
                      "bestCrossingsByWorkerCount": best,
                      "fewestWorkersForTarget": next((count for count, reached in enumerate(best) if reached >= needed), None)})
    return {"decodeCapNs": ILLUSTRATIVE_DECODE_CAP_NS, "prefillCrossingsRequired": needed, "caps": sweep}


def shared_prefill_windows(payload, placement, spans, measured, lean):
    """Bound a common profiler window after the illustrative decode advance."""
    decode_cap = placement["decodeCapNs"]
    required = placement["prefillCrossingsRequired"]
    if not required:
        return []
    results = []
    duration = (measured[1] - measured[0]) // NS_PER_SECOND
    for cell in placement["caps"]:
        cap = cell["prefillCapNs"]
        if cell["fewestWorkersForTarget"] is None:
            continue
        candidates = []
        for row in payload["offers"]:
            needed = (row["clientTtftNs"] - min(decode_cap, row["decodeBudgetNs"]) - payload["targetNs"])
            if 0 < needed <= min(cap, row["prefillBudgetNs"]):
                candidates.append((*spans[row["offerId"]], needed))
        if len(candidates) != cell["bestCrossingsByWorkerCount"][-1]:
            raise ValueError("wrong prefill candidates for the checked all-worker budget")
        for contain in (False, True):
            def best(seconds):
                return crossing_window(candidates, seconds * NS_PER_SECOND, measured, contain=contain)

            durations = range(1, duration + 1)
            index = bisect_left(durations, required, key=lambda seconds: best(seconds)["offers"])
            minimum = durations[index] if index < len(durations) else None
            settings = {seconds for seconds in (60, 180, 240, minimum) if seconds and seconds <= duration}
            tested = [{"durationSeconds": seconds, **best(seconds)} for seconds in sorted(settings)]
            if minimum is not None:
                selected = next(row for row in tested if row["durationSeconds"] == minimum)
                start = measured[0] + selected["startRelativeToMeasuredNs"]
                end = start + minimum * NS_PER_SECOND
                clipped = []
                for row in payload["offers"]:
                    budget = 0
                    if row["prefillBudgetNs"]:
                        first, last = spans[row["offerId"]]
                        if not contain or start <= first <= last <= end:
                            budget = max(0, min(last, end) - max(first, start))
                    clipped.append({**row, "prefillBudgetNs": budget})
                verdict = audit.check(lean, {**payload, "offers": clipped, "prefillCapsNs": [cap],
                                             "decodeCapsNs": [decode_cap]}, "accepted", command=CHECK_STAGES)
                case, = verdict["details"]["screen"]["decodeCases"]
                measured_cap, = case["prefillAfterDecode"]["caps"]
                if (measured_cap["additionalCrossings"] != selected["offers"]
                        or (minimum > 1 and best(minimum - 1)["offers"] >= required)):
                    raise ValueError("Lean and the minimum common profiler window disagree")
                selected["optimisticP90Ns"] = measured_cap["optimisticP90Ns"]
            results.append({"prefillCapNs": cap, "requiresFullPrefillSpan": contain,
                            "minimumWindowSeconds": minimum, "testedWindows": tested})
    return results


def joint_stage_advance(offers, spans, measured, lean):
    rows = []
    for offer_id, offer in offers.items():
        prompt = offer["reportedPrompt"]
        stages = offer["stages"] or {}
        prefill_cohort = (prompt is not None and prompt["tokens"] >= 65536
                          and 2 * prompt["cacheReadTokens"] >= prompt["tokens"])
        rows.append({"offerId": offer_id, "clientTtftNs": offer["clientTtftNs"],
                     "prefillBudgetNs": stages.get("prefillGenerateNs", 0) if prefill_cohort else 0,
                     "decodeBudgetNs": stages.get("decodeGenerateNs", 0)})
    prefill_caps = [250_000_000, 500_000_000, 750_000_000, 1_000_000_000, 2_000_000_000]
    decode_caps = [0, ILLUSTRATIVE_DECODE_CAP_NS, 250_000_000, 500_000_000, 1_000_000_000]
    payload = {"schemaVersion": 1, "kind": "serving-stage-advance", "targetNs": TARGET_NS,
               "prefillCapsNs": prefill_caps, "decodeCapsNs": decode_caps, "offers": rows}
    verdict = audit.check(lean, payload, "accepted", command=CHECK_STAGES)
    screen = verdict["details"]["screen"]
    rank = (90 * len(rows) + 99) // 100
    baseline_at_target = sum(row["clientTtftNs"] <= TARGET_NS for row in rows)
    for capped in screen["decodeCases"]:
        after_decode = [(row["clientTtftNs"] - min(capped["decodeCapNs"], row["decodeBudgetNs"]), row["prefillBudgetNs"])
                        for row in rows]
        needed = max(0, rank - sum(ttft <= TARGET_NS for ttft, _ in after_decode))
        gaps = sorted(ttft - TARGET_NS for ttft, budget in after_decode if 0 < ttft - TARGET_NS <= budget)
        minimum = 0 if needed == 0 else gaps[needed - 1] if needed <= len(gaps) else None
        if (capped["remainingCrossingsRequired"] != needed
                or capped["prefillAfterDecode"]["minimumCapForTargetNs"] != minimum):
            raise ValueError("Lean and the per-offer residual budget disagree")
        for combination in capped["prefillAfterDecode"]["caps"]:
            projected = sorted(ttft - min(combination["capNs"], budget) for ttft, budget in after_decode)
            crossings = sum(ttft <= TARGET_NS for ttft in projected)
            if (combination["optimisticP90Ns"], combination["additionalCrossings"]) != (
                    projected[rank - 1], crossings - baseline_at_target - capped["additionalDecodeOnlyCrossings"]):
                raise ValueError("Lean and the direct per-offer replay disagree on combined savings")
    placement = prefill_worker_advance(offers, payload, screen, lean)
    return {"scope": "Optimistic direct advances in joined engine intervals with all other work fixed. "
                     "Prefill credit is limited to >=65,536-token prompts with at least half reported as cache reads. "
                     "A single Rubin interval motivates one hypothetical decode cap.", "leanVerdict": verdict,
            "physicalPrefillWorkers": placement,
            "sharedPrefillWindows": shared_prefill_windows(payload, placement, spans, measured, lean)}


def archive_replay(archive, lean, reference):
    paths = {name: archive / location for name, location in {
        "job": "job.zip", "benchmark": "bmk.zip", "client": "client.zip", "trace": "extracted/otel/traces.jsonl",
    }.items()}
    hashes = {name: audit.sha256(path) for name, path in paths.items()}
    if any(digest != reference["inputSha256"][name] for name, digest in hashes.items()):
        raise ValueError("client, job, benchmark or trace differs from the pinned c640 archive")
    job = audit.load_one(paths["job"])
    if (job["versions"]["inferencex_sha"], job["image"], job["recipe_fingerprint"]) != (
            reference["runSourceRevision"], reference["image"], reference["recipeFingerprint"]):
        raise ValueError("c640 job identity differs from the checked archive")
    logs = sorted((archive / "extracted").glob("*_prefill_w?.out"))
    worker_zero, = (path for path in logs if path.name.endswith("_prefill_w0.out"))
    workers = audit.prefill_logs(worker_zero, [path for path in logs if path != worker_zero])
    worker_hashes = {worker: audit.sha256(path) for worker, path in workers.items()}
    if worker_hashes != {"prefillWorker0": reference["inputSha256"]["prefill_log"], **reference["prefillPeerLogsSha256"]}:
        raise ValueError("prefill worker logs differ from the pinned c640 archive")
    fields = defaultdict(set)
    outcomes, phases = audit.clients(paths["client"], fields=fields, include_first_output=True)
    groups, spans = audit.traces(paths["trace"], outcomes, fields=fields)
    attempts = {}
    coverage, placement = audit.correlate(groups, outcomes, audit.prefill_endpoints(workers), first_token_attempts=attempts)
    prefill_spans = {}
    for (trace_id, _), attempt in attempts.items():
        span, = groups[trace_id][("engine.generate", "prefill")]
        prefill_spans[attempt["offerId"]] = (span.start, span.end)
    del groups
    if (coverage != reference["clientJoinCoverage"] or placement != reference["prefillPlacementCoverage"]
            or placement.get("joined") != coverage.get("joined") or spans != reference["traceSpanCounts"] or
            len(attempts) != coverage["joined"] or len({attempt["offerId"] for attempt in attempts.values()}) != len(attempts) or
            any(attempt["prefillSpanId"] == attempt["decodeSpanId"] for attempt in attempts.values())):
        raise ValueError("first-token replay did not preserve the original archive join")
    with ZipFile(paths["client"]) as client:
        window = json.loads(client.read(audit.PROFILE_WINDOW), parse_float=Decimal)
    measured = tuple(round(window[f"benchmark_{key}_time_unix"] * NS_PER_SECOND) for key in ("start", "end"))
    if measured[0] >= measured[1] or window["completed"] != len(outcomes):
        raise ValueError("the measured profiling window must account for every archived offer")
    rows = [{"offerId": offer_id, "clientTtftNs": row["clientTtftNs"],
             "clientTtfoNs": row.get("clientTtfoNs"),
             "decodeIntervalNs": row["stages"]["decodeGenerateNs"] if row["stages"] is not None else None}
            for offer_id, row in outcomes.items()]
    caps = [50_000_000, 100_000_000, 250_000_000, 500_000_000, 750_000_000, 1_000_000_000, 2_000_000_000]
    verdict = audit.check(lean, dict(schemaVersion=1, kind="serving-first-token", targetNs=TARGET_NS, offers=rows,
                                    decodeAdvanceCapsNs=caps),
                          "inconclusive", command=CHECK)
    details = verdict["details"]
    known = reference["leanVerdict"]["details"]
    if (details["offers"], details["clientP90Ns"], details["p90RemovingJoinedDecodeIntervalsNs"], phases["warmup"]) != (
            known["profiledRequests"], known["clientP90Ns"], known["p90WithoutDecodeGenerateNs"], reference["warmupRequests"]):
        raise ValueError("first-token replay did not reproduce the archived p90 and hypothetical interval removal")
    baseline_at_target = sum(row["clientTtftNs"] <= TARGET_NS for row in rows)
    required = max(0, (90 * len(rows) + 99) // 100 - baseline_at_target)
    gaps = sorted(row["clientTtftNs"] - TARGET_NS for row in rows
                  if 0 < row["clientTtftNs"] - TARGET_NS <= (row["decodeIntervalNs"] or 0))
    budget = details["decodeAdvanceBudget"]
    minimum = 0 if required == 0 else gaps[required - 1] if len(gaps) >= required else None
    if (budget["baselineAtOrBelowTarget"], budget["additionalCrossingsRequired"],
            budget["joinedDecode"]["maximumAdditionalCrossings"], budget["joinedDecode"]["minimumCapForTargetNs"]) != (
            baseline_at_target, required, len(gaps), minimum):
        raise ValueError("Lean and the independent archived-offer calculation disagree on the target budget")
    return {"slurmJobId": reference["slurmJobId"], "runSourceRevision": reference["runSourceRevision"],
            "image": reference["image"], "recipeFingerprint": reference["recipeFingerprint"], "configSha256": BASELINE_SHA,
            "archiveInputSha256": hashes, "clientRecordsByPhase": dict(phases), "traceSpanCounts": dict(spans),
            "independentlyBoundBackendAttempts": len(attempts),
            "jointStageAdvance": {**joint_stage_advance(outcomes, prefill_spans, measured, lean),
                                  "prefillWorkerLogsSha256": worker_hashes},
            "observedFields": {key: sorted(values) for key, values in fields.items()}, "leanVerdict": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    baseline = read_baseline(args.archive / "extracted/config.yaml")
    spec = baseline["roles"]["decode"]["args"]["speculative_config"]
    if spec["decoding_type"] != "MTP":
        raise ValueError("the first-token fixture must use the archived MTP setting")
    report = {"schemaVersion": 1, "kind": "glm-c640-first-token-provenance", "engineRevision": REVISION,
              "engineSourceReplay": source_replay(args.archive / "source", spec["max_draft_len"]),
              "syntheticClockControls": verify_replay(args.lean),
              "archive": archive_replay(args.archive, args.lean, json.loads(REFERENCE.read_bytes())),
              "measurementScope": "Pinned source with mocked scheduling and queue boundaries, plus native archived timing. "
                                  "No joined token identities or measured release gain."}
    args.output.write_bytes(json_bytes(report))


if __name__ == "__main__":
    main()
