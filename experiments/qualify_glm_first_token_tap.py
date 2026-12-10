"""Exercise the pinned OpenEngine formatter and its first-token observation hooks."""

import ast
import base64
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, Iterable, Optional, Tuple
from unittest.mock import Mock, patch

from google.protobuf import struct_pb2

from .audit_glm_c640 import Span, correlate
from .check_glm_first_token_tap import check_local_release_ceiling, summarize
from .qualify_glm_c640_workspace import native_function
from .stage_glm_prefill_trace import EXECUTOR, FIRST_TOKEN_DEPENDENCIES, GRPC, PROBE, REVISION, RESULT, RESULT_SHA256


class Message(NS):
    def HasField(self, name):
        return getattr(self, name, None) is not None


class Session(Message):
    def __init__(self, **fields):
        super().__init__(attributes_struct=struct_pb2.Struct(), endpoints=[], **fields)


def source_members(path, names, namespace):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FIRST_TOKEN_DEPENDENCIES[path.name]:
        raise ValueError(f"the formatter fixture needs pinned {path.name}")
    tree = ast.parse(raw)
    members = [node for node in tree.body if getattr(node, "name", None) in names]
    if len(members) != len(names):
        raise ValueError(f"missing fixture source in {path.name}")
    exec(compile(ast.Module(body=members, type_ignores=[]), path, "exec"), namespace)


def context_result_fixture(packet, source, tap):
    if sha256((source / RESULT).read_bytes()).hexdigest() != RESULT_SHA256:
        raise ValueError(f"context-result fixture needs the pinned {REVISION} source")
    path = packet / "overlay" / RESULT
    method = next(node for node in ast.walk(ast.parse(path.read_bytes()))
                  if isinstance(node, ast.FunctionDef) and node.name == "_handle_response")
    branch = next(node for node in ast.walk(method) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "context_phase_params is not None")
    context = NS(first_gen_tokens=[9329], draft_tokens=[11, 12], req_id=27, opaque_state=b"opaque",
                 ctx_dp_rank=0, disagg_info_endpoint="fixture")
    result = NS(disaggregated_params=None, id=2)
    body = compile(ast.Module(body=[branch], type_ignores=[]), path, "exec")
    for remote_tail in (None, 8192):
        exec(body, {"self": result, "response_result": NS(remote_tail_start=remote_tail), "context_phase_params": context,
                    "dataclasses": NS(replace=lambda old, **fields: NS(**(vars(old) | fields))),
                    "DisaggregatedParams": NS, "dyno_trace": tap})
        if result._disaggregated_params.first_gen_tokens != ([9329] if remote_tail is None else []):
            raise ValueError("observing the context result changed the transported token")


def trace_attempt_fixture(trace_id, before, after):
    request = "request"
    prefill = "dynamo-prefill"
    decode = "dynamo-decode"
    identity = ("instance", "epoch", "operation")
    groups = {trace_id: {
        "http": {Span("http", None, "dynamo-frontend", 1, 200, ("offer",), request, 109)},
        ("request.dispatch", "prefill"): {Span("prefill-dispatch", None, prefill, 5, 60, identity, request)},
        ("engine.generate", "prefill"): {Span(before, "prefill-dispatch", prefill, 10, 50, None, request)},
        ("request.dispatch", "decode"): {Span("decode-dispatch", None, decode, 76, 111, identity, request)},
        ("engine.generate", "decode"): {Span(after, "decode-dispatch", decode, 78, 110, None, request)},
        ("worker.admission", "decode"): {Span("admit", None, decode, 64, 70, identity, request)},
        ("response.streaming.decode", "decode"): {Span("stream", None, decode, 112, 122, identity, request)},
    }}
    attempts = {}
    correlate(groups, {"offer": {"clientTtftNs": 109}}, {}, first_token_attempts=attempts)
    return attempts


def response_gather_fixture(packet, source, *, require_transfer_queue=False, require_selective_flush=False,
                            require_gather_owner=False, require_rank_timing=False):
    records = []
    logger = NS(info=lambda line: records.append(json.loads(line.removeprefix("DYNO_LEAN_GLM_PREFILL "))))
    spec = importlib.util.spec_from_file_location("response_gather_fixture", packet / "overlay" / PROBE)
    tap = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"tensorrt_llm.logger": NS(logger=logger)}), patch.dict("os.environ", {
        "DYNO_LEAN_GLM_PREFILL_TRACE": "0", "DYNO_LEAN_GLM_FIRST_TOKEN": "1", "DYNO_LEAN_GLM_TRACE_SCOPE": "fixture",
        "DYNO_LEAN_GLM_FIRST_TOKEN_RESPONSE_GATHER": "1", "DYNO_LEAN_GLM_FIRST_TOKEN_STRIDE": "1",
    }):
        spec.loader.exec_module(tap)
    if not tap.RESPONSE_GATHER or not tap.FIRST_TOKEN_CLOCK or tap.ENABLED:
        raise ValueError("the response gather fixture needs the decode-only trace")
    tap.monotonic_ns = iter(range(1000, 1100)).__next__

    def exercise(path, *, deferred, merge, terminal=False, duplicate=False):
        calls = []
        response = NS(client_id=2, request_id=77, result=NS(is_final=terminal))
        request = NS(py_client_id=2, py_request_id=77, request_id=77, py_decoding_iter=1,
                     py_batch_idx=None, is_child=False, context_phase_params=NS(req_id=91, first_gen_tokens=[9329]))

        def gather(responses):
            calls.append(("gather", responses))
            if not require_gather_owner:
                return [responses]
            return [responses, *([[]] * 30), responses if duplicate else []]

        def route(responses):
            calls.append(("route", responses))
            return responses

        def deliver(responses):
            calls.append(("deliver", responses))

        scope = dict(dyno_trace=tap, logger=Mock(is_debug_enabled=lambda: False),
                     prepare_response=lambda *_args, **_kwargs: response,
                     Iterable=Iterable, Tuple=Tuple, LlmResponse=object)
        methods = {name: native_function(path, name, scope, "PyExecutor") for name in (
            "_handle_first_token_response", "_flush_pending_transfer_responses", "_enqueue_responses",
            "_gather_and_publish_responses")}
        executor = NS(iter_counter=17, enable_attention_dp=True, gather_all_responses=False, _stage_responses=False,
                      dist=NS(rank=0, world_size=32, mapping=NS(tp_group=range(32)), tp_gather=gather),
                      _maybe_record_hang_diagnostic_phase=Mock(), _has_prepended_logits=lambda _: False,
                      _response_channel=NS(route=route, deliver=deliver), _pending_response_terminations=[],
                      _merged_transfer_flush=None, _pending_transfer_responses=[])
        for name, fn in methods.items():
            setattr(executor, name, fn.__get__(executor))
        executor._handle_first_token_response(NS(generation_requests=[request]), ride_transfer_flush=deferred)
        if deferred:
            executor._flush_pending_transfer_responses(merge=merge)
            if merge:
                if calls or not executor._merged_transfer_flush:
                    raise ValueError("the merge path unexpectedly invoked the response collective")
                executor._enqueue_responses([])
        payload = [(77, response)]
        delivered = payload * (2 if duplicate else 1)
        expected = [("gather", payload), ("route", delivered), ("deliver", delivered)]
        if calls != expected or executor._merged_transfer_flush or executor._pending_transfer_responses:
            raise ValueError("the observed response changed native buffering, gathering or delivery")
        if getattr(executor, "_dyno_prepared_first_tokens", None):
            raise ValueError("the observer retained the native response after the gather")

    paths = ("immediate", "transfer-flush", "merged-transfer-flush")
    for deferred, merge in ((False, False), (True, False), (True, True)):
        exercise(source / EXECUTOR, deferred=deferred, merge=merge)
        exercise(packet / "overlay" / EXECUTOR, deferred=deferred, merge=merge)
    if require_selective_flush:
        paths += ("merged-terminal-response",)
        exercise(source / EXECUTOR, deferred=True, merge=True, terminal=True)
        exercise(packet / "overlay" / EXECUTOR, deferred=True, merge=True, terminal=True)
    if require_gather_owner:
        paths += ("merged-duplicate-owner",)
        exercise(source / EXECUTOR, deferred=True, merge=True, duplicate=True)
        exercise(packet / "overlay" / EXECUTOR, deferred=True, merge=True, duplicate=True)
    owners = [row for row in records if row["event"] == "firstTokenGatherOwners"]
    if require_gather_owner:
        if (len(owners) != len(paths) or any(row["world"] != 32 or row["gatherOrdinal"] != 1
                or row["iteration"] != 17 or row["owners"] != [{"nativeId": 77, "clientId": 2,
                    "ranks": [0, 31] if index == len(paths) - 1 else [0]}] for index, row in enumerate(owners))):
            raise ValueError("the pinned root did not report all contributors to the first response")
        if any(row["event"] not in {"firstTokenGatherOwners", "firstTokenResponseGather"} for row in records):
            raise ValueError("the pinned root reported a collective gap")
        records = [row for row in records if row["event"] == "firstTokenResponseGather"]
    if len(records) != len(paths) or any(row["event"] != "firstTokenResponseGather" or row["nativeId"] != 77
                               or row["clientId"] != 2 or row["contextId"] != "91" or row["tokenId"] != 9329
                               or row["rank"] != 0 or row["mode"] != "tp-gather"
                               or not row["preparedNs"] < row["gatherStartNs"] < row["timestampNs"] for row in records):
        raise ValueError("the pinned executor did not observe one native gather per prepared token")
    result = {"nativeCases": len(paths), "rankSynchronousGatherCallsPerCase": 1, "nativeDeliveryPreserved": True,
              "paths": list(paths)}
    if require_transfer_queue:
        immediate, direct, merged = records[:3]
        queued = direct.get("transferQueue", {})
        retained = merged.get("transferQueue", {})
        if ("transferQueue" in immediate or set(queued) != {"queuedNs"} or
                not direct["preparedNs"] < queued["queuedNs"] < direct["gatherStartNs"] or
                not {"queuedNs", "mergedNs"} <= retained.keys() or
                not merged["preparedNs"] < retained["queuedNs"] < retained["mergedNs"] < merged["gatherStartNs"]):
            raise ValueError("the native transfer flush was recorded on the wrong response or boundary")
        result["mergedFlushCeilingFixture"] = merged_flush_ceiling_fixture()
        if require_selective_flush:
            if retained.get("selectiveEligible") is not True or records[3]["transferQueue"].get("selectiveEligible") is not False:
                raise ValueError("only the nonterminal prepared first token should be eligible for selective release")
            result["selectiveFlushCostFixture"] = selective_flush_cost_fixture()
        if require_gather_owner:
            result["gatherOwnershipFixture"] = {"uniqueOwnerObserved": True, "duplicateOwnerObserved": True,
                                                "rootAndProducerOrdinalsMatch": all(row["gatherOrdinal"] == 1 for row in records)}
        if require_rank_timing:
            result["rankTimingFixture"] = rank_timing_fixture(tap)
    return result


def merged_flush_fixture_inputs():
    offers = {name: {"clientTtftNs": ttft, "clientTtfoNs": ttfo, "stages": {"decodeGenerateNs": 90}}
              for name, ttft, ttfo in (("same-output", 130, 130), ("later-output", 120, 140),
                                       ("formatter-hold", 110, 110), ("unobserved", 90, 90))}
    chain = {"traceId": "trace", "internalRequestId": "request", "prefillSpanId": "prefill",
             "decodeSpanId": "decode", "contextId": "context", "tokenIds": [9329] * 7,
             "prefillClock": "a", "decodeClock": "b", "prefillResultNs": 10, "prefillHandoffNs": 20,
             "decodeReceiveNs": 30, "decodeImportNs": 40, "engineResultNs": 103, "rpcYieldNs": 107,
             "responseGather": {"preparedNs": 50, "startNs": 95, "doneNs": 101, "rank": 0, "iteration": 1,
                                "mode": "tp-gather", "transferQueue": {"queuedNs": 55, "mergedNs": 60}}}
    chains = [
        {**deepcopy(chain), "offerId": name,
         "formatter": {"inputNs": 104 if held else 103, "doneNs": 105, "laterEngineUpdates": int(held)}}
        for name, held in (("same-output", False), ("later-output", False), ("formatter-hold", True))
    ]
    return offers, chains


def merged_flush_ceiling_fixture():
    offers, chains = merged_flush_fixture_inputs()
    receipt = check_local_release_ceiling(offers, chains, 100)["details"]["mergedFlushCeiling"]
    if receipt != {"sameFormatterUpdateOffers": 2,
                   "firstContent": {"offers": 4, "baselineP90Ns": 130, "optimisticP90Ns": 110, "additionalCrossings": 2},
                   "firstOutput": {"offers": 4, "baselineP90Ns": 140, "optimisticP90Ns": 140, "additionalCrossings": 1}}:
        raise ValueError("the release projection erased held, unobserved, or later output time")
    for field, value in (("queuedNs", 49), ("mergedNs", 96)):
        altered = deepcopy(chains)
        altered[0]["responseGather"]["transferQueue"][field] = value
        try:
            check_local_release_ceiling(offers, altered, 100)
        except ValueError as error:
            if "invalid_serving_first_token_evidence" not in str(error):
                raise
        else:
            raise ValueError(f"the queue ceiling accepted an invalid {field}")
    return {"fixedOfferCeiling": receipt, "invalidQueueOrderRejected": True}


def selective_flush_cost_fixture():
    offers, chains = merged_flush_fixture_inputs()
    for chain in chains:
        gather = chain["responseGather"]
        gather["transferQueue"]["selectiveEligible"] = True
        gather["producerOrdinal"] = 12
        gather["uniqueOwner"] = {"world": 32, "rootOrdinal": 12, "rootIteration": 1, "contributors": [0]}
        gather["rankWaitNs"] = [35] * 32
    scope = "selectiveFlushCostEnvelope"
    result = check_local_release_ceiling(offers, chains, 110)["details"][scope]
    content, output = result["firstContent"], result["firstOutput"]
    if ((content["additionalCrossingsRequired"], content["additionalCrossingsWithFreeRelease"],
         content["maxExtraCostOnNewCrossingsNs"], content["maxUniformExtraLatencyAcrossAllOffersNs"]) != (2, 2, 15, 0)
            or content["coverageDecision"] != "covered_free_release_reaches_target"
            or output["classification"] != "free_release_misses_target" or output["maxExtraCostOnNewCrossingsNs"] is not None):
        raise ValueError("the cost screen confused local cost slack with a fleet-wide penalty or later first output")
    unbound = deepcopy(chains)
    del unbound[1]["responseGather"]["uniqueOwner"]
    del unbound[1]["responseGather"]["rankWaitNs"]
    missing = check_local_release_ceiling(offers, unbound, 110)["details"][scope]
    if missing["eligibleOffersWithOwner"] != 2 or missing["firstContent"]["classification"] != "free_release_misses_target":
        raise ValueError("the cost screen credited a response without proof of ownership")
    unbound[1]["responseGather"]["uniqueOwner"] = {"world": 32, "rootOrdinal": 12, "rootIteration": 1, "contributors": [0, 31]}
    try:
        check_local_release_ceiling(offers, unbound, 110)
    except ValueError as error:
        if "invalid_serving_first_token_evidence" not in str(error):
            raise
    else:
        raise ValueError("the cost screen accepted multiple contributors to a first response")
    busy = deepcopy(chains)
    for chain in busy:
        chain["responseGather"]["rankWaitNs"][31] = 0
    busy_result = check_local_release_ceiling(offers, busy, 110)["details"][scope]
    if (busy_result["eligibleOffersWithAllRankWaits"] != 3 or
            busy_result["firstContent"]["additionalCrossingsWithFreeRelease"] != 0 or
            busy_result["firstContent"]["optimisticAdditionalCrossings"] != 2):
        raise ValueError("a blocked peer must leave the credited first-token advance at zero")
    partial = deepcopy(chains)
    del partial[1]["responseGather"]["rankWaitNs"]
    partial_result = check_local_release_ceiling(offers, partial, 110)["details"][scope]
    partial_content = partial_result["firstContent"]
    if (partial_result["eligibleOffersWithAllRankWaits"] != 2 or partial_content["additionalCrossingsWithFreeRelease"] != 1
            or partial_content["optimisticAdditionalCrossings"] != 2
            or partial_content["coverageDecision"] != "incomplete_observations_can_change_target_decision"):
        raise ValueError("the cost screen treated missing peer durations as available slack")
    response = partial[1]["responseGather"]
    response["observedRankWaitNs"] = [35] + [None] * 30 + [0]
    slow_peer = check_local_release_ceiling(offers, partial, 110)["details"][scope]
    if (slow_peer["eligibleOffersWithPartialRankWaits"] != 1
            or slow_peer["firstContent"]["additionalCrossingsWithFreeRelease"] != 1
            or slow_peer["firstContent"]["optimisticAdditionalCrossings"] != 2
            or slow_peer["firstContent"]["coverageDecision"] != "incomplete_observations_can_change_target_decision"):
        raise ValueError("an untimed rank could be the critical rank even with a checked zero-wait peer")
    response["transferQueue"]["mergedNs"] = 90
    response["observedRankWaitNs"][0] = 5
    producer_limited = check_local_release_ceiling(offers, partial, 110)["details"][scope]["firstContent"]
    if (producer_limited["optimisticAdditionalCrossings"] != 1
            or producer_limited["coverageDecision"] != "optimistic_selective_release_misses_target"):
        raise ValueError("incomplete peer coverage must respect the producer's measured pre-gather interval")
    response["observedRankWaitNs"][0] = 4
    try:
        check_local_release_ceiling(offers, partial, 110)
    except ValueError as error:
        if "invalid_serving_first_token_evidence" not in str(error):
            raise
    else:
        raise ValueError("an incomplete tape cannot contradict the producing rank's measured wait")
    chains[1]["responseGather"]["transferQueue"]["selectiveEligible"] = False
    held = check_local_release_ceiling(offers, chains, 110)["details"][scope]
    if held["eligibleOffers"] != 2 or held["firstContent"]["classification"] != "free_release_misses_target":
        raise ValueError("the cost screen credited an ineligible response")
    del chains[1]["responseGather"]["transferQueue"]["mergedNs"]
    try:
        check_local_release_ceiling(offers, chains, 110)
    except ValueError as error:
        if "invalid_serving_first_token_evidence" not in str(error):
            raise
    else:
        raise ValueError("the cost screen accepted selective eligibility without an observed transfer merge")
    return {"eligibleAndHeldResponsesDifferentiated": True, "eligibilityWithoutMergeRejected": True,
            "unboundOwnerUncredited": True, "duplicateOwnerRejected": True, "fixedCostScreen": result,
            "busyPeerCreditedZero": True, "missingPeerDataUncredited": True,
            "partialEvidence": {"withoutPeerTiming": partial_content, "withZeroWaitPeer": slow_peer["firstContent"],
                                "withInsufficientProducerWait": producer_limited,
                                "inconsistentProducerRejected": True}, "clockGroupBounds": rank_clock_groups_fixture()}


def rank_clock_groups_fixture():
    offers, chains = merged_flush_fixture_inputs()
    for chain in chains:
        gather = chain["responseGather"]
        gather["transferQueue"]["selectiveEligible"] = True
        gather["producerOrdinal"] = 12
        gather["uniqueOwner"] = {"world": 32, "rootOrdinal": 12, "rootIteration": 1, "contributors": [0]}
        gather["rankWaitNs"] = [35] * 32
    target = chains[1]["responseGather"]
    target["rankWaitNs"][1] = 0
    stamps = [{"clock": "b", "mergedNs": 60, "startNs": 95} for _ in range(32)]
    stamps[1].update(mergedNs=98, startNs=98)
    target["rankGatherStamps"] = stamps

    def result():
        return check_local_release_ceiling(offers, chains, 110)["details"]["selectiveFlushCostEnvelope"]["firstContent"]

    late = result()
    stamps[1]["clock"] = "other-clock"
    separate = result()
    stamps[1].update(clock="b", mergedNs=65, startNs=65)
    early = result()
    if (late["coverageDecision"] != "optimistic_selective_release_misses_target"
            or separate["coverageDecision"] != "incomplete_observations_can_change_target_decision"
            or early["coverageDecision"] != "covered_free_release_reaches_target"):
        raise ValueError("the gather checker confused local timestamps and separate rank clocks")
    stamps[0]["clock"] = "wrong-producer-clock"
    try:
        result()
    except ValueError as error:
        if "invalid_serving_first_token_evidence" not in str(error):
            raise
    else:
        raise ValueError("the gather checker accepted a producer in a different clock domain")
    return {"latePeerOnSameClock": late, "peerOnIndependentClock": separate,
            "earlyPeerOnSameClock": early, "wrongProducerClockRejected": True}


def rank_timing_fixture(tap):
    from tempfile import TemporaryDirectory

    from .glm_first_token_rank_tape import CLOCK_ROW, join_rank_tapes

    with TemporaryDirectory(prefix="dyno-glm-rank-tape-") as directory, patch.object(tap, "RANK_TIMING_DIRECTORY", directory):
        files = {}
        for rank in range(32):
            worker = NS(iter_counter=4, dist=NS(rank=rank), _dyno_rank_merge=(4, 100 if rank == 31 else 65))
            tap.rank_gather_wait(worker, 12, 100)
            tape = worker._dyno_rank_tape
            files[rank] = Path(tape.name).name
            tape.close()
        native_v2 = tap.RANK_TIMING_ROW.size == CLOCK_ROW.size
        clocks = {rank: f"clock-{rank // 4}" for rank in range(32)} if native_v2 else {}
        expected = [(clocks[rank], 100 if rank == 31 else 65, 100) for rank in range(32)] if native_v2 else [35] * 31 + [0]
        joined, hashes = join_rank_tapes(Path(directory), files, {(12, 4), (12, 5)}, clock_rows=clocks)
        if joined != {(12, 4): expected} or len(hashes) != 32:
            raise ValueError("the rank tapes changed a producer gap or joined the wrong iteration")
        (Path(directory) / files[31]).write_bytes(b"partial")
        partial, _ = join_rank_tapes(Path(directory), files, {(12, 4)}, clock_rows=clocks)
        if partial:
            raise ValueError("a partial rank tape must give the collective zero credit")
        del files[29]
        partial, hashes = join_rank_tapes(Path(directory), files, {(12, 4)}, keep_partial=True, clock_rows=clocks)
        expected[29] = expected[31] = None
        if partial != {(12, 4): expected} or len(hashes) != 31:
            raise ValueError("the optimistic join lost valid peer timings around a missing or partial tape")
    return {"completeRankVectorVerified": True, "busyPeerRecorded": True, "partialTapeUncredited": True,
            "partialPeersPreservedForCeiling": True, "sameClockTimestampsPreserved": native_v2}


def tap_fixture(packet, source):
    records = []
    logger = NS(info=lambda line: records.append(json.loads(line.removeprefix("DYNO_LEAN_GLM_PREFILL "))))
    spec = importlib.util.spec_from_file_location("first_token_fixture_tap", packet / "overlay" / PROBE)
    tap = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"tensorrt_llm.logger": NS(logger=logger)}), patch.dict("os.environ", {
        "DYNO_LEAN_GLM_PREFILL_TRACE": "0", "DYNO_LEAN_GLM_FIRST_TOKEN": "1", "DYNO_LEAN_GLM_TRACE_SCOPE": "fixture",
    }):
        spec.loader.exec_module(tap)
    if not tap.FIRST_TOKEN or tap.ENABLED or not tap.FIRST_TOKEN_CLOCK:
        raise ValueError("first-token capture must work on decode without the prefill collector")
    formatter_hook = hasattr(tap.FirstTokenRpc, "formatted")
    if formatter_hook:
        served = (packet / "overlay" / GRPC).read_text()
        if ("                    first_token.result(result)\n"
            "                responses = _format_result(result, format_state)\n"
            "                if first_token is not None:\n"
            "                    first_token.formatted()\n") not in served:
            raise ValueError("the staged formatter call is missing its exact observation boundaries")

    directory = (source / GRPC).parent
    generated = NS(GenerateResponse=Message, TokenOutput=Message, TokenInfo=Message, PrefillReady=Message)
    python = dict(Any=Any, Optional=Optional, Sequence=Sequence, dataclass=dataclass, field=field,
                  SamplingParams=NS, generation_pb2=generated, kv_pb2=NS(KvSessionRef=Session), struct_pb2=struct_pb2,
                  base64=base64)
    source_members(directory / "formatting.py", {"_token_holdback", "_prefix_table", "_StopPrefixTracker", "_token_infos",
                                                  "_logprob_shortfall", "_delta_logprobs"}, python)
    source_members(directory / "streaming.py", {"_OpenEngineFormatState", "_format_result"}, python)
    source_members(directory / "disagg.py", {"prefill_ready_response"}, python)
    trace_id, before, after = "0123456789abcdef" * 2, "0123456789abcdef", "fedcba9876543210"
    prefill_headers = {"traceparent": f"00-{trace_id}-{before}-01"}
    decode_headers = {"traceparent": f"00-{trace_id}-{after}-01"}
    with_context_result = (packet / "overlay" / RESULT).exists()
    tap.monotonic_ns = iter(range(200, 220)).__next__
    tap.FIRST_TOKEN_CLOCK = "prefill-clock"
    if with_context_result:
        context_result_fixture(packet, source, tap)
    client_id = next(identifier for identifier in range(100) if tap._in_sample(identifier))
    unsampled = next(identifier for identifier in range(100) if not tap._in_sample(identifier))
    decode = NS(request_type="generation_only", first_gen_tokens=[9329], ctx_request_id=27, disagg_request_id=91)
    if tap.first_token_rpc("request", unsampled, decode_headers, decode, received_at=17) is not None:
        raise ValueError("unsampled decode request installed an observer")

    prefill = tap.first_token_rpc("request", 2, prefill_headers, NS(request_type="context_only"), received_at=16)
    params = NS(ctx_request_id=27, ctx_dp_rank=0, ctx_info_endpoint=None, opaque_state=b"opaque", first_gen_tokens=[9329],
                draft_tokens=[11, 12], disagg_request_id=91, schedule_style=None, ctx_usage=None, first_gen_log_probs=None)
    marker = python["prefill_ready_response"]("ctx", params, "fixture")
    serialized = marker.prefill_ready.kv_session.attributes_struct.SerializeToString(deterministic=True)
    prefill.before_yield(marker)
    prefill.before_yield(marker)
    if serialized != marker.prefill_ready.kv_session.attributes_struct.SerializeToString(deterministic=True):
        raise ValueError("the observation changed the serialized handoff")
    tap.monotonic_ns = iter(range(22, 40)).__next__
    tap.FIRST_TOKEN_CLOCK = "decode-clock"
    observer = tap.first_token_rpc("request", client_id, decode_headers, decode, received_at=21)
    tap.first_token_imported(NS(py_client_id=client_id, request_id=77, context_phase_params=NS(req_id=91)), [9329])

    def run(stop_ids, observe):
        sampling = NS(_stop_word_ids=stop_ids, include_stop_str_in_output=False, prompt_logprobs=None, logprobs=None)
        state = python["_OpenEngineFormatState"](request_id="request", sampling_params=sampling)
        chunks = []
        for tokens, output in [([9329], "A"), ([9329, 18], "AB")]:
            result = NS(error=None, outputs=[NS(index=0, token_ids=tokens, text=output, finish_reason=None, logprobs=[])])
            if observe:
                observer.result(result)
            responses = python["_format_result"](result, state)
            if observe and formatter_hook:
                observer.formatted()
            for response in responses:
                if observe:
                    observer.before_yield(response, state.token_holdback)
            chunks.append([(tuple(token.token_id for token in response.token.tokens), response.token.text)
                           for response in responses])
        return chunks

    no_stop = run([], observe=False)
    stock = run([[45, 46]], observe=False)
    recorded = run([[45, 46]], observe=True)
    if no_stop != [[((9329,), "A")], [((18,), "B")]] or stock != [[], [((9329,), "A")]] or recorded != stock:
        raise ValueError("the pinned formatter holdback or recorded response differs from stock")
    names = [row["event"] for row in records]
    prefix = ["firstTokenContextResult"] if with_context_result else []
    if names != prefix + ["firstTokenHandoff", "firstTokenHandoffReceive", "firstTokenImport", "firstTokenEngineResult",
                          "firstTokenRpcYield", "firstTokenRpcText"] or {row["tokenId"] for row in records[:-1]} != {9329}:
        raise ValueError("the observer did not preserve identity across native boundaries")
    if [row["clientId"] for row in records[-5:]] != [client_id] * 5:
        raise ValueError("the decode import and RPC boundaries did not share the selected client id")
    if (records[-2]["holdbackTokens"], records[-2]["laterEngineUpdates"]) != (1, 1):
        raise ValueError("the tap missed the holdback and the additional engine update")
    events = [{**row, "scope": f"glm-c640/48819/{row['hostname']}"} for row in records]
    summary = summarize(events, "48819")
    changed = [{**row, "clock": "unrelated-clock"} if row["event"] == "firstTokenRpcYield" else row for row in events]
    if (summary["coverage"].get("engineToRpc"), summary["coverage"].get("prefillHandoffToRpcTokenMatch"),
            summary["importToEngineResult"]["requests"], summarize(changed, "48819")["status"]) != (1, 1, 1, "inconclusive"):
        raise ValueError("the summarizer failed to join the fixture or reject unrelated clock domains")
    formatter_result, formatter_details = {}, {}
    if formatter_hook:
        formatter = summary["firstTokenFormatter"]
        if tuple(formatter[key]["p90Ns"] for key in ("waitingForEngineUpdate", "formatCall", "afterFormatToYield")) != (2, 1, 1):
            raise ValueError("the first-token interval did not preserve the later update, format call and yield boundaries")
        inverted = [{**row, "formatter": {**row["formatter"], "doneNs": row["timestampNs"] + 1}}
                    if row["event"] == "firstTokenRpcYield" else row for row in events]
        try:
            summarize(inverted, "48819")
        except ValueError as error:
            if "formatter interval conflicts" not in str(error):
                raise
        else:
            raise ValueError("the checker accepted a formatter that finished after the first token was yielded")
        formatter_result = {"formattedBoundary": formatter, "postYieldFormatterRejected": True}
        formatter_details = {"offersWithFormatterBoundary": 1, "formatterWaitForEngineUpdateP90Ns": 2,
                             "formatterCallP90Ns": 1, "formatterDoneToRpcYieldP90Ns": 1}
    chain = {}
    if with_context_result:
        attempts = trace_attempt_fixture(trace_id, before, after)
        bound_tokens = {"offer": 9329}
        proof = summarize(events, "48819", attempts=attempts, bound_tokens=bound_tokens)["chainLeanVerdict"]
        if proof["details"] != {"joinedOffers": 1, "prefillResultToHandoffP90Ns": 1,
                                "decodeReceiveToImportP90Ns": 1,
                                "decodeImportToResultP90Ns": 1, "engineResultToRpcYieldP90Ns": 4 if formatter_hook else 1,
                                **formatter_details}:
            raise ValueError("the checker did not preserve the separately clocked intervals")
        stale = [{**row, "contextId": "stale"} if row["event"] == "firstTokenImport" else row for row in events]
        if summarize(stale, "48819", attempts=attempts, bound_tokens=bound_tokens)["chainLeanVerdict"]["status"] != "inconclusive":
            raise ValueError("the checker credited an imported token from another context")
        stale = {key: {**attempt, "decodeSpanId": before} for key, attempt in attempts.items()}
        if summarize(events, "48819", attempts=stale, bound_tokens=bound_tokens)["chainLeanVerdict"]["status"] != "inconclusive":
            raise ValueError("the checker credited an unrelated backend attempt")
        try:
            summarize(events, "48819", attempts=attempts, bound_tokens={"offer": 18})
        except ValueError as error:
            if "invalid_serving_first_token_chain" not in str(error):
                raise
        else:
            raise ValueError("the checker accepted a different client token")
        chain = {"chainLeanVerdict": proof, "wrongContextInconclusive": True, "wrongBackendAttemptInconclusive": True,
                 "wrongClientTokenRejected": True}
    tap.EVENT_LIMIT = tap._rows + 1
    tap.emit("lastTestObservation")
    tap.emit("wouldTruncate")
    tap.emit("stopped")
    if len(records) != len(events) + 2 or [row["event"] for row in records[-2:]] != ["lastTestObservation", "limit"]:
        raise ValueError("the native recorder did not stop with a single overflow marker")
    limited = [{**row, "scope": f"glm-c640/48819/{row['hostname']}"} for row in records[-2:]]
    try:
        summarize(events + limited, "48819")
    except ValueError as error:
        if "reached a recorder limit" not in str(error):
            raise
    else:
        raise ValueError("the checker accepted a truncated trace")
    return {"stockChunksPreserved": True, "twoTokenStopHoldsFirstChunk": True, "events": names,
            "sameTokenAcrossWireAndDecode": True, "decodeSamplesUseEngineClientId": True,
            "differentClockRejected": True, "truncatedTraceRejected": True,
            "scope": "Pinned Python formatter and real protobuf Struct with stand-in RPC messages and engine outputs",
            **chain, **formatter_result}
