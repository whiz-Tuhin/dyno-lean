"""Rehearse a shared first-token response vote in the pinned c640 executor."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import gzip
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock

import yaml

from dynosim.capture import json_bytes
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .prepare_glm_c640_capture import read_baseline
from .qualify_glm_c640_workspace import native_function
from .stage_glm_prefill_trace import EXECUTOR, REVISION, SOURCES
from .vllm_nixl_receive_probe import patch_source


WORLD = 32
MAX_BATCH = 5
ARGUMENTS_SHA = "a8166cefaac688a779b56c8627c866f351a75de29b31b34bc04c9bff1cec00e0"
KIND = "glm-first-token-queue-vote"
VOTE = "            batch_sizes = self.dist.tp_cp_allgather_int64(\n                [scheduled_batch.batch_size])[:, 0]\n"
HINTED_VOTE = """            may_prepare = any(
                request.py_batch_idx is None and not request.is_dummy
                and not request.is_finished and request.context_phase_params is not None
                and len(request.context_phase_params.first_gen_tokens or ()) == 1
                and (request.py_decoding_iter == 1
                     or request.is_disagg_generation_transmission_complete)
                for request in scheduled_batch.generation_requests)
            vote_words = self.dist.tp_cp_allgather_int64(
                [2 * scheduled_batch.batch_size + int(may_prepare)])[:, 0]
            batch_sizes = vote_words // 2
            self.may_gather_first_token = bool(batch_sizes.all() and (vote_words % 2).any())
"""


def archived_settings(archive):
    baseline = read_baseline(archive / "config.yaml")
    decode = yaml.safe_load((archive / "trtllm_config_decode.yaml").read_bytes())
    if (baseline["roles"]["decode"]["gpus"], decode["max_batch_size"], decode["pipeline_parallel_size"],
            decode["enable_attention_dp"], decode["speculative_config"]["decoding_type"]) != (WORLD, MAX_BATCH, 1, True, "MTP"):
        raise ValueError("the vote rehearsal needs the archived 32-rank attention-DP decode topology")
    log, = archive.glob("*_decode_w0.out")
    raw = log.read_text(errors="replace")
    stock = set(re.findall(
        r"\b(enable_early_first_token_response|disable_overlap_scheduler|enable_client_io_during_gpu_wait|enable_packed_sync)=(True|False)\b",
        raw))
    backend = set(re.findall(r"cache_transceiver_config=CacheTransceiverConfig\(backend='([^']+)'", raw))
    connectors = set(re.findall(r"\bkv_connector_config=([^\s(]+)", raw))
    if (backend != {"NIXL"} or connectors != {"None"} or len(stock) != 4
            or any(value != "False" for _, value in stock)):
        raise ValueError("archived decode startup must expose disabled response staging, unpacked scheduling and NIXL without a connector")
    return {name: value == "True" for name, value in stock} | {"cacheTransceiver": "NIXL", "decodeKvConnector": None}


def existing_option(source):
    if sha256(source.read_bytes()).hexdigest() != ARGUMENTS_SHA:
        raise ValueError("expected the argument validator from the archived TensorRT-LLM revision")
    log = Mock()
    validate = native_function(source, "validate_early_first_token_response", {"logger": log}, "TorchLlmArgs")
    verdicts = {}
    for name, overlap, backend, expected in (
        ("archived_disaggregation_requested", True, "NIXL", False),
        ("aggregated_control", True, None, True),
        ("overlap_disabled_control", False, None, False),
    ):
        args = NS(enable_early_first_token_response=True, disable_overlap_scheduler=not overlap,
                  cache_transceiver_config=NS(backend=backend))
        if validate(args) is not args or args.enable_early_first_token_response is not expected:
            raise ValueError("the native option did not resolve as expected")
        verdicts[name] = args.enable_early_first_token_response
    return verdicts


def request_state(*, ready=False, iteration=0, batch_index=None, tokens=(9329,), finished=False):
    return NS(py_request_id=27, py_batch_idx=batch_index, py_decoding_iter=iteration, py_beam_width=1,
              is_dummy=False, is_finished=finished, is_disagg_generation_transmission_complete=ready,
              context_phase_params=NS(first_gen_tokens=list(tokens), draft_tokens=[11, 12]))


def actual_first_token_paths(executor):
    import_token = native_function(executor, "_import_first_gen_tokens", {"LlmRequest": object})
    prepare = native_function(executor, "_prepare_disagg_gen_transmission_complete", {
        "ScheduledRequests": NS, "ResourceManagerType": NS(SEQ_SLOT_MANAGER="seq", KV_CACHE_MANAGER="kv"),
        "_rebuild_disagg_imported_cache": Mock(), "_import_first_gen_tokens": import_token,
        "disagg_diagnostics": NS(DISAGG_TRANSFER_DIAGNOSTICS_ENABLED=False, suppress_diagnostic_errors=nullcontext),
    }, "PyExecutor")
    emit = native_function(executor, "_handle_first_token_response", {
        "logger": Mock(), "prepare_response": lambda req, **_: tuple(req.imported) or None,
    }, "PyExecutor")

    # The snapshots are taken at the existing collective. Receive and sampler decisions happen after it.
    cases = (
        ("newly_imported_after_vote", request_state(ready=True), True, True, True, True),
        ("completion_arrives_after_vote", request_state(), True, True, False, True),
        ("receive_withdrawn_after_vote", request_state(ready=True), False, True, True, False),
        ("sampler_rejects_after_vote", request_state(ready=True), True, False, True, False),
        ("imported_without_first_decode", request_state(iteration=1), False, True, True, True),
        ("already_ran_first_decode", request_state(iteration=1, batch_index=0), False, True, False, False),
        ("remote_tail_without_context_token", request_state(ready=True, tokens=()), False, True, False, False),
    )
    observed = []
    for name, at_vote, completion, sampler_accepts, hint, expected_response in cases:
        request = deepcopy(at_vote)
        request.imported = [9329] if request.py_decoding_iter == 1 else []
        request.add_new_token = lambda token, _beam: request.imported.append(token)
        pending, enqueue = [], Mock()
        disagg = NS(completed_gen_receives=lambda _: [request] if completion else [],
                    try_finish_gen_receive=Mock(return_value=completion))
        fixture = NS(disagg=disagg, resource_manager=NS(resource_managers={"seq": Mock()}), _setup_sampler_step=Mock(),
                     enable_spec_decode=True, model_engine=NS(max_total_draft_tokens=6), draft_model_engine=None,
                     _update_sampler_state_for_disagg_gen_request=Mock(return_value=sampler_accepts),
                     _maybe_prepend_logprobs_and_logits=Mock(), enable_attention_dp=True, dist=NS(world_size=WORLD),
                     _pending_transfer_responses=pending, _enqueue_responses=enqueue, _has_prepended_logits=Mock())
        scheduled = NS(generation_requests=[request])
        prepare(fixture, scheduled)
        emit(fixture, scheduled, ride_transfer_flush=True)
        enqueue.assert_not_called()
        if pending != ([(27, (9329,))] if expected_response else []):
            raise ValueError(f"{name}: the native import and response path did not preserve the expected first token")
        observed.append((name, at_vote, hint, bool(pending)))
    return observed


def rehearse_vote(executor, temporary):
    import numpy as np

    original = executor.read_bytes()
    if sha256(original).hexdigest() != SOURCES[EXECUTOR]:
        raise ValueError("expected the pinned c640 PyExecutor source")
    candidate = temporary / "candidate.py"
    candidate.write_bytes(patch_source(original.decode(), ((VOTE, HINTED_VOTE),), EXECUTOR))
    stock_vote, candidate_vote = (native_function(path, "_can_queue", {}, "PyExecutor") for path in (executor, candidate))

    def vector(ranks):
        return [rank in ranks for rank in range(WORLD)]

    base = [1 + rank % MAX_BATCH for rank in range(WORLD)]
    scenarios = [
        ("steady_decode", base, vector(set()), vector(set())),
        ("preparation_declined_after_vote", base, vector({7}), vector(set())),
        ("became_ready_after_vote", base, vector(set()), vector({31})),
        ("several_responses", base, vector({0, 5, 31}), vector({0, 31})),
        ("empty_world", [0] * WORLD, vector(set()), vector(set())),
    ]
    for rank in range(WORLD):
        scenarios.append((f"one_producer_{rank}", base, vector({rank}), vector({rank})))
        empty = base.copy()
        empty[rank] = 0
        scenarios.append((f"empty_rank_{rank}", empty, vector({(rank + 1) % WORLD}), vector(set())))

    shaped = [(name, sizes, hints, prepared, [[request_state(ready=True)] if hint else [] for hint in hints])
              for name, sizes, hints, prepared in scenarios]
    witnessed = actual_first_token_paths(executor)
    for index, (name, request, hint, response) in enumerate(witnessed):
        rank = WORLD - 1 - index
        scheduled = [[request] if peer == rank else [] for peer in range(WORLD)]
        shaped.append((name, base, vector({rank} if hint else set()), vector({rank} if response else set()), scheduled))

    rows = []
    for name, sizes, hints, prepared, scheduled in shaped:
        words = [2 * size + int(hint) for size, hint in zip(sizes, hints, strict=True)]

        def inspect_rank(method, rank, sent, collective):
            count = 0

            def gather(input_words):
                nonlocal count
                count += 1
                if input_words != [sent[rank]]:
                    raise ValueError("the rank widened or changed its native vote")
                return np.asarray(collective, dtype=np.int64).reshape(WORLD, 1)

            dist = NS(tp_cp_allgather_int64=gather, cp_size=1, tp_rank=rank)
            fixture = NS(model_engine=NS(), _dspark_adp_shape_cache_enabled=lambda: False, enable_attention_dp=True,
                         dist=dist)
            ready = method(fixture, NS(batch_size=sizes[rank], generation_requests=scheduled[rank]))
            if count != 1:
                raise ValueError("the candidate must make the same single native vote call")
            return ready, getattr(fixture, "may_gather_first_token", False)

        stock = [inspect_rank(stock_vote, rank, sizes, sizes)[0] for rank in range(WORLD)]
        candidate = [inspect_rank(candidate_vote, rank, words, words) for rank in range(WORLD)]
        gather = [item[1] for item in candidate]
        rows.append({"name": name, "batchSizes": sizes, "mayPrepare": hints, "responsePrepared": prepared,
                     "controlWords": words, "nativeReady": stock, "candidateReady": [item[0] for item in candidate],
                     "earlyGatherByRank": gather,
                     "earlyResponses": [ready and early for ready, early in zip(prepared, gather, strict=True)],
                     "lateResponses": [ready and not early for ready, early in zip(prepared, gather, strict=True)]})
    return rows, [{"case": name, "hintBeforeImport": hint, "nativeFirstTokenPrepared": prepared}
                  for name, _, hint, prepared in witnessed]


def qualify(archive, args_source, executor, lean):
    with TemporaryDirectory(prefix="dyno-glm-response-vote-") as temporary:
        cases, native_paths = rehearse_vote(executor, Path(temporary))
    witness = {"schemaVersion": 1, "kind": KIND, "world": WORLD, "maxBatch": MAX_BATCH, "cases": cases}
    verdict = check(lean, witness, "accepted", command="check-first-token-queue-vote")
    controls = {}
    completed_index = next(index for index, row in enumerate(cases) if row["name"] == "newly_imported_after_vote")
    for name, case, field, rank, value in (
        ("peer_skipped_collective", 5, "earlyGatherByRank", 31, False),
        ("empty_rank_treated_as_ready", 6, "candidateReady", 0, (True, True)),
        ("late_ready_response_dropped", 2, "lateResponses", 31, False),
        ("response_published_twice", 5, "lateResponses", 0, True),
        ("completed_receive_omitted_from_vote_word", completed_index, "controlWords", 31,
         2 * cases[completed_index]["batchSizes"][31]),
    ):
        changed = deepcopy(witness)
        changed["cases"][case][field][rank] = value
        controls[name] = check(lean, changed, "rejected", command="check-first-token-queue-vote")["reason"]
    result = {"schemaVersion": 1, "kind": KIND + "-qualification", "status": "cpu_qualified",
              "scope": "Exact pinned flag validator, queue vote, receive import and response preparation with a stand-in collective and scripted transport and sampler results. Early delivery remains modeled.",
              "archivedSlurmJobId": "48819", "engineRevision": REVISION, "argumentsSha256": ARGUMENTS_SHA,
              "executorSha256": SOURCES[EXECUTOR], "runtimeSettings": archived_settings(archive),
              "nativeEarlyResponseOption": existing_option(args_source), "leanVerdict": verdict,
              "negativeControls": controls, "nativeReadinessPaths": native_paths,
              "nextGate": "Measure how often a prepared response waits for the existing gather, then qualify actual early delivery, errors, and inter-token latency before a serving claim."}
    return result, witness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "args-source", "executor", "output", "witness"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    result, witness = qualify(args.archive, args.args_source, args.executor, args.lean)
    encoded = gzip.compress(json_bytes(witness), mtime=0)
    args.witness.write_bytes(encoded)
    args.output.write_bytes(json_bytes({**result, "witnessSha256": sha256(encoded).hexdigest()}))


if __name__ == "__main__":
    main()
