"""Rehearse a shared first-token response vote in the pinned c640 executor."""

import argparse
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
    if backend != {"NIXL"} or len(stock) != 4 or any(value != "False" for _, value in stock):
        raise ValueError("archived decode startup must explicitly expose the four disabled settings and NIXL")
    return {name: value == "True" for name, value in stock} | {"cacheTransceiver": "NIXL"}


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


def rehearse_vote(executor, temporary):
    import numpy as np

    original = executor.read_bytes()
    if sha256(original).hexdigest() != SOURCES[EXECUTOR]:
        raise ValueError("expected the pinned c640 PyExecutor source")
    candidate = temporary / "candidate.py"
    candidate.write_bytes(patch_source(original.decode(), ((VOTE,
        "            vote_words = self.dist.tp_cp_allgather_int64(\n"
        "                [2 * scheduled_batch.batch_size + int(self.may_prepare_first_token)])[:, 0]\n"
        "            batch_sizes = vote_words // 2\n"
        "            self.may_gather_first_token = bool(batch_sizes.all() and (vote_words % 2).any())\n"),), EXECUTOR))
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

    rows = []
    for name, sizes, hints, prepared in scenarios:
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
                         dist=dist, may_prepare_first_token=hints[rank])
            ready = method(fixture, NS(batch_size=sizes[rank]))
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
    return rows


def qualify(archive, args_source, executor, lean):
    with TemporaryDirectory(prefix="dyno-glm-response-vote-") as temporary:
        cases = rehearse_vote(executor, Path(temporary))
    witness = {"schemaVersion": 1, "kind": KIND, "world": WORLD, "maxBatch": MAX_BATCH, "cases": cases}
    verdict = check(lean, witness, "accepted", command="check-first-token-queue-vote")
    controls = {}
    for name, case, field, rank, value in (
        ("peer_skipped_collective", 5, "earlyGatherByRank", 31, False),
        ("empty_rank_treated_as_ready", 6, "candidateReady", 0, (True, True)),
        ("late_ready_response_dropped", 2, "lateResponses", 31, False),
        ("response_published_twice", 5, "lateResponses", 0, True),
    ):
        changed = deepcopy(witness)
        changed["cases"][case][field][rank] = value
        controls[name] = check(lean, changed, "rejected", command="check-first-token-queue-vote")["reason"]
    result = {"schemaVersion": 1, "kind": KIND + "-qualification", "status": "cpu_qualified",
              "scope": "Exact pinned flag validator and native queue-decision method with a stand-in collective. Response delivery booleans are a model.",
              "archivedSlurmJobId": "48819", "engineRevision": REVISION, "argumentsSha256": ARGUMENTS_SHA,
              "executorSha256": SOURCES[EXECUTOR], "runtimeSettings": archived_settings(archive),
              "nativeEarlyResponseOption": existing_option(args_source), "leanVerdict": verdict,
              "negativeControls": controls,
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
