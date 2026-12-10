"""Rehearse selective first-token publication at the c640 transfer flush."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace as NS
from typing import Iterable, Tuple
from unittest.mock import Mock

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .qualify_glm_c640_workspace import native_function
from .qualify_glm_first_token_queue_vote import WORLD
from .stage_glm_prefill_trace import EXECUTOR, FIRST_TOKEN_RESPONSE, FIRST_TOKEN_TRANSFER_MERGE, REVISION, SOURCES
from .vllm_nixl_receive_probe import patch_source


KIND = "glm-first-token-flush"
COMMAND = "check-first-token-flush"
FLUSH_SIGNATURE = "    def _flush_pending_transfer_responses(self, merge: bool = False):"
TAKE_RESPONSES = "        responses = self._pending_transfer_responses\n        self._pending_transfer_responses = []\n"
TAG_TOKEN = """                context = req.context_phase_params
                if (ride_transfer_flush and self.enable_attention_dp and self.dist.world_size != 1
                        and context is not None and len(context.first_gen_tokens or ()) == 1
                        and not req.is_child and response.result is not None and not response.result.is_final):
                    item = new_responses[-1]
                    self.__dict__.setdefault("_dyno_first_tokens", {})[id(item)] = item
"""
SELECT_TOKENS = """            if publish_first_tokens:
                counts = {}
                for request_id, _ in responses:
                    counts[request_id] = counts.get(request_id, 0) + 1
                terminating = {request.py_request_id for request in requests_to_terminate}
                early, retained = [], []
                for item in responses:
                    request_id, _ = item
                    if (tagged.get(id(item)) is item and counts[request_id] == 1 and request_id not in terminating
                            and self._merged_transfer_flush is None):
                        early.append(item)
                    else:
                        retained.append(item)
                # Every rank enters this call when authorized, even if it owns no eligible response.
                self._gather_and_publish_responses(early)
                responses = retained
"""


def write_candidate(executor, candidate):
    original = executor.read_bytes()
    if sha256(original) != SOURCES[EXECUTOR]:
        raise ValueError("expected the pinned c640 PyExecutor source")
    candidate.write_bytes(patch_source(original.decode(), (
        (FIRST_TOKEN_RESPONSE, FIRST_TOKEN_RESPONSE + "\n" + TAG_TOKEN.rstrip()),
        (FLUSH_SIGNATURE, FLUSH_SIGNATURE.replace("False):", "False, *, publish_first_tokens: bool = False):")),
        (TAKE_RESPONSES, TAKE_RESPONSES + '        tagged = self.__dict__.pop("_dyno_first_tokens", {})\n'),
        (FIRST_TOKEN_TRANSFER_MERGE, SELECT_TOKENS + FIRST_TOKEN_TRANSFER_MERGE),
    ), EXECUTOR))


def response(request, sequence, *, first=False, terminal=False):
    return {"request": request, "sequence": sequence, "firstToken": first, "terminal": terminal}


def _empty_rank():
    return {"before": [], "prepared": [], "after": [], "normal": [], "terminations": []}


def scenarios():
    def config(entries):
        ranks = [_empty_rank() for _ in range(WORLD)]
        for rank, entry in entries.items():
            ranks[rank].update(entry)
        return ranks

    mixed = config({0: {"before": [response(1, 0, terminal=True)], "terminations": [1]},
                    7: {"prepared": [response(2, 0, first=True)], "normal": [response(2, 1)]},
                    31: {"prepared": [response(3, 0, first=True, terminal=True)], "terminations": [3]}})
    yield "mixed_pending_terminal_and_token", True, mixed
    yield "stale_vote_has_no_prepared_response", True, config({31: {"normal": [response(4, 2)]}})
    yield "late_ready_token_retains_stock_path", False, config({0: {"prepared": [response(5, 0, first=True)]}})
    yield "same_request_older_response_in_transfer_queue", True, config({0: {
        "before": [response(6, 0)], "prepared": [response(6, 1, first=True)], "normal": [response(6, 2)]}})
    yield "same_request_terminal_follows_token_in_transfer_queue", True, config({31: {
        "prepared": [response(7, 0, first=True)], "after": [response(7, 1, terminal=True)], "terminations": [7]}})
    yield "termination_without_response", True, config({31: {
        "prepared": [response(8, 0, first=True)], "terminations": [8]}})
    for rank in range(WORLD):
        yield f"only_producer_rank_{rank}", True, config({rank: {
            "prepared": [response(9, 0, first=True)], "normal": [response(9, 1)]}})


def exercise(path, configs, *, arm, authorized):
    use_candidate = arm == "candidate"
    counts = 2 if (use_candidate and authorized) or arm == "unmerge" else 1
    collectives = [Barrier(WORLD, timeout=10) for _ in range(counts)]
    messages = [[None] * WORLD for _ in collectives]
    delivered = []

    def obj(row):
        return (row["request"], NS(result=NS(is_final=row["terminal"]), row=row))

    scope = dict(logger=Mock(is_debug_enabled=lambda: False), prepare_response=lambda request, **_: request.response,
                 Iterable=Iterable, Tuple=Tuple, LlmResponse=object)
    methods = {name: native_function(path, name, scope, "PyExecutor") for name in (
        "_handle_first_token_response", "_flush_pending_transfer_responses", "_enqueue_responses", "_gather_and_publish_responses")}

    def run_rank(rank, config):
        calls, terminated = [], []

        def gather(payload):
            index = len(calls)
            calls.append([item.row for _, item in payload])
            messages[index][rank] = payload
            collectives[index].wait()
            return messages[index] if rank == 0 else None

        channel = NS(route=lambda payload: payload, deliver=lambda payload: delivered.append([item.row for _, item in payload]))
        dist = NS(rank=rank, world_size=WORLD, mapping=NS(tp_group=range(WORLD)), tp_gather=gather)
        executor = NS(enable_attention_dp=True, gather_all_responses=False, dist=dist, _stage_responses=False,
                      _maybe_record_hang_diagnostic_phase=Mock(), _has_prepended_logits=lambda _: False, _response_channel=channel,
                      _pending_transfer_responses=[obj(row) for row in config["before"]], _merged_transfer_flush=None,
                      _pending_response_terminations=[NS(py_request_id=req) for req in config["terminations"]],
                      _terminate_request=lambda req: terminated.append(req.py_request_id))
        for name, fn in methods.items():
            setattr(executor, name, fn.__get__(executor))
        requests = [NS(py_request_id=row["request"], py_decoding_iter=1, py_batch_idx=None, is_child=False,
                       context_phase_params=NS(first_gen_tokens=[9329]), response=obj(row)[1]) for row in config["prepared"]]
        executor._handle_first_token_response(NS(generation_requests=requests), ride_transfer_flush=True)
        executor._pending_transfer_responses.extend(obj(row) for row in config["after"])
        if use_candidate:
            executor._flush_pending_transfer_responses(merge=True, publish_first_tokens=authorized)
        else:
            executor._flush_pending_transfer_responses(merge=arm != "unmerge")
        early_cleanup = terminated.copy()
        terminated.clear()
        executor._enqueue_responses([obj(row) for row in config["normal"]])
        if (executor._pending_transfer_responses or executor._pending_response_terminations
                or executor._merged_transfer_flush is not None or hasattr(executor, "_dyno_first_tokens")):
            raise ValueError("the response iteration retained buffered state")
        return {"Calls": calls, "EarlyCleanup": early_cleanup, "LateCleanup": terminated}

    with ThreadPoolExecutor(max_workers=WORLD) as pool:
        ranks = list(pool.map(run_rank, range(WORLD), configs))
    return ranks, delivered


def qualify(executor, lean):
    cases = []
    with TemporaryDirectory(prefix="dyno-glm-first-token-flush-") as directory:
        candidate = Path(directory) / "candidate.py"
        write_candidate(executor, candidate)
        candidate_sha = sha256(candidate.read_bytes())
        for name, authorized, configs in scenarios():
            stock, stock_delivered = exercise(executor, configs, arm="stock", authorized=authorized)
            split, split_delivered = exercise(candidate, configs, arm="candidate", authorized=authorized)
            ranks = [{"pending": config["before"] + config["prepared"] + config["after"],
                      "normal": config["normal"], "terminations": config["terminations"],
                      **{f"stock{key}": value for key, value in old.items()},
                      **{f"candidate{key}": value for key, value in new.items()}}
                     for config, old, new in zip(configs, stock, split, strict=True)]
            cases.append({"name": name, "authorized": authorized, "ranks": ranks,
                          "stockDelivered": stock_delivered, "candidateDelivered": split_delivered})
        _, _, mixed = next(scenarios())
        unmerged, unmerged_delivered = exercise(executor, mixed, arm="unmerge", authorized=True)

    witness = {"schemaVersion": 1, "kind": KIND, "world": WORLD, "cases": cases}
    verdict = check(lean, witness, "accepted", command=COMMAND)
    controls = {}
    unsafe = deepcopy(cases[0])
    unsafe["candidateDelivered"] = unmerged_delivered
    for rank, observed in zip(unsafe["ranks"], unmerged, strict=True):
        rank.update({f"candidate{key}": value for key, value in observed.items()})
    early_cleanup = [req for row in unsafe["ranks"] for req in row["candidateEarlyCleanup"]]
    if early_cleanup != [1, 3]:
        raise ValueError("whole-buffer flush did not reproduce the early terminal cleanup")
    controls["whole_buffer_unmerged"] = check(lean, {**witness, "cases": [unsafe]}, "rejected", command=COMMAND)["reason"]
    for name, mutate in (
        ("empty_rank_skips_collective", lambda case: case["ranks"][2]["candidateCalls"].pop(0)),
        ("duplicate_token_delivered", lambda case: case["candidateDelivered"][1].extend(case["candidateDelivered"][0])),
    ):
        invalid = deepcopy(cases[0])
        mutate(invalid)
        controls[name] = check(lean, {**witness, "cases": [invalid]}, "rejected", command=COMMAND)["reason"]
    return witness, {"schemaVersion": 1, "kind": KIND + "-qualification", "archivedSlurmJobId": "48819",
                     "measurementScope": "Pinned PyExecutor response and flush methods with scripted responses and a 32-thread blocking CPU collective",
                     "engineRevision": REVISION, "executorSha256": SOURCES[EXECUTOR], "candidateSha256": candidate_sha,
                     "leanVerdict": verdict, "negativeControls": controls, "wholeBufferMovedCleanup": early_cleanup,
                     "nextGate": "Validate one owner per request in the loaded trace and measure the added gather and steady decoding before a serving claim."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("executor", "witness", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    witness, result = qualify(args.executor, args.lean)
    encoded = gzip.compress(json_bytes(witness), mtime=0)
    args.witness.write_bytes(encoded)
    args.output.write_bytes(json_bytes({**result, "witnessSha256": sha256(encoded)}))


if __name__ == "__main__":
    main()
