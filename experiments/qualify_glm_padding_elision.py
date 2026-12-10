"""Rehearse the native ADP forward decision and dummy rollback on CPU."""

import argparse
import ast
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS

from .audit_glm_c640 import check
from .campaign_loop import write_json
from .check_glm_pair_witness import LEAN
from .stage_glm_prefill_trace import EXECUTOR, SOURCES
from .vllm_nixl_receive_probe import patch_source


QUEUE_GATHER = "            batch_sizes = self.dist.tp_cp_allgather_int64(\n                [scheduled_batch.batch_size])[:, 0]"
PADDING_VOTE = """            if (dyno_trace.PADDING_ELISION_MODE and self.dist.world_size == 2
                    and self.dist.pp_size == 1 and self.dist.cp_size == 1
                    and self._is_kv_manager_v2 and self.kv_connector_manager is None
                    and not self.disable_overlap_scheduler
                    and not self.is_warmup and not self.is_benchmark_disagg):
                requests = scheduled_batch.all_requests()
                pending = self._pending_adp_dummy_request
                fresh_dummy_only = (pending is not None and len(requests) == 1
                                    and requests[0] is pending and pending.is_attention_dp_dummy
                                    and len(scheduled_batch.generation_requests) == 1
                                    and getattr(pending, 'py_seq_slot', None) is None
                                    and not scheduled_batch.encoder_requests and self.previous_batch is None)
                # Rank zero selects the treatment in the vote all ranks already share.
                # Arm-file switches between blocks cannot split the forward decision.
                skip_requested = (self.dist.rank == 0 and fresh_dummy_only
                                  and dyno_trace.padding_elision_enabled())
                votes = self.dist.tp_cp_allgather_int64(
                    [scheduled_batch.batch_size, int(fresh_dummy_only), int(skip_requested)]).tolist()
                if votes[0][2] and all(total == 1 and fresh for total, fresh, _ in votes):
                    # The normal veto path rolls back growth and the freshly allocated dummy.
                    return False, False
                return all(total > 0 for total, _, _ in votes), scheduled_batch.batch_size > 0
"""


def candidate_source(stock):
    if sha256(stock).hexdigest() != SOURCES[EXECUTOR]:
        raise ValueError("the scheduler fixture requires the pinned GLM PyExecutor")
    source = patch_source(stock.decode(), ((QUEUE_GATHER, PADDING_VOTE + QUEUE_GATHER),), EXECUTOR)
    compile(source, EXECUTOR, "exec")
    return source


class VoteRecorded(Exception):
    """End the first fixture pass when this rank enters the vote."""


class CpuVotes:
    """The gather operations used by the pinned native queue decision."""

    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        if isinstance(index, tuple):
            rows, column = index
            return CpuVotes([row[column] for row in self.values[rows]])
        return CpuVotes(self.values[index])

    def reshape(self, rows, width):
        if (rows, width) != (-1, 1):
            raise ValueError("the fixture only models one context-parallel rank")
        return CpuVotes([[size] for size in self.values])

    def all(self):
        return all(self.values)

    def any(self):
        return any(self.values)

    def tolist(self):
        return self.values


def native_methods(source, trace):
    names = {"_can_queue", "_revert_unexecuted_alloc", "_finalize_adp_dummy_allocation"}
    owner = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == "PyExecutor")
    methods = [item for item in owner.body if isinstance(item, ast.FunctionDef) and item.name in names]
    for method in methods:
        method.decorator_list = []
    scope = {"dyno_trace": trace, "LlmRequestState": NS(GENERATION_COMPLETE="complete"),
             "ResourceManagerType": NS(SPEC_RESOURCE_MANAGER="speculative")}
    exec(compile(ast.Module(body=methods, type_ignores=[]), EXECUTOR, "exec"), scope)
    return type("Executor", (), {name: scope[name] for name in names})


def setup_rank(executor_type, rank, rows, *, pending=False, prepared=False, carried=False,
               encoders=0, after_schedule=False, context_dummy=False):
    executor = executor_type()
    dummy = NS(is_attention_dp_dummy=True, py_seq_slot=0 if prepared else None,
               py_skip_gen_alloc_revert=after_schedule) if pending else None
    scheduled = [dummy if kind == "pending" else NS(is_attention_dp_dummy=kind == "legacy") for kind in rows]
    context_requests = [dummy] if context_dummy else []
    generation_requests = [request for request in scheduled if not context_dummy or request is not dummy]
    batch = NS(batch_size=len(scheduled), all_requests=lambda: scheduled, encoder_requests=list(range(encoders)),
               generation_requests=generation_requests, context_requests=context_requests)
    executor.enable_attention_dp = executor._is_kv_manager_v2 = True
    executor.enable_joint_kv_cache_reuse = executor.is_warmup = executor.is_benchmark_disagg = False
    executor.disable_overlap_scheduler = False
    executor.kv_connector_manager = None
    executor.model_engine = NS(cuda_graph_runner=None)
    executor._dspark_adp_shape_cache_enabled = lambda: False
    executor._pending_adp_dummy_request = dummy
    executor.previous_batch = object() if carried else None
    executor._num_skipped_forward_ctx_chunks = executor._num_reverted_ctx_tokens = 0
    executor.active_requests = scheduled.copy()
    if dummy is not None and not any(request is dummy for request in scheduled):
        executor.active_requests.append(dummy)
    freed = {key: [] for key in ("Primary", "Draft", "Speculative", "Full")}
    reverted = []
    executor.kv_cache_manager = NS(free_resources=freed["Primary"].append, revert_allocate_generation=reverted.append)
    executor.draft_kv_cache_manager = NS(free_resources=freed["Draft"].append)
    executor.resource_manager = NS(get_resource_manager=lambda _: NS(free_resources=freed["Speculative"].append))
    executor._terminate_request = freed["Full"].append
    executor.dist = NS(rank=rank, tp_rank=rank, world_size=2, pp_size=1, cp_size=1)
    model = {"rows": len(scheduled), "realRows": rows.count("real"), "encoderRows": encoders,
             "hasPendingDummy": pending, "scheduledPendingDummy": "pending" in rows,
             "pendingGeneration": "pending" in rows and not context_dummy,
             "preparedDummy": prepared, "previousBatch": carried}
    return executor, batch, dummy, freed, reverted, model


def replay(source, name, enabled, ranks):
    selected = [None]

    def select_arm():
        if selected[0] != 0:
            raise ValueError("only the lead rank may select the treatment")
        return enabled

    trace = NS(PADDING_ELISION_MODE=True, padding_elision_enabled=select_arm)
    executor_type = native_methods(source, trace)
    executors = [setup_rank(executor_type, rank, rows, **state) for rank, (rows, state) in enumerate(ranks)]
    votes = []

    def gather(payload):
        votes.append(payload)
        raise VoteRecorded

    for executor, batch, *_ in executors:
        selected[0] = executor.dist.rank
        executor.dist.tp_cp_allgather_int64 = gather
        try:
            executor._can_queue(batch)
        except VoteRecorded:
            continue
        raise ValueError("the native batch decision skipped the two-rank vote")

    observations = []
    for executor, batch, dummy, freed, reverted, _ in executors:
        selected[0] = executor.dist.rank
        executor.dist.tp_cp_allgather_int64 = lambda payload: CpuVotes(votes)
        # The production call site reverts unexecuted growth before releasing the dummy.
        can_queue, local = executor._can_queue(batch)
        if not can_queue:
            executor._revert_unexecuted_alloc(batch)
        executor._finalize_adp_dummy_allocation(can_queue)
        expected_growth = [id(request) for request in batch.generation_requests
                           if not can_queue and not getattr(request, "py_skip_gen_alloc_revert", False)]
        if [id(request) for request in reverted] != expected_growth:
            raise ValueError("the native veto did not roll back its scheduled growth")
        if not all(request is dummy for requests in freed.values() for request in requests):
            raise ValueError("dummy cleanup touched another request")
        observations.append({"canQueue": can_queue, "localHasBatch": local,
                             "pendingCleared": executor._pending_adp_dummy_request is None,
                             "removedDummy": dummy is not None and not any(request is dummy for request in executor.active_requests),
                             "freedPrimary": len(freed["Primary"]), "freedDraft": len(freed["Draft"]),
                             "freedSpeculative": len(freed["Speculative"]), "fullTeardown": len(freed["Full"])})
    return {"name": name, "enabled": enabled, "ranks": [entry[-1] for entry in executors], "observed": observations}


def qualify(stock, lean):
    source = candidate_source(stock)
    fresh = (("pending",), {"pending": True})
    late = (("pending",), {"pending": True, "after_schedule": True})
    legacy = (("legacy",), {})
    real = (("real",), {})
    cases = (("stock_keeps_two_fresh_dummies", False, (fresh, fresh)),
             ("skip_two_fresh_dummies", True, (fresh, late)),
             ("peer_has_real_work", True, (fresh, real)),
             ("mixed_local_batch", True, (fresh, (("pending", "real"), {"pending": True}))),
             ("legacy_dummy_cannot_roll_back", True, (fresh, legacy)),
             ("prior_forward_still_live", True, (fresh, (("pending",), {"pending": True, "carried": True}))),
             ("an_encoder_step_is_waiting", True, (fresh, (("pending",), {"pending": True, "encoders": 1}))),
             ("context_dummy_keeps_its_forward", True,
              (fresh, (("pending",), {"pending": True, "after_schedule": True, "context_dummy": True}))),
             ("prepared_dummy_keeps_its_forward", True, (fresh, (("pending",), {"pending": True, "prepared": True}))),
             ("stock_empty_rank_veto", True, (fresh, ((), {}))),
             ("rollback_uses_full_teardown_for_prepared_dummy", True,
              ((("pending",), {"pending": True, "prepared": True}), ((), {}))))
    payload = {"schemaVersion": 1, "kind": "glm-adp-elision-cpu",
               "cases": [replay(source, name, enabled, ranks) for name, enabled, ranks in cases]}
    verdict = check(lean, payload, "accepted", command="check-glm-adp-elision")
    eligible = "skip_two_fresh_dummies"
    if verdict["details"]["elided"] != [eligible]:
        raise ValueError("the CPU qualification did not isolate a single eligible elision")
    reference = [replay(stock.decode(), name, False, ranks) for name, _, ranks in cases]
    for expected, observed in zip(reference, payload["cases"], strict=True):
        if expected["name"] != eligible and expected["observed"] != observed["observed"]:
            raise ValueError(f"candidate changed the stock decision for {expected['name']}")
    eligible_stock = next(row for row in reference if row["name"] == eligible)
    if not all(row["canQueue"] for row in eligible_stock["observed"]):
        raise ValueError("the eligible case must run on unmodified stock")
    tested = {row["name"]: row for row in payload["cases"]}
    illegal = deepcopy(tested["peer_has_real_work"])
    illegal["observed"] = deepcopy(tested[eligible]["observed"])
    leaked = deepcopy(tested[eligible])
    leaked["observed"][0]["freedDraft"] = 0
    negatives = {}
    for label, mutation in (("skippedRealWork", illegal), ("leakedDraftAllocation", leaked)):
        control = {**payload, "cases": [mutation if row["name"] == mutation["name"] else row for row in payload["cases"]]}
        rejected = check(lean, control, "rejected", command="check-glm-adp-elision")
        if rejected["details"]["rejectedCases"] != [mutation["name"]]:
            raise ValueError(f"the checker did not isolate the {label} failure")
        negatives[label] = rejected
    return {**payload, "status": "cpu_qualified", "sourceSha256": sha256(stock).hexdigest(),
            "candidateSha256": sha256(source).hexdigest(), "leanVerdict": verdict,
            "stockCases": reference, "negativeControls": negatives,
            "scope": "Pinned PyExecutor methods on two CPU rank fixtures with a captured collective vote"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-executor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    write_json(args.output, qualify(args.stock_executor.read_bytes(), args.lean))
