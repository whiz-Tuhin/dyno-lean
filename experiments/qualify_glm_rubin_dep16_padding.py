"""Check a one-word padding veto in the pinned Rubin DEP16 scheduler on CPU."""

import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from dynosim.capture import json_bytes
from .audit_glm_c640 import check
from .campaign_loop import write_json
from .check_glm_pair_witness import LEAN
from .prepare_glm_rubin_overlap import ENGINE_REVISION
from .qualify_glm_padding_elision import replay
from .stage_glm_prefill_trace import EXECUTOR, QUEUE_GATHER
from .vllm_nixl_receive_probe import patch_source


EXECUTOR_SHA = "d766af3ee11c131054232cd4df7d467555ca3509e2a9558dabbdc4c6397c6ed3"
ENABLE = "DYNO_LEAN_GLM_DEP16_PADDING_SKIP"
WORLD = 16
ROLLBACK = "_revert_gen_alloc"
VOTE = f"""            if (self.dist.tp_size == self.dist.world_size == {WORLD}
                    and self.dist.cp_size == 1 and self.dist.pp_size == 1
                    and self._is_kv_manager_v2 and self.kv_connector_manager is None
                    and not self.disable_overlap_scheduler
                    and not self.is_warmup and not self.is_benchmark_disagg):
                batch_size = scheduled_batch.batch_size
                generation = scheduled_batch.generation_requests
                pending = self._pending_adp_dummy_request
                fresh = (batch_size == 1 and pending is not None and len(generation) == 1
                         and generation[0] is pending and pending.is_attention_dp_dummy
                         and getattr(pending, 'py_seq_slot', None) is None
                         and not scheduled_batch.encoder_requests and self.previous_batch is None)
                vote = batch_size
                if fresh:
                    # Preserve the stock collective width. Only TP rank zero enables the veto.
                    vote = -2 if self.dist.tp_rank == 0 and os.environ.get({ENABLE!r}) == '1' else -1
                batch_votes = self.dist.tp_cp_allgather_int64([vote])[:, 0]
                if batch_votes[0] == -2 and (batch_votes < 0).all():
                    return False, False
                return bool(batch_votes.all()), batch_size > 0
"""


def candidate_source(stock):
    if sha256(stock).hexdigest() != EXECUTOR_SHA:
        raise ValueError("the DEP16 fixture requires the pinned Rubin PyExecutor")
    candidate = patch_source(stock.decode(), ((QUEUE_GATHER, VOTE + QUEUE_GATHER),), EXECUTOR)
    compile(candidate, EXECUTOR, "exec")
    return candidate


def qualify(stock, lean):
    candidate = candidate_source(stock)
    fresh = (("pending",), {"pending": True, "after_schedule": True})
    vetoes = {
        "real": (("real",), {}),
        "mixed": (("pending", "real"), {"pending": True, "after_schedule": True}),
        "empty": ((), {}),
        "encoder": (("pending",), {**fresh[1], "encoders": 1}),
        "carried": (("pending",), {**fresh[1], "carried": True}),
        "prepared": (("pending",), {**fresh[1], "prepared": True}),
        "context": (("pending",), {**fresh[1], "context_dummy": True}),
        "legacy": (("legacy",), {}),
    }
    elision = "skip_all_fresh"
    cases = [("stock_all_fresh", False, [fresh] * WORLD), (elision, True, [fresh] * WORLD)]
    for rank in range(WORLD):
        for name, config in vetoes.items():
            ranks = [fresh] * WORLD
            ranks[rank] = config
            cases.append((f"rank_{rank}_{name}", True, ranks))
    rows = []
    for name, enabled, ranks in cases:
        observed = replay(candidate, name, enabled, ranks, rollback=ROLLBACK, leader_env=ENABLE)
        original = replay(stock.decode(), name, False, ranks, rollback=ROLLBACK)
        if observed["observed"] != original["observed"] and name != elision:
            raise ValueError(f"{name} changed the original scheduling or cleanup decision")
        rows.append(observed)

    payload = {"schemaVersion": 1, "kind": "glm-adp-elision-cpu", "cases": rows}
    verdict = check(lean, payload, "accepted", command="check-glm-adp-elision")
    if verdict["details"]["elided"] != [elision]:
        raise ValueError("only the all-fresh enabled case should elide a forward")
    bad_collective = deepcopy(rows[1])
    bad_collective["collectiveInput"][WORLD - 1] = [-1, 0]
    bad_cleanup = deepcopy(rows[1])
    bad_cleanup["observed"][WORLD - 1]["freedDraft"] = 0
    bad_veto = deepcopy(next(row for row in rows if row["name"] == f"rank_{WORLD - 1}_real"))
    bad_veto["observed"] = rows[1]["observed"]
    negatives = {}
    for name, negative in (("widenedVote", bad_collective), ("leakedDraft", bad_cleanup), ("skippedRealWork", bad_veto)):
        result = check(lean, {**payload, "cases": [negative]}, "rejected", command="check-glm-adp-elision")
        if result["details"]["rejectedCases"] != [negative["name"]]:
            raise ValueError(f"the checker did not isolate the {name} failure")
        negatives[name] = result

    result = {"schemaVersion": 1, "kind": "glm-rubin-dep16-padding-qualification", "status": "cpu_qualified",
              "sourceRevision": ENGINE_REVISION, "sourceSha256": EXECUTOR_SHA,
              "candidateSha256": sha256(candidate).hexdigest(), "world": WORLD,
              "scope": "Native queue and rollback methods with one int64 per rank and a CPU collective fixture",
              "witnessSha256": sha256(json_bytes(payload)).hexdigest(),
              "leanVerdict": verdict, "stockMatches": len(cases) - 1, "negativeControls": negatives}
    return result, payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-executor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--witness", type=Path)
    parser.add_argument("--candidate-executor", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    stock = args.stock_executor.read_bytes()
    result, witness = qualify(stock, args.lean)
    write_json(args.output, result)
    if args.witness is not None:
        args.witness.write_bytes(json_bytes(witness))
    if args.candidate_executor is not None:
        with args.candidate_executor.open("xb") as candidate:
            candidate.write(candidate_source(stock))
