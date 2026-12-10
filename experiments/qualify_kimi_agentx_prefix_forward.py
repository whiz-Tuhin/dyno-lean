"""Qualify the exact AgentX model call sites using scripted CUDA completions."""

import argparse
import ast
from copy import deepcopy
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from dynosim.capture import json_bytes
from . import vllm_prefill_reuse_shadow as shadow
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .check_kimi_agentx_stock_prefill import prefix_forward_rows
from .check_prefill_reuse_shadow import join
from .qualify_kimi_agentx_prefix_replay import CASES, CONTEXT, SCOPE, exercise, scheduler_paths
from .stage_kimi_prefill_reuse import MODEL_RUNNER, SCHEDULER, stage
from .vllm_ranked_forward_events import ForwardCompletionBounds


OFFER = "local-bounded"
LAYOUT = {(SCOPE, 0): (1, 0)}
TARGETS = {"eager": "self.model", "piecewise": "self.cudagraph_manager.run_pw_graph",
           "full": "self.cudagraph_manager.run_fullgraph"}


class PaddingMask:
    def __bool__(self):
        raise ValueError("truth-testing the native device mask fails for multi-token batches")


def call_sites(path, observed):
    tree = ast.parse(path.read_bytes())
    execute, = (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "execute_model")
    compiled = {}
    for mode, target in TARGETS.items():
        call, = (node for node in ast.walk(execute) if isinstance(node, ast.Assign)
                 and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == target)
        if observed:
            call, = (node for node in ast.walk(execute) if isinstance(node, ast.With) and node.body == [call]
                     and "prefix_forward_region" in ast.unparse(node.items[0].context_expr))
        compiled[mode] = compile(ast.Module(body=[call], type_ignores=[]), str(path), "exec")
    return compiled


def run_call(code, rank, mode, *, capture=True, dummy=False, has_drafts=False, wrong_stream=False,
             offer=OFFER, installer=None, installed_block=7, chunks=((40, 6),), prefill_length=CONTEXT,
             scheduled_drafts=(), peer_drafts=(), adaptive=False, wrong_offsets=False):
    emitted, calls = [], []
    clock = count(1500 if installer is not None else 100).__next__
    stream = object()
    complete = False

    def event():
        return Record(record=lambda _: None, query=lambda: complete)

    def run(*args, **kwargs):
        calls.append(mode)
        return ("stock-output", rank)

    cuda = Record(Event=event, current_stream=lambda _: stream if not wrong_stream else object())
    runner = Record(device=rank, model=run, cudagraph_manager=Record(run_pw_graph=run, run_fullgraph=run),
                    dyno_lean_prefix_cuda=cuda, dyno_lean_prefix_capture=ForwardCompletionBounds(cuda, stream, 1, clock=clock),
                    dyno_lean_prefix_coordinates={"dpRank": 0, "tpRank": rank, "dcpRank": rank,
                                                  "clock": "a" * 64, "pid": 1 + rank},
                    speculative_config=Record(num_speculative_tokens=4),
                    adaptive_verification=object() if adaptive else None,
                    req_states=Record(prompt_len=Record(np=[CONTEXT, 64])),
                    kv_cache_config=Record(prefix_cacheable_group_ids=[0]), pcp_manager=None,
                    block_tables=Record(append_block_ids=lambda *args, **kwargs: None))
    env = {"prefill_shadow": shadow, "self": runner, "dummy_run": dummy, "batch_desc": object(), "model_inputs": {}}
    with (patch.object(shadow, "SCOPE", SCOPE), patch.object(shadow, "CAPTURE_PREFIX_FORWARD", capture),
          patch.object(shadow, "monotonic_ns", clock),
          patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, body: emitted.append(marker + body))):
        if installer is not None:
            exec(installer, {**env, "req_index": 0, "req_id": offer, "new_req_data": Record(block_ids=([installed_block],))})
        for index, (position, tokens) in enumerate(chunks):
            drafts = {request: row for request, row in ((offer, (7,) if has_drafts else scheduled_drafts),
                                                         ("other", peer_drafts)) if row}
            env["input_batch"] = Record(req_ids=[offer, "other"], idx_mapping_np=[0, 1],
                                        num_computed_tokens_np=[position, 64], num_scheduled_tokens=[tokens, 4],
                                        prefill_len_np=[prefill_length, 64], is_prefilling_np=[True, False],
                                        query_start_loc_np=[0, tokens + int(wrong_offsets), tokens + 4],
                                        has_prefill=True, is_padding=PaddingMask(), num_tokens=tokens + 4)
            env["scheduler_output"] = Record(scheduled_new_reqs=[] if index else [Record(req_id=offer)],
                                             num_scheduled_tokens={offer: tokens, "other": 4},
                                             scheduled_spec_decode_tokens=drafts)
            complete = False
            exec(code, env)
            before_poll = len(emitted)
            shadow.poll_prefix_forward(runner)
            if len(emitted) != before_poll:
                raise ValueError("worker emitted a bracket before the scripted CUDA event completed")
            complete = True
            shadow.poll_prefix_forward(runner)
    return env["model_output"], calls, emitted


def verify_record(lean, native, logs, status):
    rows, _ = join({OFFER: {"request_id": OFFER, "input_tokens": CONTEXT,
                            "worker": {"prefill_worker_id": 1, "prefill_dp_rank": 0}}},
                   b"", ["\n".join(native).encode()], LAYOUT,
                   prefix_forwards=prefix_forward_rows(["\n".join(logs).encode()], LAYOUT))
    artifact = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "offers": rows}
    return artifact, check(lean, artifact, status, command="check-prefill-reuse-shadow")


def scheduler_placeholders(path):
    tree = ast.parse(path.read_bytes())
    schedule, = (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "schedule")
    padding, = (node for node in ast.walk(schedule) if isinstance(node, ast.If)
                and ast.unparse(node.body[0]) == "padded_num_tokens = 1 + self.num_spec_tokens")
    emit, = (node for node in ast.walk(schedule) if isinstance(node, ast.If) and ast.unparse(node.test) == "pad_spec_decode")
    loop = ast.parse("for _ in (None,): pass").body[0]
    loop.body = [padding, emit]
    native = compile(ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[])), str(path), "exec")
    state = {"self": Record(num_spec_tokens=4, dynamic_sd_lookup=None, num_sampled_tokens_per_step=1, max_model_len=128),
             "num_new_tokens": 1, "prefill_scheduled": False, "scheduled_running_reqs": [],
             "num_computed_tokens": CONTEXT - 1, "request_token_budget": 16, "pad_spec_decode": False,
             "scheduled_spec_decode_tokens": {}, "request_id": "remote-full-hit"}
    exec(native, state)
    return state["num_new_tokens"], tuple(state["scheduled_spec_decode_tokens"]["remote-full-hit"])


def verify_prompt_end(lean, scheduler, stock, observed, padded):
    reports = {}
    padded_width, placeholders = padded
    cases = ((OFFER, OFFER, "eager", ((40, 6), (46, 10), (56, 8)), (), (7, 8)),
             ("remote-full-hit", "remote-full-hit", "full", ((63, 1),), (), ()),
             ("remote-full-hit-padded", "remote-full-hit", "full", ((63, padded_width),), placeholders, (7, 8)),
             ("cold", "cold", "piecewise", ((0, 8), (8, 56)), (), ()))
    for name, offer, mode, chunks, drafts, peer in cases:
        _, native = exercise(scheduler, offer, CASES[offer], True, with_result=True, scheduled_drafts=drafts)
        logs = []
        for rank in range(8):
            args = {"offer": offer, "chunks": chunks, "scheduled_drafts": drafts, "peer_drafts": peer}
            baseline = run_call(stock[mode], rank, mode, **args)
            enabled = run_call(observed[mode], rank, mode, **args)
            if enabled[:2] != baseline[:2] or len(enabled[2]) != 2:
                raise ValueError("the observer changed a model call or failed to separate first and terminal chunks")
            logs.extend(enabled[2])
        raw = ["\n".join(logs).encode()]
        ends = prefix_forward_rows(raw, LAYOUT, marker=shadow.PROMPT_END_FORWARD_MARKER)
        first = prefix_forward_rows(raw, LAYOUT)
        worker = {"prefill_worker_id": 1, "prefill_dp_rank": 0}
        frontend = {offer: {"request_id": offer, "input_tokens": CONTEXT, "worker": worker}}

        def artifact(end_rows, scheduler_log):
            rows, _ = join(frontend, b"", ["\n".join(scheduler_log).encode()], LAYOUT,
                           prefill_arrivals={offer: 0}, prefix_forwards=first, prompt_end_forwards=end_rows)
            rows.append({"offerId": "unobserved-holdout", "prefillArrivalUs": 20_000_000})
            return {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "offers": rows}

        def summary(evidence, status="inconclusive"):
            return check(lean, evidence, status, command="check-prefill-reuse-shadow")

        evidence = artifact(ends, native)
        verdict = summary(evidence)["details"]["promptEndForward"]
        if verdict != {"checkedAttempts": 1, "allEightRanksCompleted": 1,
                       "allEightRanksCompletedWithPlaceholders": int(bool(drafts)), "missingFirstResult": 0,
                       "missingRankEvidence": 0}:
            raise ValueError(f"the all-rank prompt end did not join for {offer}")
        reports[name] = verdict
        if drafts:
            last = evidence["offers"][0]["native"]["promptEndForward"]
            if not all(row["scheduledTokens"] == padded_width and row["placeholderTokens"] == len(drafts) for row in last):
                raise ValueError("runtime evidence did not retain separate scheduled and placeholder widths")
            for path in ("prefixReplay", "promptEndForward"):
                altered = deepcopy(evidence)
                value = altered["offers"][0]["native"][path]
                (value[-1] if isinstance(value, list) else value).pop("placeholderTokens")
                if summary(altered, "rejected")["reason"] != "invalid_prefill_reuse_shadow_evidence":
                    raise ValueError(f"padded prompt end qualified without matching {path} evidence")
            for control in ({"adaptive": True}, {"wrong_offsets": True}, {"scheduled_drafts": (-1, -1, -1, 7)},
                            {"scheduled_drafts": (-1, -1, -1)}):
                rejected = run_call(observed[mode], 0, mode, **{**args, **control})
                if rejected[2]:
                    raise ValueError(f"a padded prefill with {list(control)} received worker evidence")
        if offer != OFFER:
            continue
        key = (SCOPE, 0, offer)
        for incomplete, scheduler_log, missing in (({}, native, "missingRankEvidence"),
                                                    ({key: ends[key][:-1]}, native, "missingRankEvidence"),
                                                    (ends, native[:1], "missingFirstResult")):
            control = summary(artifact(incomplete, scheduler_log))["details"]["promptEndForward"]
            if control["allEightRanksCompleted"] or control[missing] != 1:
                raise ValueError(f"incomplete {missing} received all-rank GPU evidence")
        for field, value in (("promptTokens", CONTEXT + 1), ("firstScheduledPosition", 40),
                             ("pid", 9), ("clock", "b" * 64), ("tpRank", 0)):
            altered = deepcopy(evidence)
            altered["offers"][0]["native"]["promptEndForward"][-1][field] = value
            if summary(altered, "rejected")["reason"] != "invalid_prefill_reuse_shadow_evidence":
                raise ValueError(f"the verifier did not reject altered {field}")
    resumed = run_call(observed["eager"], 0, "eager", chunks=((40, 6), (46, 20)), prefill_length=66)
    if any(line.startswith(shadow.PROMPT_END_FORWARD_MARKER) for line in resumed[2]):
        raise ValueError("a resumed prefill beyond the prompt qualified as the prompt end")
    return reports


def qualify(source, lean):
    verified = {}
    with TemporaryDirectory(prefix="kimi-agentx-prefix-forward-") as temp:
        overlay = Path(temp) / "observer"
        manifest = stage(source, overlay, agentx_stock=True, prefix_forward=True, store_load_timing=True)
        stock, observed = call_sites(source / MODEL_RUNNER, False), call_sites(overlay / MODEL_RUNNER, True)
        scheduler = scheduler_paths(overlay / SCHEDULER)
        _, native = exercise(scheduler, OFFER, CASES[OFFER], True)
        for mode in TARGETS:
            logs = []
            for rank in range(8):
                baseline = run_call(stock[mode], rank, mode)
                enabled = run_call(observed[mode], rank, mode)
                disabled = run_call(observed[mode], rank, mode, capture=False)
                if enabled[:2] != baseline[:2] or disabled != baseline or len(enabled[2]) != 1:
                    raise ValueError(f"native {mode} model call changed or lacks the scripted completion")
                logs.extend(enabled[2])
            for condition in ("dummy", "has_drafts", "wrong_stream"):
                if run_call(observed[mode], 0, mode, **{condition: True})[2]:
                    raise ValueError(f"{condition} qualified as native model work")
            artifact, complete = verify_record(lean, native, logs, "inconclusive")
            summary = complete["details"]["prefixForward"]
            if summary != {"checkedAttempts": 1, "allEightRanksCompleted": 1, "missingRankEvidence": 0,
                           "allRankFirstBatchPrefixOverlapTokens": 6}:
                raise ValueError("Lean did not join all eight scripted worker completions")
            _, partial = verify_record(lean, native, logs[:-1], "inconclusive")
            if partial["details"]["prefixForward"]["missingRankEvidence"] != 1:
                raise ValueError("a missing rank received complete batch evidence")
            for key, mutation in (("firstScheduledPosition", 41), ("batchDigest", "b" * 64), ("tpRank", 1),
                                  ("streamEndSeenNs", 0)):
                altered = deepcopy(artifact)
                altered["offers"][0]["native"]["prefixForward"][0][key] = mutation
                rejected = check(lean, altered, "rejected", command="check-prefill-reuse-shadow")
                if rejected["reason"] != "invalid_prefill_reuse_shadow_evidence":
                    raise ValueError(f"wrong rejection for altered forward field {key}")
            verified[mode] = summary
        padded = scheduler_placeholders(source / SCHEDULER)
        if padded != (5, (-1, -1, -1, -1)) or scheduler_placeholders(overlay / SCHEDULER) != padded:
            raise ValueError("the stock or observed scheduler did not reserve four placeholders for the cache-hit token")
        terminal = verify_prompt_end(lean, scheduler, stock, observed, padded)
    return {"schemaVersion": 1, "kind": "kimi-agentx-prefix-forward-fixture", "engineRevision": manifest["engineRevision"],
            "scope": "Pinned model-runner call sites and scheduler decision with scripted CUDA events",
            "nativeOutputsPreserved": True, "incompleteRankStayedIncomplete": True,
            "wrongPositionBatchRankAndClockRejected": True, "verifiedModes": verified,
            "promptEndCases": terminal, "firstChunkMissingRankAndMissingResultWithheld": True,
            "wrongPromptEndPositionRankProcessAndClockRejected": True, "resumedBeyondPromptWithheld": True,
            "devicePaddingMaskNotTruthTested": True,
            "paddedSchedule": {"scheduledTokens": padded[0], "placeholderTokens": len(padded[1]), "promptTokens": 1},
            "fixedMixedBatchObserved": True, "adaptiveRealDraftAndWrongPackedWidthWithheld": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))
