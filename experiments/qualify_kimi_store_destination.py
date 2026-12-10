"""Exercise block reuse and first-forward table identity at native Kimi boundaries."""

import argparse
import ast
from copy import deepcopy
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from dynosim.capture import json_bytes
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .check_prefill_reuse_shadow import ROUTER_MARKER, join
from .kimi_store_load_join import capture_join, worker_registry
from .qualify_kimi_store_load_timing import CLOCK_A, LEAN_COMMAND, SCOPE
from .stage_kimi_first_decode import MODEL_RUNNER, SCHEDULER
from .stage_kimi_prefill_reuse import BLOCK_POOL, stage
from . import vllm_prefill_reuse_shadow as shadow
from .vllm_ranked_forward_events import ForwardCompletionBounds


KIND = "kimi-store-destination-fixture"
CASES = ("retained", "one_reference_released", "reallocated_same_id", "unpinned_same_id", "runner_remapped",
         "worker_destination_changed", "forward_missing", "pcp_unqualified")


def functions(path, class_name):
    tree = ast.parse(path.read_bytes())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    return {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}


def pool_methods(path):
    methods = functions(path, "BlockPool")
    env = {"prefill_shadow": shadow}
    future = ast.parse("from __future__ import annotations").body
    parts = future + [methods[name] for name in ("get_new_blocks", "free_blocks", "unpin_blocks", "_notify_reuse", "touch")]
    exec(compile(ast.Module(body=parts, type_ignores=[]), str(path), "exec"), env)
    return {k: env[k] for k in ("get_new_blocks", "free_blocks", "unpin_blocks", "_notify_reuse", "touch")}


def excerpt(path, name, method, label, width):
    tree = functions(path, name)[method]
    for parent in ast.walk(tree):
        body = getattr(parent, "body", ())
        if not isinstance(body, list):
            continue
        for index, node in enumerate(body):
            if ast.unparse(node) == label:
                return compile(ast.Module(body=body[index:index + width], type_ignores=[]), str(path), "exec")
    raise ValueError(f"missing pinned {name}.{method} observation")


def exercise(pool, paths, case, enabled, device=False, completion_ns=None, stale_result=False):
    portions, calls, lines = [], [], []
    queue = Record(append_n=portions.extend, prepend_n=lambda blocks: portions.__setitem__(slice(0, 0), blocks),
                   popleft_n=lambda count: [portions.pop(0) for _ in range(count)], remove=portions.remove)
    allocator = Record(enable_caching=False, metrics_collector=None, free_block_queue=queue,
                       get_num_free_blocks=lambda: len(portions), _reuse_watchers={})
    allocator._weak_self = lambda: allocator
    allocator._notify_reuse = lambda block: pool["_notify_reuse"](allocator, block)
    live = Record(block_id=7, ref_cnt=2 if case == "one_reference_released" else 1, is_null=False,
                  block_hash=None, pool=allocator._weak_self)
    null = Record(block_id=0, is_null=True)
    groups = [[null, live], []]
    req = Record(request_id=case, num_preemptions=0, num_prompt_tokens=32,
                 prefill_stats=Record(num_prompt_tokens=32, num_local_cached_tokens=0, num_external_cached_tokens=16))
    cache = Record(prefix_cacheable_group_ids=[0])
    scheduler = Record(kv_cache_config=cache, kv_cache_manager=Record(get_blocks=lambda _: Record(blocks=groups)),
                       requests={case: req}, parallel_config=Record(data_parallel_index=0))
    runner = Record(kv_cache_config=cache, pcp_manager=object() if case == "pcp_unqualified" else None,
                    block_tables=Record(append_block_ids=lambda *args, **kwargs: calls.append(("install", args, kwargs))),
                    model=lambda: calls.append("forward"))
    worker = Record(dp_rank=0, pp_rank=0, pcp_rank=0, tp_rank=0)
    output = Record(scheduled_new_reqs=[Record(req_id=case)], num_scheduled_tokens={case: 16})
    # The final schedule may append a suffix. Only the originally loaded prefix is matched.
    block_ids = ([0, 42 if case == "runner_remapped" else 7, 9], [2])
    runner_env = {"prefill_shadow": shadow, "self": runner, "req_index": 0, "req_id": case, "block_ids": block_ids,
                  "dummy_run": False, "input_batch": Record(req_ids=[case], is_prefilling_np=[True],
                  num_scheduled_tokens=[16]), "scheduler_output": output, "model_inputs": {}}
    if enabled:
        start = excerpt(paths / SCHEDULER, "Scheduler", "schedule", "request.status = RequestStatus.WAITING_FOR_REMOTE_KVS", 3)
        schedule = excerpt(paths / SCHEDULER, "Scheduler", "schedule", "scheduled_new_reqs.append(request)", 3)
        # Find the native call and keep only the observer immediately before it.
        model = functions(paths / MODEL_RUNNER, "GPUModelRunner")["execute_model"]
        if device:
            wrapped, = [node for node in ast.walk(model) if isinstance(node, ast.With) and
                        ast.unparse(node.body[-1]) == "model_output = self.model(**model_inputs)"]
            forward = compile(ast.Module(body=[wrapped], type_ignores=[]), str(paths / MODEL_RUNNER), "exec")
        else:
            branches = [body for node in ast.walk(model) if isinstance(node, ast.If) for body in (node.body, node.orelse)
                        if body and ast.unparse(body[-1]) == "model_output = self.model(**model_inputs)"]
            branch, = branches
            forward = compile(ast.Module(body=branch[-2:], type_ignores=[]), str(paths / MODEL_RUNNER), "exec")
    if completion_ns is not None:
        update = functions(paths / SCHEDULER, "Scheduler")["update_from_output"]
        ready_result, = [node for node in ast.walk(update) if isinstance(node, ast.If) and
                         ast.unparse(node.test) == "prefill_stats is not None"]
        result = compile(ast.Module(body=[ready_result], type_ignores=[]), str(paths / SCHEDULER), "exec")
        scheduler.kv_cache_manager.estimate_cached_tokens = lambda _: 16
        scheduler.vllm_config = Record(watermark_config=None)
        req.sampling_params = None
    install = excerpt(paths / MODEL_RUNNER, "GPUModelRunner", "add_requests",
                      "self.block_tables.append_block_ids(req_index, block_ids, overwrite=True)", 2 if enabled else 1)
    sched_env = {"dyno_lean_prefill_reuse_shadow": shadow, "self": scheduler, "request": req,
                 "RequestStatus": Record(WAITING_FOR_REMOTE_KVS="remote", FINISHED_ERROR="error"),
                 "scheduled_new_reqs": []}
    now = 10
    if device:
        class Event:
            def record(self, stream):
                calls_on_stream.append(stream)

            def query(self):
                return now >= self.earliest_ns

        events = []
        calls_on_stream = []
        def event():
            item = Event()
            item.earliest_ns = 170 if not events else 200
            events.append(item)
            return item

        stream = object()
        use_stream = object() if case == "foreign_stream" else stream
        runner.device = "scripted"
        runner.dyno_lean_store_cuda = Record(Event=event, current_stream=lambda _: use_stream)
        runner.dyno_lean_store_forward = ForwardCompletionBounds(runner.dyno_lean_store_cuda, stream, 1,
                                                                clock=lambda: now)
        if case == "pool_exhausted":
            runner.dyno_lean_store_forward.pool.clear()
    with (patch.object(shadow, "SCOPE", SCOPE), patch.object(shadow, "CAPTURE_TIMING", enabled),
          patch.object(shadow, "CAPTURE_STORE_LOADS", enabled), patch.object(shadow, "CAPTURE_DESTINATION", enabled),
          patch.object(shadow, "CAPTURE_DEVICE_FORWARD", enabled and device),
          patch.object(shadow, "CAPTURE_PREFILL_WINDOW", enabled and completion_ns is not None),
          patch.object(shadow, "clock_domain", return_value=CLOCK_A),
          patch.object(shadow, "monotonic_ns", side_effect=lambda: now),
          patch.object(shadow, "uuid4", return_value=Record(hex="fixed-fixture-pool")),
          patch.object(shadow, "_pending_forwards", type(shadow._pending_forwards)()),
          patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, body: lines.append(marker + body))):
        shadow.remember(req, Record(external_req_id=case, resumable=False))
        shadow.enqueued(req)
        now = 30
        shadow.considered(req)
        if enabled:
            exec(start, sched_env)
        if case in {"reallocated_same_id", "one_reference_released"}:
            pool["free_blocks"](allocator, [live])
            if case == "reallocated_same_id":
                assert pool["get_new_blocks"](allocator, 1) == [live]
        if case == "unpinned_same_id":
            pool["unpin_blocks"](allocator, [live], lambda _: None)
            pool["touch"](allocator, [live])
        if enabled:
            meta = Record(req_id=case, block_ids=[[0, 7]])
            now = 45
            shadow.store_load_submitted(meta, worker, Record())
            now = 60
            shadow.store_load_started(meta)
            if case == "worker_destination_changed":
                meta.block_ids = [[0, 42]]
            now = 70
            shadow.store_load_returned(meta, 1)
            now = 80
            shadow.remote_reported(req)
            now = 100
            exec(schedule, sched_env)
            shadow.record(scheduler, output)
        exec(install, runner_env)
        if case != "forward_missing":
            now = 130
            if enabled:
                exec(forward, runner_env)
            else:
                runner.model()
        if device and enabled:
            for now in ((150, 180) if case == "device_unobserved" else (150, 180, 220)):
                shadow.poll_store_forward(runner)
            records = [line for line in lines if line.startswith(shadow.STORE_LOAD_MARKER)]
            raw = [json.loads(line.removeprefix(shadow.STORE_LOAD_MARKER)) for line in records]
            completed = [row for row in raw if row["phase"] == "device_forward"]
            saw_checkpoint = case not in {"forward_missing", "foreign_stream", "pool_exhausted", "pcp_unqualified"}
            if len(calls_on_stream) != (4 if saw_checkpoint else 2):
                raise ValueError(f"unexpected CUDA event placement for {case}")
            if len(completed) != int(saw_checkpoint and case != "device_unobserved"):
                raise ValueError(f"device evidence had wrong coverage for {case}")
        if completion_ns is not None:
            now = completion_ns
            sched_env.update(prefill_stats=Record(finalize=lambda tokens: calls.append(("result", tokens))),
                             new_token_ids=[123], output_is_stale=stale_result)
            exec(result, sched_env)
    return lines, (calls, live.ref_cnt, len(portions))


def join_fixture(cases, captures, worker_logs):
    frontend = {case: {"request_id": case, "input_tokens": 32,
                       "worker": {"prefill_worker_id": 1, "prefill_dp_rank": 0}} for case in cases}
    routes = "\n".join(ROUTER_MARKER + json.dumps({"schemaVersion": 1, "requestId": case, "workerId": 1,
        "dpRank": 0, "promptTokens": 32, "evidence": {"stage": "route", "routerSelectedTokens": 0,
                                                  "routerBestTokens": 0}}) for case in cases)
    workers = worker_registry({"schemaVersion": 1, "kind": "kimi-store-load-topology", "groups": [{
        "scope": SCOPE, "engineDpRank": 0, "workers": [{"ppRank": 0, "pcpRank": 0, "tpRank": 0}]}]})
    rows, matched = join(frontend, routes.encode(), ["\n".join(captures).encode()], {(SCOPE, 0): (1, 0)},
                         capture_join(workers, ["\n".join(worker_logs).encode()]))
    if matched != len(cases):
        raise ValueError("the fixture did not join the complete offer cohort")
    return rows


def qualify(source, checker):
    captures, worker_logs = [], []
    with TemporaryDirectory(prefix="kimi-store-destination-") as temp:
        observed = Path(temp) / "overlay"
        manifest = stage(source, observed, destination=True)
        stock, instrumented = (pool_methods(root / BLOCK_POOL) for root in (source, observed))
        for case in CASES:
            logs, stock_result = exercise(stock, source, case, False)
            lines, observed_result = exercise(instrumented, observed, case, True)
            if logs or stock_result != observed_result:
                raise ValueError(f"the observer changed the block allocator or host call in {case}")
            captures.extend(line for line in lines if line.startswith(shadow.MARKER))
            worker_logs.extend(line for line in lines if line.startswith(shadow.STORE_LOAD_MARKER))
    rows = join_fixture(CASES, captures, worker_logs)
    data = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "requireStageTiming": True, "offers": rows}
    verdict = check(checker, data, "accepted", command=LEAN_COMMAND)
    counts = verdict["details"]["timingByReuse"]["cacheHit"]["storeDestination"]
    if counts != {"offers": 8, "retainedAtSchedule": 6, "allRanksMatchedFirstHostForward": 2}:
        raise ValueError(f"destination rows were misclassified: {counts}")
    by_case = {}
    for row in rows:
        result = check(checker, {**data, "offers": [row]}, "accepted", command=LEAN_COMMAND)
        condition = result["details"]["timingByReuse"]["cacheHit"]["storeDestination"]
        name = row["offerId"]
        retained = name not in {"reallocated_same_id", "unpinned_same_id"}
        matched_forward = name in {"retained", "one_reference_released"}
        if (condition["retainedAtSchedule"], condition["allRanksMatchedFirstHostForward"]) != (retained, matched_forward):
            raise ValueError(f"the destination check misclassified {name}")
        by_case[name] = {"retainedAtSchedule": retained, "matchedFirstHostForward": matched_forward}
    invalid = deepcopy(data)
    invalid["offers"][0]["native"]["storeTransfers"]["loads"][0]["firstForward"]["hostIssueNs"] = 60
    negative = check(checker, invalid, "rejected", command=LEAN_COMMAND)
    return {"schemaVersion": 1, "kind": KIND, "manifest": manifest, "matchedNativeOutcomes": True,
            "scope": "Pinned allocator and scheduler/model-runner excerpts with scripted clock and worker membership",
            "fixture": data, "leanVerdict": verdict, "caseOutcomes": by_case,
            "forwardBeforeReturnRejected": negative["reason"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))


if __name__ == "__main__":
    main()
