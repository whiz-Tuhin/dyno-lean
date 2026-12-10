"""Exercise the native waiting-queue gates with and without the Kimi observer."""

import argparse
import ast
from collections import deque
from copy import deepcopy
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from dynosim.capture import json_bytes
from . import vllm_prefill_reuse_shadow as shadow
from .audit_glm_c640 import check
from .check_prefill_reuse_shadow import ROUTER_MARKER, join
from .check_glm_pair_witness import LEAN
from .stage_kimi_first_decode import SCHEDULER
from .stage_kimi_prefill_reuse import REQUEST_QUEUE, stage


CASES = {
    "active_limit": ("no_compute_budget", [], [], {"active_count": 4}),
    "zero_token_budget": ("no_compute_budget", [], [], {"token_budget": 0}),
    "input_reserved_for_drafts": ("no_compute_budget", [], [], {"input_budget": 4}),
    "stale_output": ("undrained_output", ["skip"], ["skip"], {"undrained": True}),
    "previous_load": ("prior_load_report_pending", ["skip"], ["skip"], {"prior_load": True}),
    "lora_limit": ("lora_limit", ["skip"], ["skip"], {"blocked_lora": True}),
    "initial_gates_clear": ("initial_gates_clear", ["skip"], ["pass"], {}),
}


def native_gates(path):
    tree = ast.parse(path.read_bytes())
    scheduler = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Scheduler")
    methods = {node.name: node for node in scheduler.body if isinstance(node, ast.FunctionDef)}
    loop, = [node for node in ast.walk(methods["schedule"]) if isinstance(node, ast.While)
             and ast.unparse(node.body[0]).startswith("num_running = len(self.running)")]
    stop, = [i for i, node in enumerate(loop.body) if ast.unparse(node) == "num_external_computed_tokens = 0"]
    wrapper = ast.parse(
        "def visit(self, token_budget, input_budget, draft_slots, scheduled_loras, skip_request, actions):\n"
        "    take_async_kv = True\n"
        "    for _ in range(1):\n"
        "        actions.append('pass')\n"
    ).body[0]
    # Run exactly one waiting-queue iteration, ending before downstream allocations.
    wrapper.body[-1].body[:0] = loop.body[:stop]
    namespace = {"dyno_lean_prefill_reuse_shadow": shadow, "logger": logging.getLogger(__name__),
                 "RequestStatus": Record(WAITING_FOR_REMOTE_KVS="remote", WAITING="waiting", PREEMPTED="preempted",
                                         WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR="grammar",
                                         WAITING_FOR_STREAMING_REQ="streaming"),
                 "PauseState": Record(UNPAUSED="unpaused")}
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=future + [methods["_handle_blocked_waiting_request"], wrapper], type_ignores=[]),
                 str(path), "exec"), namespace)
    return namespace["visit"], namespace["_handle_blocked_waiting_request"]


def pinned_fcfs_queue(source):
    path = source / REQUEST_QUEUE
    tree = ast.parse(path.read_bytes())
    queue = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FCFSRequestQueue")
    peek = next(node for node in queue.body if isinstance(node, ast.FunctionDef) and node.name == "peek_request")
    namespace = {}
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=future + [peek], type_ignores=[]), str(path), "exec"), namespace)

    class FixtureQueue(deque):
        peek_request = namespace["peek_request"]

    return FixtureQueue


def exercise(engine, queue, name, observe, *, active_count=0, token_budget=64, input_budget=64,
             undrained=False, prior_load=False, blocked_lora=False):
    visit, blocked = engine
    request = Record(request_id=f"attempt-{name}", status="remote", num_stale_output_tokens=int(undrained),
                     drop_stale_output=False, lora_request=Record(lora_int_id=2) if blocked_lora else None,
                     num_preemptions=0, num_prompt_tokens=32,
                     prefill_stats=Record(num_prompt_tokens=32, num_local_cached_tokens=0,
                                          num_external_cached_tokens=16))
    held = queue([request])
    scheduler = Record(running=[None] * active_count, num_waiting_for_streaming_input=0, max_num_active_reqs=4,
                       _pause_state="unpaused", kv_holding_waiting=held, async_kv_waiting=None,
                       scheduler_config=Record(max_num_inflight_kv_loads=1), finished_recving_kv_req_ids=set(),
                       _k31_ss_fresh={request.request_id} if prior_load else set(),
                       lora_config=Record(max_loras=1) if blocked_lora else None,
                       _update_waiting_for_remote_kv=lambda _: True, _reserve_parked=lambda _: None,
                       parallel_config=Record(data_parallel_index=0), requests={request.request_id: request})
    scheduler._handle_blocked_waiting_request = lambda req: blocked(scheduler, req)
    log = []
    now = 100
    with (patch.object(shadow, "SCOPE", "fixture-kimi-prefill"), patch.object(shadow, "CAPTURE_TIMING", True),
          patch.object(shadow, "CAPTURE_QUEUE_GATES", observe),
          patch.object(shadow, "monotonic_ns", side_effect=lambda: now),
          patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, body: log.append(marker + body))):
        shadow.remember(request, Record(external_req_id=name, resumable=False))
        shadow.enqueued(request)
        now = 200
        shadow.considered(request)
        shadow.remote_started(request)
        visits = []
        for now in (300, 400, 600):
            actions = []
            if now == 600:
                scheduler.finished_recving_kv_req_ids.add(request.request_id)
                shadow.remote_reported(request)
            visit(scheduler, token_budget, input_budget, 4, {1}, lambda _: actions.append("skip"), actions)
            visits.append(actions)
        now = 1000
        scheduler.running.clear()
        scheduler._k31_ss_fresh.clear()
        request.num_stale_output_tokens = 0
        actions = []
        visit(scheduler, 64, 64, 4, {2}, lambda _: actions.append("skip"), actions)
        if actions != ["pass"]:
            raise ValueError(f"{name} failed to pass the waiting gates after clearing the blockers")
        shadow.scheduled(request)
        shadow.record(scheduler, Record(scheduled_new_reqs=[Record(req_id=request.request_id)]))
    record, = log
    return visits, record


def qualify(source, checker):
    with TemporaryDirectory(prefix="kimi-queue-gates-") as temp:
        output = Path(temp) / "gates"
        manifest = stage(source, output, queue_gates=True)
        stock, instrumented = (native_gates(root / SCHEDULER) for root in (source, output))
        queue = pinned_fcfs_queue(source)
        evidence = {}
        for name, (reason, pending, ready, args) in CASES.items():
            visits, _ = exercise(stock, queue, name, False, **args)
            off, off_record = exercise(instrumented, queue, name, False, **args)
            on, record = exercise(instrumented, queue, name, True, **args)
            captured = json.loads(record.removeprefix(shadow.MARKER))["timing"]["pendingGates"]
            clean_record = json.loads(off_record.removeprefix(shadow.MARKER))
            if (visits != [pending, pending, ready] or visits != off or visits != on
                    or "pendingGates" in clean_record["timing"]
                    or [(sample["reason"], sample["observedNs"]) for sample in captured] != [(reason, 300)]):
                raise ValueError(f"the observer changed native gate outcomes or misclassified {name}")
            evidence[name] = {"nativeVisits": visits, "log": record}
    frontend = {name: {"request_id": name, "input_tokens": 32,
                      "worker": {"prefill_worker_id": 101, "prefill_dp_rank": 0}} for name in CASES}
    routes = "\n".join(ROUTER_MARKER + json.dumps({"schemaVersion": 1, "requestId": name, "workerId": 101,
        "dpRank": 0, "promptTokens": 32, "evidence": {"stage": "route", "routerSelectedTokens": 0,
                                                   "routerBestTokens": 0}}) for name in CASES).encode()
    native = "\n".join(row["log"] for row in evidence.values()).encode()
    rows, matched = join(frontend, routes, [native], {("fixture-kimi-prefill", 0): (101, 0)})
    data = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "requireStageTiming": True, "offers": rows}
    verdict = check(checker, data, "accepted", command="check-prefill-reuse-shadow")
    expected = {"observerOffers": 7, "sampledOffers": 7, "no_compute_budget": 3,
                "undrained_output": 1, "prior_load_report_pending": 1,
                "lora_limit": 1, "initial_gates_clear": 1}
    if matched != len(CASES) or verdict["details"]["timingByReuse"]["cacheHit"]["pendingQueueGates"] != expected:
        raise ValueError("Lean did not reproduce the matched scheduler gate cases")
    controls = {}
    for name, field, value in (("relabelled_stop", "reason", "wrong"),
                               ("probe_after_receive", "observedNs", 601)):
        changed = deepcopy(data)
        changed["offers"][0]["native"]["timing"]["pendingGates"][0][field] = value
        controls[name] = check(checker, changed, "rejected", command="check-prefill-reuse-shadow")["reason"]
    return {"schemaVersion": 1, "kind": "kimi-prefill-queue-gates-fixture",
            "scope": "Pinned waiting-queue excerpts with scripted requests and one scheduler clock",
            "manifest": manifest, "cases": evidence, "matchedNativeOutcomes": True,
            "leanVerdict": verdict, "negativeControls": controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))


if __name__ == "__main__":
    main()
