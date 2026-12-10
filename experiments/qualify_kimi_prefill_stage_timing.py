"""Qualify staged Kimi scheduler timing hooks against the pinned code and a scripted clock."""

import argparse
import ast
from contextlib import nullcontext
from copy import deepcopy
import json
import logging
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from . import vllm_prefill_reuse_shadow as shadow
from .check_prefill_reuse_shadow import ROUTER_MARKER, join
from .stage_kimi_first_decode import SCHEDULER
from .stage_kimi_prefill_reuse import stage


def scheduler_parts(path, prefill_window=False):
    tree = ast.parse(path.read_bytes())
    scheduler = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Scheduler")
    methods = {node.name: node for node in scheduler.body if isinstance(node, ast.FunctionDef)}
    names = ("add_request", "_update_from_kv_xfer_finished")
    namespace = {
        "dyno_lean_prefill_reuse_shadow": shadow, "logger": logging.getLogger(__name__),
        "RequestStatus": SimpleNamespace(WAITING_FOR_REMOTE_KVS="remote", FINISHED_ERROR="failed"),
        "KV_FETCH_COMPLETED_WAITING": "reported",
    }
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=future + [methods[name] for name in names], type_ignores=[]),
                 str(path), "exec"), namespace)

    anchors = {
        "peek": "request = request_queue.peek_request()",
        "local": "new_computed_blocks, num_new_local_computed_tokens, request.shared_prefix_boundary, hit_diverged = ",
        "external": "ext_tokens, load_kv_async = ",
        "beginRemote": "request.status = RequestStatus.WAITING_FOR_REMOTE_KVS",
        "schedule": "scheduled_new_reqs.append(request)",
    }
    nodes = {node.lineno: node for node in ast.walk(methods["schedule"]) if isinstance(node, ast.stmt)}
    excerpts = {}
    for name, anchor in anchors.items():
        matches = []
        for node in nodes.values():
            text = ast.unparse(node) if isinstance(node, (ast.Assign, ast.Expr)) else ""
            if text.startswith(anchor) and (name != "external" or "get_num_new_matched_tokens" in text):
                matches.append(node)
        if len(matches) != 1:
            raise ValueError(f"expected one pinned scheduler statement for {name}, got {len(matches)}")
        node, = matches
        statements = [node]
        following = nodes.get(node.end_lineno + 1)
        if isinstance(following, ast.Expr) and ast.unparse(following).startswith("dyno_lean_prefill_reuse_shadow."):
            statements.append(following)
        excerpts[name] = compile(ast.Module(body=statements, type_ignores=[]), str(path), "exec")
    if prefill_window:
        finalize, = [
            node for node in ast.walk(methods["update_from_output"]) if isinstance(node, ast.If)
            and ast.unparse(node.test) == "prefill_stats is not None"
            and any(isinstance(child, ast.Expr) and ast.unparse(child).startswith("prefill_stats.finalize(")
                    for child in node.body)
        ]
        endpoint = []
        for node in finalize.body:
            endpoint.append(node)
            if isinstance(node, ast.Expr) and ast.unparse(node).startswith("prefill_stats.finalize("):
                break
        excerpts["result"] = compile(ast.Module(body=endpoint, type_ignores=[]), str(path), "exec")
    return namespace, excerpts


def exercise(parts, offer, capture_timing, *, completed_ns=None, stale=False):
    namespace, excerpts = parts
    now = 100
    retry = False
    queued, reports, log = [], [], []
    hit = offer == "hit" or offer.startswith("hit-")
    native = SimpleNamespace(request_id=f"attempt-{offer}", resumable=False, kv_transfer_params=None,
                             num_preemptions=0, num_prompt_tokens=32, status="waiting")

    def on_new_request(_):
        nonlocal now
        now += 12

    def local_lookup(_, _max_hit):
        nonlocal now
        now += 20 if retry else 10
        return (), 0, 0, False

    def external_lookup(_, _aligned):
        nonlocal now
        now += 40 if retry else 30
        if hit:
            return (16, True) if retry else (None, False)
        return 0, False

    connector = SimpleNamespace(on_new_request=on_new_request, update_connector_output=lambda _: None,
                                get_num_new_matched_tokens=external_lookup)
    scheduler = SimpleNamespace(
        requests={}, connector=connector, _enqueue_waiting_request=queued.append,
        log_stats=False, spec_decode_metrics_level="none", _get_local_prefix_cache_hit=local_lookup,
        _k31_ss=None, _k31_ss_unreported={}, finished_recving_kv_req_ids=set(),
        _set_kv_fetch_stage=lambda request, state: reports.append((request.request_id, state)),
        parallel_config=SimpleNamespace(data_parallel_index=0),
        kv_cache_manager=SimpleNamespace(estimate_cached_tokens=lambda _: 16 if hit else 0),
    )
    context = dict(namespace, self=scheduler, request=native, request_queue=SimpleNamespace(
        peek_request=lambda: queued[0]), max_cache_hit_length=None, block_aligned_local=0, scheduled_new_reqs=[])
    with (patch.object(shadow, "SCOPE", "fixture-prefill"), patch.object(shadow, "CAPTURE_TIMING", capture_timing),
          patch.object(shadow, "CAPTURE_PREFILL_WINDOW", capture_timing and completed_ns is not None),
          (patch.object(shadow, "clock_domain", return_value="d" * 64)
           if completed_ns is not None else nullcontext()),
          patch.object(shadow, "monotonic_ns", side_effect=lambda: now),
          patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, body: log.append(marker + body))):
        shadow.remember(native, SimpleNamespace(external_req_id=offer, resumable=False))
        namespace["add_request"](scheduler, native)
        now = 200
        exec(excerpts["peek"], context)
        now = 210
        exec(excerpts["local"], context)
        now = 235
        exec(excerpts["external"], context)
        first_lookup = context["ext_tokens"], context["load_kv_async"]
        if hit:
            retry = True
            now = 300
            exec(excerpts["peek"], context)
            exec(excerpts["local"], context)
            now = 350
            exec(excerpts["external"], context)
            now = 500
            exec(excerpts["beginRemote"], context)
            now = 800
            namespace["_update_from_kv_xfer_finished"](scheduler, SimpleNamespace(
                finished_recving=[native.request_id], finished_sending=[]))
            native.status = "waiting"
        now = 1000
        exec(excerpts["schedule"], context)
        native.prefill_stats = SimpleNamespace(num_prompt_tokens=32, num_local_cached_tokens=0,
                                               num_external_cached_tokens=context["ext_tokens"])
        if offer == "checked-miss":
            shadow.remember_store_lookup(native, SimpleNamespace(dyno_lean_lookup="checked_miss", hit_length=0))
        shadow.record(scheduler, SimpleNamespace(scheduled_new_reqs=[
            SimpleNamespace(req_id=request.request_id) for request in context["scheduled_new_reqs"]]))
        if completed_ns is not None:
            now = completed_ns
            context.update(prefill_stats=SimpleNamespace(finalize=lambda tokens: reports.append(("finalize", tokens))),
                           new_token_ids=[17], output_is_stale=stale)
            exec(excerpts["result"], context)
            return log, (first_lookup, context["ext_tokens"], context["load_kv_async"], reports)
    record, = log
    return record, {"firstLookup": first_lookup, "lastLookup": (context["ext_tokens"], context["load_kv_async"]),
                    "remoteReports": reports, "nativeRecord": json.loads(record.removeprefix(shadow.MARKER))}


def qualify(source, checker):
    offers = ("hit", "checked-miss", "unconfirmed-zero")
    with TemporaryDirectory(prefix="kimi-prefill-stage-") as temp:
        root = Path(temp)
        baseline_root, timed_root = root / "baseline", root / "timed"
        stage(source, baseline_root)
        manifest = stage(source, timed_root, stage_timing=True)
        baseline = scheduler_parts(baseline_root / SCHEDULER)
        timed = scheduler_parts(timed_root / SCHEDULER)
        observations, raw = {}, []
        for offer in offers:
            _, stock = exercise(baseline, offer, False)
            _, off = exercise(timed, offer, False)
            line, on = exercise(timed, offer, True)
            timing = on["nativeRecord"].pop("timing")
            if on != stock or off != stock or timing is None:
                raise ValueError(f"{offer} changed native behavior or lacks stage timing")
            observations[offer] = timing
            raw.append(line)

        frontend = {offer: {"request_id": offer, "input_tokens": 32, "worker": {
            "prefill_worker_id": 101, "prefill_dp_rank": 0}} for offer in offers}
        routes = "\n".join(ROUTER_MARKER + json.dumps({
            "schemaVersion": 1, "requestId": offer, "workerId": 101, "dpRank": 0, "promptTokens": 32,
            "evidence": {"stage": "route", "routerSelectedTokens": 0, "routerBestTokens": 0},
        }) for offer in offers).encode()
        rows, matched = join(frontend, routes, ["\n".join(raw).encode()], {("fixture-prefill", 0): (101, 0)})
        artifact = root / "timing.json"

        def check(candidate):
            artifact.write_text(json.dumps({"schemaVersion": 1, "kind": "prefill-reuse-shadow",
                                            "requireStageTiming": True, "offers": candidate}))
            result = subprocess.run([str(checker), "check-prefill-reuse-shadow", str(artifact)],
                                    capture_output=True, text=True, timeout=30)
            return json.loads(result.stdout)

        verdict = check(rows)
        details = verdict["details"]
        if (matched != len(offers) or verdict["reason"] != "prefill_stage_timing_checked"
                or details["joinedTimingOffers"] != len(offers)
                or details["timingByReuse"]["cacheHit"] != {
                    "nativeOffers": 1, "timedOffers": 1, "remotePendingOffers": 1,
                    "createdToScheduleP90Ns": 900,
                    "createdToEnqueueP90Ns": 12, "enqueueToFirstConsiderationP90Ns": 88,
                    "firstConsiderationToScheduleP90Ns": 800, "localLookupP90Ns": 30,
                    "externalLookupP90Ns": 70, "remotePendingP90Ns": 300, "otherAfterConsiderationP90Ns": 400,
                } or any(details["timingByReuse"][name]["timedOffers"] != 1
                         for name in ("checkedMiss", "unconfirmedZero"))):
            raise ValueError("Lean did not reproduce the scripted schedule or cache cohorts")

        missing = deepcopy(rows)
        missing[1]["native"]["timing"] = None
        overlaps = deepcopy(rows)
        overlaps[0]["native"]["timing"]["spans"][1]["startNs"] = 215
        reversed_stages = deepcopy(rows)
        reversed_stages[0]["native"]["timing"]["enqueuedNs"] = 250
        controls = {name: check(rows)["reason"] for name, rows in (
            ("missingTiming", missing), ("overlappingSpans", overlaps), ("invertedStages", reversed_stages))}
        if controls != {"missingTiming": "prefill_stage_timing_incomplete",
                        "overlappingSpans": "invalid_prefill_reuse_shadow_evidence",
                        "invertedStages": "invalid_prefill_reuse_shadow_evidence"}:
            raise ValueError(f"unexpected timing controls: {controls}")
    return {"kind": "kimi-prefill-stage-timing-fixture", "schemaVersion": 1,
            "scope": "pinned scheduler methods and staged excerpts with scripted transport, cache and clock",
            "overlayManifest": manifest, "observations": observations, "matchedNativeOutcomes": True,
            "controls": controls, "leanVerdict": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(qualify(args.source, args.checker.resolve()), indent=2) + "\n")


if __name__ == "__main__":
    main()
