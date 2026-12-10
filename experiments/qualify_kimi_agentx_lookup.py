"""Qualify Mooncake lookup timing on the C56 or original HT1 stock paths on CPU."""

import argparse
import ast
from collections import deque
from concurrent.futures import Future
from copy import deepcopy
import dataclasses
import json
import logging
from pathlib import Path
from threading import BoundedSemaphore
from types import MethodType, SimpleNamespace as NS
from unittest.mock import patch

from dynosim.capture import json_bytes, sha256
from . import vllm_prefill_reuse_shadow as shadow
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .check_kimi_agentx_stock_prefill import require_lookup_capacity
from .check_prefill_reuse_shadow import ROUTER_MARKER, join
from .qualify_kimi_agentx_stock_capture import verify_loader
from .stage_kimi_prefill_reuse import (
    AGENTX_REVISION, AGENTX_SCHEDULER_SHA256, AGENTX_STORE_DATA_SHA256, AGENTX_STORE_SCHEDULER_SHA256,
    AGENTX_STORE_WORKER_SHA256, HT1_LOOKUP_SOURCE, HT1_REVISION, PROBE, REQUEST, SCHEDULER, STORE_DATA,
    STORE_PROTOCOL, STORE_SCHEDULER, STORE_WORKER,
)


SCOPE = "fixture-lookup-service"
SOURCES = {STORE_WORKER: AGENTX_STORE_WORKER_SHA256, STORE_SCHEDULER: AGENTX_STORE_SCHEDULER_SHA256,
           STORE_DATA: AGENTX_STORE_DATA_SHA256, STORE_PROTOCOL: HT1_LOOKUP_SOURCE[STORE_PROTOCOL]}
CASES = ("prefetched-pending", "prefetched-ready", "cap-fallback", "signature-changed",
         "different-owner", "queued-expiry", "transport-timeout")


def native_methods(source, overlay=None, *, source_hashes=SOURCES):
    selected = {STORE_WORKER: {"LookupKeyClient", "LookupState", "_lookup_signature"},
                STORE_SCHEDULER: {"MooncakeStoreScheduler"}, STORE_DATA: {"TailKeyBoundary", "MooncakeLookupResult", "LoadSpec"},
                STORE_PROTOCOL: {"LOOKUP_MSG", "TAIL_KEY_BOUNDARY_ENTRY_SIZE", "OLDER_TAIL_FLAG", "encode_lookup_response",
                           "decode_lookup_response"}}
    functions = {"LookupKeyClient": {"_LookupExpired", "_lookup", "lookup", "prefetch", "discard"},
                 "MooncakeStoreScheduler": {"_lookup_align", "start_lookup_prefetch", "get_num_new_matched_tokens"}}
    body = ast.parse("from __future__ import annotations").body
    for name in selected:
        raw = (source / name).read_bytes()
        if sha256(raw) != source_hashes[name]:
            raise ValueError(f"{name} differs from the pinned vLLM source")
        if overlay is not None and name in (STORE_WORKER, STORE_SCHEDULER):
            raw = (overlay / name).read_bytes()
        for node in ast.parse(raw).body:
            key = getattr(node, "name", None)
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                key = node.target.id
            if key in selected[name]:
                if key in functions:
                    node.body = [entry for entry in node.body if getattr(entry, "name", None) in functions[key]]
                body.append(node)
    native = {"__name__": __name__, "dataclasses": dataclasses, "dataclass": dataclasses.dataclass,
              "prefill_shadow": shadow, "logger": logging.Logger("fixture", logging.CRITICAL)}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), native)
    return native


def waiting_paths(source, overlay=None, *, scheduler_sha=AGENTX_SCHEDULER_SHA256):
    raw = (source / SCHEDULER).read_bytes()
    if sha256(raw) != scheduler_sha:
        raise ValueError("expected the pinned vLLM scheduler")
    tree = ast.parse((overlay / SCHEDULER).read_bytes() if overlay is not None else raw)
    scheduler, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Scheduler"]
    schedule, = [node for node in scheduler.body if getattr(node, "name", None) == "schedule"]
    limit, = [node for node in scheduler.body if getattr(node, "name", None) == "_admits_inflight_kv_load"]
    skip, = [node for node in ast.walk(schedule) if isinstance(node, ast.If) and ast.unparse(node.test) == "ext_tokens is None"]
    if not isinstance(skip.body[-1], ast.Continue):
        raise ValueError("expected the native pending branch to skip this wait pass")
    skip.body[-1] = ast.Return(value=ast.Constant(True))
    module = ast.parse("""def pending(self, request, request_queue, ext_tokens, num_running, token_budget,
            input_budget, draft_slots, num_async_kv_loads, skip_request):
    return False

def after_allocation(self, request, load_kv_async, num_external_computed_tokens):
    did_prefix_cache_lookup = True
    num_new_local_computed_tokens = 0
""")
    module.body[0].body.insert(0, skip)
    prefix, = [node for node in ast.walk(schedule) if isinstance(node, ast.If)
               and ast.unparse(node.test) == "did_prefix_cache_lookup"
               and "record_prefix_cache_stats" in ast.unparse(node)]
    module.body[1].body.append(prefix)
    module.body.append(limit)
    native = {"dyno_lean_prefill_reuse_shadow": shadow, "KV_FETCH_IN_PROGRESS": "loading",
              "KV_FETCH_COMPLETED_WAITING": "loaded"}
    exec(compile(ast.fix_missing_locations(module), str(source / SCHEDULER), "exec"), native)
    return native


class Executor:
    def __init__(self):
        self.queue = deque()

    def submit(self, operation, *args):
        future = Future()
        self.queue.append((future, operation, args))
        return future

    def step(self):
        future, operation, args = self.queue.popleft()
        if future.set_running_or_notify_cancel():
            try:
                result = operation(*args)
            except Exception as error:
                future.set_exception(error)
            else:
                future.set_result(result)


def exercise(native, waiting, case, capture, *, advance_pass_before_commit=False):
    now = NS(ns=100)
    native["time"] = NS(monotonic=lambda: now.ns / 1e9)
    client = native["LookupKeyClient"]()
    client._lookups = {}
    client.executor = Executor()
    client._prefetch_slots = BoundedSemaphore(16)
    client._lookup_ttl_s = 30
    client._lookup_timeout_s = 0.0000001 if case == "queued-expiry" else 60
    breaker = []
    client.circuit_breaker = NS(allow=lambda: True, record_success=lambda: breaker.append("success"),
                                record_failure=lambda: breaker.append("failure"))
    scheduler = native["MooncakeStoreScheduler"]()
    scheduler.client, scheduler.load_specs = client, {}
    scheduler.enable_lookup = scheduler.lookup_async = scheduler.load_async = True
    scheduler.enable_partial_hash_hits, scheduler._block_size = False, 16
    scheduler.parallel_config = NS(data_parallel_index=0)
    sent, log = [], []
    service = NS(ns=20)
    engine = NS(max_num_active_reqs=32, scheduler_config=NS(max_async_kv_loads_per_step=2, max_num_inflight_kv_loads=4),
                _kv_fetch_counts={"loading": 3, "loaded": 0}, _aborted_kv_loads=[],
                kv_cache_manager=NS(record_prefix_cache_stats=lambda request, local: (request, local)))
    engine._admits_inflight_kv_load = MethodType(waiting["_admits_inflight_kv_load"], engine)
    skips = []

    def request():
        return NS(request_id="attempt-" + case, num_tokens=32, num_prompt_tokens=32,
                  block_hashes=[b"aaaa", b"bbbb"], skip_reading_external_kv=False, num_preemptions=0)

    def transport(frames, _deadline):
        if frames[0] != b"lookup":
            raise AssertionError("unexpected lookup RPC tag")
        sent.append(frames[3].hex())
        now.ns += service.ns
        if case == "transport-timeout":
            raise TimeoutError("scripted transport failure")
        hit = 8 if case == "signature-changed" and len(sent) == 1 else 16
        return native["encode_lookup_response"](native["MooncakeLookupResult"](hit))

    client._request = transport
    offer = request()
    engine_input = NS(external_req_id=case, resumable=False)

    def check_waiting(at, second=False):
        now.ns = at
        shadow.considered(offer)
        result = scheduler.get_num_new_matched_tokens(offer, 0)
        running, budget, load_count = 32, 64, 2
        if case == "cap-fallback":
            engine.scheduler_config.max_async_kv_loads_per_step = 0 if second else 2
            if second:
                running = 31
                engine._aborted_kv_loads[:] = [1]
        if case == "signature-changed":
            running, budget = 31, 0
        skipped = waiting["pending"](engine, offer, "waiting", result[0], running, budget, 64, 1,
                                     load_count, skips.append)
        if skipped != (result[0] is None):
            raise ValueError(f"{case}: native wait branch disagreed with the lookup result")
        return result

    with (patch.object(shadow, "SCOPE", SCOPE), patch.object(shadow, "CAPTURE_TIMING", True),
          patch.object(shadow, "CAPTURE_LOOKUP_SERVICE", capture), patch.object(shadow, "CAPTURE_PREFILL_WINDOW", True),
          patch.object(shadow, "monotonic_ns", side_effect=lambda: now.ns),
          patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, payload: log.append(marker + payload))):
        shadow.remember(offer, engine_input)
        if case == "cap-fallback":
            for index in range(16):
                if not client.prefetch(f"ahead-{index}", 32, [b"cccc"]):
                    raise ValueError("the fixture did not saturate the native prefetch limit")
        now.ns = 120
        scheduler.start_lookup_prefetch(offer)
        if (offer.request_id not in client._lookups) != (case == "cap-fallback"):
            raise ValueError("prefetch limit did not produce the expected admission fallback")
        now.ns = 125
        shadow.enqueued(offer)
        if case in {"prefetched-ready", "signature-changed", "different-owner"}:
            now.ns = 130
            client.executor.step()
        if case == "signature-changed":
            offer.block_hashes = [b"dddd"]
        if case == "different-owner":
            now.ns = 190
            offer = request()
            shadow.remember(offer, engine_input)
            shadow.enqueued(offer)
        now.ns = 200
        shadow.considered(offer)
        first = check_waiting(230)
        second = check_waiting(270, second=True)
        if case == "signature-changed":
            for at in range(301, 308):
                if check_waiting(at) != (None, False):
                    raise ValueError("the sample-cap case did not stay pending")
        now.ns = 450
        if case == "cap-fallback":
            service.ns = 5
            for _ in range(16):
                client.executor.step()
        if client.executor.queue:
            service.ns = 100
            client.executor.step()
        now.ns = 700
        shadow.considered(offer)
        final = scheduler.get_num_new_matched_tokens(offer, 0)
        now.ns = 710
        engine._aborted_kv_loads.clear()
        if advance_pass_before_commit:
            shadow.considered(offer)
        waiting["after_allocation"](engine, offer, final[1], final[0])
        now.ns = 730
        repeated = scheduler.get_num_new_matched_tokens(offer, 0)
        now.ns = 800
        shadow.scheduled(offer)
        offer.prefill_stats = NS(num_prompt_tokens=32, num_local_cached_tokens=0, num_external_cached_tokens=final[0])
        scheduler.requests = {offer.request_id: offer}
        shadow.record(scheduler, NS(scheduled_new_reqs=[NS(req_id=offer.request_id)]))
    expected = (0, False) if case in {"queued-expiry", "transport-timeout"} else (16, True)
    early = expected if case in {"queued-expiry", "prefetched-ready", "different-owner"} else (None, False)
    if (first, second, final, repeated) != (early, early, expected, expected):
        raise ValueError(f"{case} did not exercise the intended C56 scheduler outcomes")
    if ((case == "queued-expiry" and (sent or breaker))
            or (case == "transport-timeout" and breaker != ["failure"])):
        raise ValueError(f"wrong circuit breaker effect for {case}")
    line, = log
    return line, {"initialMatch": first, "finalMatch": final, "rpcs": len(sent), "breaker": breaker, "skips": len(skips)}


def qualify(source, packet, lean, *, ht1_overlay=False):
    packet = packet.resolve()
    raw_manifest = (packet / ("prefill-reuse-manifest.json" if ht1_overlay else "capture-manifest.json")).read_bytes()
    manifest = json.loads(raw_manifest)
    if ht1_overlay:
        if (manifest.get("engineRevision") != HT1_REVISION or manifest.get("lookupService") is not True
                or manifest.get("lookupAdmission") is not True
                or manifest.get("sourceSha256") != HT1_LOOKUP_SOURCE):
            raise ValueError("expected the exact HT1 lookup overlay")
        if not all(sha256((source / name).read_bytes()) == digest for name, digest in HT1_LOOKUP_SOURCE.items()):
            raise ValueError("HT1 stock source differs from the published pin")
        edited = manifest["overlaySha256"]
        if (edited.keys() != {REQUEST, SCHEDULER, STORE_WORKER, STORE_SCHEDULER, PROBE}
                or not all(sha256((packet / name).read_bytes()) == digest for name, digest in edited.items())):
            raise ValueError("HT1 overlay files differ from the staged digests")
        overlay, sources, scheduler_sha = packet, HT1_LOOKUP_SOURCE, HT1_LOOKUP_SOURCE[SCHEDULER]
        kind, build = "kimi-ht1-lookup-service-qualification", "HT1"
        pins = {"engineRevision": HT1_REVISION, "observerManifestSha256": sha256(raw_manifest),
                "sourceSha256": HT1_LOOKUP_SOURCE, "overlaySha256": edited}
    else:
        if manifest.get("lookupService") is not True or manifest.get("lookupCapacity") is not True:
            raise ValueError("expected a C56 packet with lookup service observation")
        verify_loader(packet, source, False, False, False, store_pressure=bool(manifest.get("storePressure")), lookup_service=True)
        overlay, sources, scheduler_sha = packet / "prefill-overlay", SOURCES, AGENTX_SCHEDULER_SHA256
        kind, build = "kimi-agentx-lookup-service-qualification", "C56"
        pins = {"engineRevision": AGENTX_REVISION, "windowPlanSha256": manifest["windowPlanSha256"],
                "captureManifestSha256": sha256(raw_manifest)}
    stock = native_methods(source, source_hashes=sources)
    observed = native_methods(source, overlay, source_hashes=sources)
    stock_waiting = waiting_paths(source, scheduler_sha=scheduler_sha)
    observed_waiting = waiting_paths(source, overlay, scheduler_sha=scheduler_sha)
    cases, lines = {}, []

    def timing(marker):
        return json.loads(marker.removeprefix(shadow.MARKER))["timing"].get("storeLookupTiming")

    for name in CASES:
        _, baseline = exercise(stock, stock_waiting, name, False)
        silent, disabled = exercise(observed, observed_waiting, name, False)
        line, enabled = exercise(observed, observed_waiting, name, True)
        if baseline != enabled or baseline != disabled or timing(silent) is not None:
            raise ValueError(f"lookup observation changed {build} behavior in {name}")
        lines.append(line)
        cases[name] = {**enabled, "timing": timing(line)}
    expected = {"prefetched-pending": ("prefetch", 120, 450, 550, 700, 230, 270, 2),
                "prefetched-ready": ("prefetch", 120, 130, 150, 230, None, None, 0),
                "cap-fallback": ("admission", 230, 530, 630, 700, 230, 270, 2),
                "signature-changed": ("admission", 230, 450, 550, 700, 230, 307, 9)}
    for name, case in cases.items():
        current = case["timing"]
        actual = None
        if current:
            pending = current.get("pending", {})
            actual = (*[current[key] for key in ("origin", "submittedNs", "startedNs", "returnedNs", "consumedNs")],
                      pending.get("firstNs"), pending.get("lastNs"), pending.get("polls", 0))
        if actual != expected.get(name):
            raise ValueError(f"{name} attributed the wrong lookup future or polls: {actual}")
    frontend = {case: {"request_id": case, "input_tokens": 32, "worker": {
        "prefill_worker_id": 101, "prefill_dp_rank": 0}} for case in cases}
    routes = b"\n".join(ROUTER_MARKER.encode() + json.dumps({
        "schemaVersion": 1, "requestId": case, "workerId": 101, "dpRank": 0, "promptTokens": 32,
        "evidence": {"stage": "route", "routerSelectedTokens": 0, "routerBestTokens": 0},
    }).encode() for case in cases)
    rows, _ = join(frontend, routes, ["\n".join(lines).encode()], {(SCOPE, 0): (101, 0)})
    require_lookup_capacity(rows)
    payload = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "requireStageTiming": True, "offers": rows}
    verdict = check(lean, payload, "accepted", command="check-prefill-reuse-shadow")
    pipeline = verdict["details"]["timingByReuse"]["cacheHit"]["storeLookupPipeline"]
    if (pipeline["prefetchedLookups"], pipeline["admissionLookups"], pipeline["observedPendingLookups"],
            pipeline["pendingPolls"], pipeline["executorQueueAfterFirstPendingP90Ns"]) != (2, 2, 3, 13, 300):
        raise ValueError(f"Lean did not reproduce the native lookup timing breakdown: {pipeline}")
    capacity = ("capacitySamples", "pollsWithBothCapacityGatesClosed", "fullySampledLookupsBlockedAtAllPolls",
                "lookupsWithAnOpenCapacityGate", "lookupsWithIncompleteCapacitySamples")
    if tuple(pipeline[key] for key in capacity) != (12, 11, 1, 1, 1):
        raise ValueError(f"Lean did not distinguish closed, open and incomplete capacity samples: {pipeline}")
    negatives = {}
    for name, field, value in (("beforeConsideration", "firstNs", 180), ("afterConsume", "lastNs", 750), ("noPolls", "polls", 0)):
        corrupted = deepcopy(payload)
        timed = next(row for row in corrupted["offers"] if row["offerId"] == "prefetched-pending")
        timed["native"]["timing"]["storeLookupTiming"]["pending"][field] = value
        negatives[name] = check(lean, corrupted, "rejected", command="check-prefill-reuse-shadow")["reason"]
    for name, field, value in (("duplicatePoll", "poll", 1), ("unorderedGate", "observedNs", 229),
                              ("unlimitedEncodedAsZero", "stepLoadLimit", 0)):
        corrupted = deepcopy(payload)
        timed = next(row for row in corrupted["offers"] if row["offerId"] == "prefetched-pending")
        timed["native"]["timing"]["storeLookupTiming"]["pending"]["gates"][1][field] = value
        negatives[name] = check(lean, corrupted, "rejected", command="check-prefill-reuse-shadow")["reason"]
    previous_format = deepcopy(rows)
    timed = next(row for row in previous_format if row["offerId"] == "prefetched-pending")
    timed["native"]["timing"]["storeLookupTiming"]["pending"].pop("gates")
    try:
        require_lookup_capacity(previous_format)
    except ValueError as error:
        if "requires capacity samples" not in str(error):
            raise
        negatives["unsealedTimingOnly"] = "rejected"
    else:
        raise ValueError("a capacity packet accepted timing from the previous observer")
    # Add scripted endpoints to exercise the stock-window checker on the native lookup samples.
    window_rows = deepcopy(rows)
    for i, row in enumerate(window_rows):
        row["prefillArrivalUs"] = 0 if row["offerId"] == "prefetched-pending" else 20_000_000 + i
        row["frontendTtftNs"] = 1600
        row["native"]["timing"].update(completedNs=900, schedulerClock=sha256(f"scripted {build} host clock".encode()))
    window = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "offers": window_rows,
              "stockProfilingWindow": {"durationUs": 120_000_000, "burstOffsetUs": 0, "lookupCapacity": True}}
    checked = check(lean, window, "accepted", command="check-prefill-reuse-shadow")
    ceiling = checked["details"]["lookupFrontendTtftScreen"]
    full, discovery, held = (ceiling[key] for key in ("fullRun", "discovery", "heldOut"))
    if (full["offers"], full["allClosedOffers"], full["openPollOffers"], full["partialOffers"],
            full["unresolvedOffers"], full["additionalCrossings"], full["crossingsNeeded"]) != (7, 1, 1, 1, 4, 6, 7):
        raise ValueError(f"Lookup ceiling lost capacity coverage or changed the population: {full}")
    if (discovery["optimisticP90Ns"], discovery["decision"], held["optimisticP90Ns"], held["decision"]) != (
            1500, "even_optimistic_ceiling_misses_target", 1070, "headroom_unresolved"):
        raise ValueError(f"Lookup ceiling did not use the earliest available poll: {ceiling}")

    incomplete = deepcopy(window)
    blocked = next(row for row in incomplete["offers"] if row["offerId"] == "prefetched-pending")
    blocked["native"]["timing"]["storeLookupTiming"]["pending"]["gates"].pop()
    partial = check(lean, incomplete, "accepted", command="check-prefill-reuse-shadow")
    opening = partial["details"]["lookupFrontendTtftScreen"]["discovery"]
    if (opening["partialOffers"], opening["optimisticP90Ns"], opening["decision"]) != (1, 1030, "headroom_unresolved"):
        raise ValueError(f"An omitted poll made the ceiling too narrow: {opening}")
    blocked["native"]["timing"].pop("completedNs")
    missing = check(lean, incomplete, "inconclusive", command="check-prefill-reuse-shadow")
    missing_screen = missing["details"]["lookupFrontendTtftScreen"]["fullRun"]
    if missing_screen != {"offers": len(window_rows), "completeOffers": len(window_rows) - 1,
                          "decision": "inconclusive_missing_native_endpoints"}:
        raise ValueError(f"A missing endpoint escaped the window census: {missing_screen}")

    if ht1_overlay:
        admitted = cases["cap-fallback"]["timing"]["admission"]
        if admitted != {"observedNs": 710, "loadAsync": True, "externalTokens": 16}:
            raise ValueError(f"HT1 did not tie native allocation to the consumed lookup: {admitted}")
        stale_line, later_pass = exercise(observed, observed_waiting, "cap-fallback", True,
                                          advance_pass_before_commit=True)
        if (timing(stale_line).get("admission") is not None
                or any(value != cases["cap-fallback"][key] for key, value in later_pass.items())):
            raise ValueError("HT1 attributed an allocation to a lookup consumed in a different pass")
        negatives["admissionInLaterPass"] = "no_admission_evidence"
        conditional = held["stockMode"]
        if (conditional["offersWithObservedModeAndCompletePolls"], conditional["optimisticP90Ns"],
                conditional["additionalCrossings"], conditional["decision"]) != (
                1, 1500, 5, "even_optimistic_ceiling_misses_target"):
            raise ValueError(f"The stock-mode bound treated an open compute gate as an open load gate: {conditional}")
        alternate = deepcopy(window)
        case = next(row for row in alternate["offers"] if row["offerId"] == "cap-fallback")
        admission = case["native"]["timing"]["storeLookupTiming"]["admission"]
        admission.update(loadAsync=False, externalTokens=0)
        comparison = check(lean, alternate, "accepted", command="check-prefill-reuse-shadow")
        alternate_mode = comparison["details"]["lookupFrontendTtftScreen"]["heldOut"]["stockMode"]
        if alternate_mode["optimisticP90Ns"] != held["optimisticP90Ns"]:
            raise ValueError("The hypothetical compute branch did not regain the open poll")
        admission["loadAsync"] = True
        negatives["asyncAdmissionWithoutExternalTokens"] = check(
            lean, alternate, "rejected", command="check-prefill-reuse-shadow")["reason"]
        admission.update(observedNs=699, externalTokens=16)
        negatives["admissionBeforeLookupConsumption"] = check(
            lean, alternate, "rejected", command="check-prefill-reuse-shadow")["reason"]

    return {"kind": kind, "schemaVersion": 1, **pins,
            "lookupCapacityCeiling": {"leanInputSha256": sha256(json_bytes(window)), "screen": ceiling,
                                      "omittedPoll": opening, "missingEndpoint": missing_screen},
            "measurementScope": f"pinned {build} lookup client, waiting branch and wire codec with scripted capacity, clocks and replies",
            "matchedNativeOutcomes": True, "cases": cases, "negativeControls": negatives, "leanVerdict": verdict}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "packet", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    parser.add_argument("--ht1-overlay", action="store_true", help="qualify the original HT1 observer directory")
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.packet, args.lean, ht1_overlay=args.ht1_overlay)))
