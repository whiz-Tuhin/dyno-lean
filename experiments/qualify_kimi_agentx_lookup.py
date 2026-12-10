"""Qualify the C56 Mooncake lookup timing against the pinned stock paths on CPU."""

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
from types import SimpleNamespace as NS
from unittest.mock import patch

from dynosim.capture import json_bytes, sha256
from . import vllm_prefill_reuse_shadow as shadow
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .check_prefill_reuse_shadow import ROUTER_MARKER, join
from .qualify_kimi_agentx_stock_capture import verify_loader
from .stage_kimi_prefill_reuse import (
    AGENTX_REVISION, AGENTX_STORE_DATA_SHA256, AGENTX_STORE_SCHEDULER_SHA256, AGENTX_STORE_WORKER_SHA256,
    STORE_DATA, STORE_SCHEDULER, STORE_WORKER,
)


SCOPE = "fixture-lookup-service"
PROTOCOL = str(Path(STORE_WORKER).with_name("protocol.py"))
SOURCES = {STORE_WORKER: AGENTX_STORE_WORKER_SHA256, STORE_SCHEDULER: AGENTX_STORE_SCHEDULER_SHA256,
           STORE_DATA: AGENTX_STORE_DATA_SHA256, PROTOCOL: "cc477258561c116c37d9f69d2f6bd8238ff54fc4be26634b5d93871a31035a4a"}
CASES = ("prefetched-pending", "prefetched-ready", "cap-fallback", "signature-changed",
         "different-owner", "queued-expiry", "transport-timeout")


def native_methods(source, overlay=None):
    selected = {STORE_WORKER: {"LookupKeyClient", "LookupState", "_lookup_signature"},
                STORE_SCHEDULER: {"MooncakeStoreScheduler"}, STORE_DATA: {"TailKeyBoundary", "MooncakeLookupResult", "LoadSpec"},
                PROTOCOL: {"LOOKUP_MSG", "TAIL_KEY_BOUNDARY_ENTRY_SIZE", "OLDER_TAIL_FLAG", "encode_lookup_response",
                           "decode_lookup_response"}}
    functions = {"LookupKeyClient": {"_LookupExpired", "_lookup", "lookup", "prefetch", "discard"},
                 "MooncakeStoreScheduler": {"_lookup_align", "start_lookup_prefetch", "get_num_new_matched_tokens"}}
    body = ast.parse("from __future__ import annotations").body
    for name, digest in SOURCES.items():
        raw = (source / name).read_bytes()
        if sha256(raw) != digest:
            raise ValueError(f"{name} differs from C56 vLLM")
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


def exercise(native, case, capture):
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
        now.ns = 230
        first = scheduler.get_num_new_matched_tokens(offer, 0)
        now.ns = 270
        second = scheduler.get_num_new_matched_tokens(offer, 0)
        now.ns = 450
        if case == "cap-fallback":
            service.ns = 5
            for _ in range(16):
                client.executor.step()
        if client.executor.queue:
            service.ns = 100
            client.executor.step()
        now.ns = 700
        final = scheduler.get_num_new_matched_tokens(offer, 0)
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
    return line, {"initialMatch": first, "finalMatch": final, "rpcs": len(sent), "breaker": breaker}


def qualify(source, packet, lean):
    manifest = json.loads((packet / "capture-manifest.json").read_bytes())
    if manifest.get("lookupService") is not True:
        raise ValueError("expected a C56 packet with lookup service observation")
    verify_loader(packet, source, False, False, False, store_pressure=bool(manifest.get("storePressure")), lookup_service=True)
    stock = native_methods(source)
    observed = native_methods(source, packet / "prefill-overlay")
    cases, lines = {}, []

    def timing(marker):
        return json.loads(marker.removeprefix(shadow.MARKER))["timing"].get("storeLookupTiming")

    for name in CASES:
        _, baseline = exercise(stock, name, False)
        silent, disabled = exercise(observed, name, False)
        line, enabled = exercise(observed, name, True)
        if baseline != enabled or baseline != disabled or timing(silent) is not None:
            raise ValueError(f"lookup observation changed C56 behavior in {name}")
        lines.append(line)
        cases[name] = {**enabled, "timing": timing(line)}
    expected = {"prefetched-pending": ("prefetch", 120, 450, 550, 700, 230, 270, 2),
                "prefetched-ready": ("prefetch", 120, 130, 150, 230, None, None, 0),
                "cap-fallback": ("admission", 230, 530, 630, 700, 230, 270, 2),
                "signature-changed": ("admission", 230, 450, 550, 700, 230, 270, 2)}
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
    payload = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "requireStageTiming": True, "offers": rows}
    verdict = check(lean, payload, "accepted", command="check-prefill-reuse-shadow")
    pipeline = verdict["details"]["timingByReuse"]["cacheHit"]["storeLookupPipeline"]
    if (pipeline["prefetchedLookups"], pipeline["admissionLookups"], pipeline["observedPendingLookups"],
            pipeline["pendingPolls"], pipeline["executorQueueAfterFirstPendingP90Ns"]) != (2, 2, 3, 6, 300):
        raise ValueError(f"Lean did not reproduce the native lookup timing breakdown: {pipeline}")
    negatives = {}
    for name, field, value in (("beforeConsideration", "firstNs", 180), ("afterConsume", "lastNs", 750), ("noPolls", "polls", 0)):
        corrupted = deepcopy(payload)
        timed = next(row for row in corrupted["offers"] if row["offerId"] == "prefetched-pending")
        timed["native"]["timing"]["storeLookupTiming"]["pending"][field] = value
        negatives[name] = check(lean, corrupted, "rejected", command="check-prefill-reuse-shadow")["reason"]
    return {"kind": "kimi-agentx-lookup-service-qualification", "schemaVersion": 1,
            "measurementScope": "pinned C56 Mooncake client, scheduler and wire codec with scripted clocks and replies",
            "engineRevision": AGENTX_REVISION, "windowPlanSha256": manifest["windowPlanSha256"],
            "matchedNativeOutcomes": True, "cases": cases, "negativeControls": negatives, "leanVerdict": verdict}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "packet", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.packet, args.lean)))
