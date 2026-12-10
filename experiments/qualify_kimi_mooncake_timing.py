"""Check that Kimi's pinned Mooncake client attributes only the lookup it used."""

import argparse
from collections import deque
from concurrent.futures import Future
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from types import SimpleNamespace
from unittest.mock import patch

from . import vllm_prefill_reuse_shadow as shadow
from .audit_kimi_mooncake_lookup import client_and_scheduler, load_native
from .check_prefill_reuse_shadow import ROUTER_MARKER, join
from .stage_kimi_prefill_reuse import stage


class SteppedExecutor:
    def __init__(self):
        self.queued = deque()

    def submit(self, operation, *args):
        future = Future()
        self.queued.append((future, operation, args))
        return future

    def step(self):
        future, operation, args = self.queued.popleft()
        if future.set_running_or_notify_cancel():
            future.set_result(operation(*args))


def exercise(native, case, capture):
    executor = SteppedExecutor()
    clock = SimpleNamespace(now=100)
    native["time"] = SimpleNamespace(monotonic=lambda: clock.now / 1_000_000_000)
    client, scheduler = client_and_scheduler(native)
    del client.discard  # Exercise the class's native cancellation method.
    client.executor = executor
    client._prefetch_slots = BoundedSemaphore(2)
    client._lookup_ttl_s = 2
    if case == "queued-timeout":
        client._lookup_timeout_s = 100 / 1_000_000_000
    scheduler.lookup_async = True
    scheduler.load_async = True
    scheduler.parallel_config = SimpleNamespace(data_parallel_index=0)
    clock_duration = 100
    sent = []
    log = []
    engine_input = SimpleNamespace(external_req_id=case, resumable=False)

    def request():
        return SimpleNamespace(request_id=f"attempt-{case}", num_tokens=32, num_prompt_tokens=32,
                               block_hashes=[b"a" * 4, b"b" * 4], skip_reading_external_kv=False,
                               num_preemptions=0)

    def transport(frames, _deadline):
        sent.append(frames[3].hex())
        clock.now += clock_duration
        result = native["MooncakeLookupResult"](8 if case == "replacement" and len(sent) == 1 else 16)
        return native["encode_lookup_response"](result)

    client._request = transport
    offer = request()
    with (patch.object(shadow, "SCOPE", "fixture-prefill"), patch.object(shadow, "CAPTURE_STORE", False),
          patch.object(shadow, "CAPTURE_TIMING", capture),
          patch.object(shadow, "monotonic_ns", side_effect=lambda: clock.now),
          patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, body: log.append(marker + body))):
        shadow.remember(offer, engine_input)
        if case != "scan-prefetch":
            clock.now = 120
            scheduler.start_lookup_prefetch(offer)
        if case == "ready-prefetch":
            clock.now = 130
            executor.step()
        clock.now = 250
        shadow.enqueued(offer)
        if case == "scan-prefetch":
            clock.now = 270
            assert scheduler.k31_ensure_lookup(offer)
        old_peek = None
        if case == "replacement":
            clock_duration = 20
            clock.now = 270
            executor.step()
            clock.now = 295
            old_peek = scheduler.peek_external_hit(offer)
            offer.block_hashes = [b"c" * 4, b"d" * 4]
            clock_duration = 100
        clock.now = 300
        shadow.considered(offer)
        clock.now = 340
        first = scheduler.get_num_new_matched_tokens(offer, 0)
        clock.now = 450
        if case != "ready-prefetch":
            executor.step()
        if case == "different-request-object":
            clock.now = 560
            offer = request()
            shadow.remember(offer, engine_input)
            clock.now = 570
            shadow.enqueued(offer)
            clock.now = 580
            shadow.considered(offer)
        clock.now = 600
        peek = scheduler.peek_external_hit(offer) if case != "replacement" else None
        clock.now = 900
        final = scheduler.get_num_new_matched_tokens(offer, 0)
        clock.now = 930
        repeated = scheduler.get_num_new_matched_tokens(offer, 0)
        clock.now = 1000
        shadow.scheduled(offer)
        offer.prefill_stats = SimpleNamespace(num_prompt_tokens=32, num_local_cached_tokens=0,
                                              num_external_cached_tokens=final[0])
        scheduler.requests = {offer.request_id: offer}
        shadow.record(scheduler, SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id=offer.request_id)]))
    record, = log
    token_delta = (0, False) if case == "queued-timeout" else (16, True)
    expected_first = token_delta if case in {"queued-timeout", "ready-prefetch"} else (None, False)
    if first != expected_first or final != token_delta or repeated != token_delta:
        raise ValueError(f"{case} did not exercise the intended paths in the pinned client")
    return record, {"firstLookup": first, "oldPeek": old_peek, "peek": peek,
                    "lastLookup": final, "sent": sent}


def qualify(source, checker):
    cases = {
        "prefetched-hit": (120, 450, 550, 600, 900),
        "ready-prefetch": (120, 130, 230, 340, 340),
        "scan-prefetch": (270, 450, 550, 600, 900),
        "replacement": (340, 450, 550, 900, 900),
        "queued-timeout": None,
        "different-request-object": None,
    }
    keys = ("submittedNs", "startedNs", "returnedNs", "observedNs", "consumedNs")
    with TemporaryDirectory(prefix="kimi-mooncake-timing-") as folder:
        root = Path(folder)
        stock = load_native(source)
        manifest = stage(source, root / "timed", stage_timing=True)
        candidate = load_native(source, root / "timed")
        rows, observations = [], {}
        frontend = {case: {"request_id": case, "input_tokens": 32, "worker": {
            "prefill_worker_id": 101, "prefill_dp_rank": 0}} for case in cases}
        routes = "\n".join(ROUTER_MARKER + json.dumps({
            "schemaVersion": 1, "requestId": case, "workerId": 101, "dpRank": 0, "promptTokens": 32,
            "evidence": {"stage": "route", "routerSelectedTokens": 0, "routerBestTokens": 0},
        }) for case in cases).encode()

        for name, expected in cases.items():
            _, baseline = exercise(stock, name, False)
            _, off = exercise(candidate, name, False)
            log, on = exercise(candidate, name, True)
            timing = json.loads(log.removeprefix(shadow.MARKER))["timing"].get("storeLookupTiming")
            if on != baseline or off != baseline or timing != (dict(zip(keys, expected)) if expected else None):
                raise ValueError(f"{name} changed behavior or attributed the wrong lookup: {timing}")
            if name == "replacement" and (on["oldPeek"] != 8 or len(on["sent"]) != 2):
                raise ValueError("the replacement case did not discard a previously seen result")
            if name == "queued-timeout" and on["sent"]:
                raise ValueError("the timed-out queued request unexpectedly reached the transport")
            observations[name] = {"outcomes": on, "storeLookupTiming": timing}
            rows.append(log)

        joined, matched = join(frontend, routes, ["\n".join(rows).encode()], {("fixture-prefill", 0): (101, 0)})
        artifact = root / "joined.json"

        def check(offers):
            artifact.write_text(json.dumps({"schemaVersion": 1, "kind": "prefill-reuse-shadow",
                                            "requireStageTiming": True, "offers": offers}))
            proc = subprocess.run([str(checker), "check-prefill-reuse-shadow", str(artifact)],
                                  capture_output=True, text=True, timeout=30)
            return json.loads(proc.stdout)

        checked = check(joined)
        details = checked["details"]
        if (matched != len(cases) or checked["reason"] != "prefill_stage_timing_checked"
                or details["timingByReuse"]["cacheHit"].get("storeLookupPipeline") != {
                    "timedLookups": 4, "returnedByFirstConsideration": 1,
                    "returnAfterFirstConsiderationP90Ns": 250,
                    "executorQueueP90Ns": 330, "clientOperationP90Ns": 100,
                    "returnToFirstObservedP90Ns": 350, "firstObservedToConsumeP90Ns": 300,
                } or "storeLookupPipeline" in details["timingByReuse"]["unconfirmedZero"]):
            raise ValueError("Lean did not reproduce the joined executor and scheduler timing")
        wrong_order = deepcopy(joined)
        wrong_order[0]["native"]["timing"]["storeLookupTiming"]["observedNs"] = 520
        wrong_window = deepcopy(joined)
        wrong_window[0]["native"]["timing"]["storeLookupTiming"]["consumedNs"] = 1100
        controls = {"observationBeforeReturn": check(wrong_order)["reason"],
                    "consumeAfterFirstSchedule": check(wrong_window)["reason"]}
        if any(reason != "invalid_prefill_reuse_shadow_evidence" for reason in controls.values()):
            raise ValueError(f"Lean accepted malformed lookup timing: {controls}")
    return {"kind": "kimi-k31-mooncake-timing-fixture", "schemaVersion": 1,
            "scope": "pinned Mooncake scheduler and client with scripted clock, executor and transport",
            "overlayManifest": manifest, "matchedNativeOutcomes": True, "cases": observations,
            "controls": controls, "leanVerdict": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(qualify(args.source, args.checker.resolve()), indent=2) + "\n")


if __name__ == "__main__":
    main()
