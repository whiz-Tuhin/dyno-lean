"""Compare cache lookup provenance on and off using the pinned native methods."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from .audit_kimi_mooncake_lookup import client_and_scheduler, load_native
from .check_prefill_reuse_shadow import ROUTER_MARKER, join
from .stage_kimi_prefill_reuse import stage
from . import vllm_prefill_reuse_shadow as shadow


CASES = {
    "linear-miss": ("checked_miss", 0, 0),
    "hierarchical-miss": ("checked_miss", 0, 0),
    "hierarchical-hit": ("checked_hit", 16, 16),
    "store-exception": ("unavailable", 0, 0),
    "hierarchical-exception": ("unavailable", 0, 0),
    "hierarchical-signed-status": ("unavailable", 0, 0),
    "truncated-status-vector": ("unavailable", 0, 0),
    "incomplete-prompt-hashes": ("unavailable", 0, 0),
    "lease-lost": ("lease_lost", 0, 0),
    "transport-timeout": ("unavailable", 0, 0),
    "open-breaker": ("unavailable", 0, 0),
    "lookup-disabled": ("skipped", 0, 0),
    "hit-covered-by-local": ("checked_hit", 16, 0),
    "legacy-server": ("unavailable", 16, 16),
    "legacy-server-miss": ("unavailable", 0, 0),
}


class Frame(bytes):
    @property
    def buffer(self):
        return memoryview(self)


def exercise(scheduler_native, worker_native, case, capture):
    client, scheduler = client_and_scheduler(scheduler_native)
    result = worker_native["MooncakeLookupResult"]
    boundary = worker_native["TailKeyBoundary"]
    store = worker_native["MooncakeStoreWorker"]()
    store._capacity_only = False
    store._k31_hier = case.startswith("hierarchical")
    store._k31_hier_plan = lambda: {"fa": [0], "mamba": [1], "swa": [], "sentinel": 1}
    store._k31_hier_stats_obj = lambda: SimpleNamespace(add=lambda **kw: None, maybe_log=lambda: None)
    store.coord = SimpleNamespace(align_lookup_length=lambda n: n, enable_partial_hash_hits=True)
    store._kv_cache_groups = [SimpleNamespace(kv_cache_spec=SimpleNamespace(
        prefix_cacheable=True, block_size=32)) for _ in range(2)]
    store.token_dbs = [SimpleNamespace(chunk_size=32) for _ in range(2)]
    store.hash_block_size = 16
    store._lookup_key_prefixes = [["attention"], ["mamba"]]
    store._selective_lease = None
    store._keep_loaded_tail = False
    store._record_kv_connector_operation = lambda *args, **kw: None
    hashes = [b"block-a"] if case == "incomplete-prompt-hashes" else [b"block-a", b"block-b"]
    store_batches = []
    wire = []

    def longest_hit(_tokens, _aligned, _hashes, present):
        shared = all((group, hashes[0]) in present for group in range(2))
        hit = result(16, (boundary(0, 16), boundary(1, 16))) if shared else result(0)
        return hit, ([shared], [shared])

    def exists(keys):
        store_batches.append(tuple(keys))
        if case in {"store-exception", "hierarchical-exception"}:
            raise ConnectionError("scripted store failure")
        if case == "truncated-status-vector":
            return []
        if case == "hierarchical-signed-status":
            return [-7] * len(keys)
        value = int(case in {"hierarchical-hit", "hit-covered-by-local", "lease-lost", "legacy-server"})
        return [value] * len(keys)

    def request(frames, _deadline):
        wire.append({"frames": len(frames)})
        if case == "transport-timeout":
            raise TimeoutError("scripted transport timeout")
        server = SimpleNamespace(running=True, store_worker=store)

        def respond(payload):
            wire[-1]["reply"] = payload
            server.running = False

        server.socket = SimpleNamespace(recv_multipart=lambda **_: [Frame(frame) for frame in frames],
                                        send=respond)
        worker_native["process_request"](server)
        return wire[-1]["reply"]

    store._longest_hit = longest_hit
    store.store = SimpleNamespace(batch_is_exist=exists)
    if case == "lease-lost":
        store._selective_lease = SimpleNamespace(probe=exists, lease_hit=lambda *args, **kw: result(0))
    client._request = request
    client.circuit_breaker.allow = lambda: case != "open-breaker"
    scheduler.enable_lookup = case != "lookup-disabled"
    local = 16 if case == "hit-covered-by-local" else 0
    offer = SimpleNamespace(request_id=case, num_tokens=32, block_hashes=hashes, num_preemptions=0,
                            num_prompt_tokens=32, dyno_lean_prefill_external=case)
    scheduler.requests = {case: offer}
    scheduler.parallel_config = SimpleNamespace(data_parallel_index=0)
    native_log = []
    with patch.object(shadow, "CAPTURE_STORE", capture), patch.object(shadow, "SCOPE", "fixture-prefill"):
        with ThreadPoolExecutor(max_workers=1) as client.executor:
            delta = scheduler.get_num_new_matched_tokens(offer, local)
        offer.prefill_stats = SimpleNamespace(num_prompt_tokens=32, num_local_cached_tokens=local,
                                              num_external_cached_tokens=delta[0])
        with patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, body: native_log.append(marker + body)):
            shadow.record(scheduler, SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id=case)]))
    reply = wire[0].get("reply") if wire else None
    extended = bool(reply and reply.startswith(shadow.REPLY_MAGIC))
    if capture and not case.startswith("legacy-server") and reply is not None and not extended:
        raise ValueError(f"{case} did not receive a provenance header")
    legacy_reply = reply[len(shadow.REPLY_MAGIC) + 1:] if extended else reply
    plan = scheduler.load_specs.get(case)
    serving = {"newExternal": delta[0], "asyncLoad": delta[1],
               "loadBoundaries": [(b.group_id, b.num_tokens) for b in plan.tail_key_boundaries] if plan else [],
               "baseReply": legacy_reply.hex() if legacy_reply else None}
    lookup = getattr(offer, "dyno_lean_store_lookup", None)
    return serving, lookup, native_log, store_batches, [entry["frames"] for entry in wire]


def qualify(source: Path, checker: Path) -> dict:
    observations = {}
    cases = {}
    native = load_native(source)
    with TemporaryDirectory(prefix="kimimooncake-provenance-") as temp:
        root = Path(temp)
        manifest = stage(source, root / "overlay")
        candidate = load_native(source, root / "overlay")
        for case, (outcome, hit_tokens, delta) in CASES.items():
            stock, _, _, stock_batches, stock_frames = exercise(native, native, case, False)
            server = native if case.startswith("legacy-server") else candidate
            result, evidence, log, batches, frames = exercise(candidate, server, case, True)
            if (result != stock or result["newExternal"] != delta or batches != stock_batches
                    or any(frame != 4 for frame in stock_frames) or any(frame != 5 for frame in frames)
                    or evidence != {"outcome": outcome, "hitTokens": hit_tokens} or len(log) != 1):
                raise ValueError(f"{case} failed the matched native lookup controls")
            cases[case] = {"outcome": evidence, "servingMatched": result, "lookupBatches": len(batches)}
            observations[case] = log[0]

        stock, _, _, _, _ = exercise(native, native, "hierarchical-hit", False)
        legacy, _, _, _, frames = exercise(native, candidate, "hierarchical-hit", False)
        off, evidence_off, _, _, off_frames = exercise(candidate, candidate, "hierarchical-hit", False)
        if legacy != stock or off != stock or evidence_off is not None or frames != [4] or off_frames != [4]:
            raise ValueError("disabled or legacy lookup changed the native serving result")

        frontend = {
            case: {"request_id": case, "input_tokens": 32,
                   "worker": {"prefill_worker_id": 101, "prefill_dp_rank": 0}} for case in cases
        }
        routes = "\n".join(ROUTER_MARKER + json.dumps({
            "schemaVersion": 1, "requestId": case, "workerId": 101, "dpRank": 0, "promptTokens": 32,
            "evidence": {"stage": "route", "routerSelectedTokens": 0, "routerBestTokens": 0},
        }) for case in cases).encode()
        joined, joined_count = join(frontend, routes, ["\n".join(observations.values()).encode()],
                                    {("fixture-prefill", 0): (101, 0)})
        artifact = root / "native-evidence.json"
        artifact.write_text(json.dumps({"schemaVersion": 1, "kind": "prefill-reuse-shadow", "offers": joined}))
        completed = subprocess.run([str(checker), "check-prefill-reuse-shadow", str(artifact)],
                                   check=True, capture_output=True, text=True, timeout=30)
        verdict = json.loads(completed.stdout)
        counts = verdict["details"]
        if (verdict["status"] != "accepted" or joined_count != len(cases)
                or counts["routerZerosWithNativeZeroAndCheckedStoreMiss"] != 2
                or counts["routerZerosWithNativeZeroWithoutCheckedStoreMiss"] != 10
                or counts["routerZerosWithCheckedStoreHit"] != 2):
            raise ValueError("Lean did not distinguish checked misses from other zero outcomes")
        joined[0]["native"]["storeLookup"]["hitTokens"] = 16
        artifact.write_text(json.dumps({"schemaVersion": 1, "kind": "prefill-reuse-shadow", "offers": joined}))
        invalid = subprocess.run([str(checker), "check-prefill-reuse-shadow", str(artifact)],
                                 capture_output=True, text=True, timeout=30)
        if json.loads(invalid.stdout)["reason"] != "invalid_prefill_reuse_shadow_evidence":
            raise ValueError("Lean accepted a checked miss with a nonzero store hit")
    return {"kind": "kimi-mooncake-provenance-fixture", "schemaVersion": 1,
            "scope": "pinned Python client, server, lookup and scheduler methods with scripted backend and transport",
            "overlayManifest": manifest, "matchedCases": cases, "legacyClientPreserved": True,
            "disabledOverlayPreserved": True, "inconsistentMissRejected": True, "leanVerdict": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(qualify(args.source, args.checker.resolve()), indent=2) + "\n")


if __name__ == "__main__":
    main()
