"""Exercise pinned Kimi Mooncake lookup branches using local store and transport fixtures."""

import argparse
import ast
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
import dataclasses
import functools
from hashlib import sha256
import json
import logging
from pathlib import Path
import time
from types import SimpleNamespace

from .stage_kimi_first_decode import REVISION
from .stage_kimi_mooncake_provenance import SOURCE, STORE_PATH
from . import vllm_prefill_reuse_shadow


def load_native(source: Path, overlay: Path | None = None) -> dict:
    nodes = {}
    constants = []
    for name, digest in SOURCE.items():
        raw = (source / STORE_PATH / name).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"{name} differs from Kimi vLLM {REVISION}")
        if overlay is not None and name != "protocol.py":
            raw = (overlay / STORE_PATH / name).read_bytes()
        body = ast.parse(raw).body
        nodes.update({node.name: node for node in body
                      if isinstance(node, (ast.ClassDef, ast.FunctionDef))})
        if name == "protocol.py":
            constants = [node for node in body if isinstance(node, ast.AnnAssign)
                         and isinstance(node.target, ast.Name)
                         and node.target.id in {"LOOKUP_MSG", "TAIL_KEY_BOUNDARY_ENTRY_SIZE", "OLDER_TAIL_FLAG"}]
    for cls, members in {
        "MooncakeStoreWorker": {"lookup", "_finish_lookup", "_older_tail_boundaries", "_k31_hier_ranges",
                                "_k31_hier_exists", "_k31_hier_tail_round", "_k31_hier_lookup"},
        "LookupKeyClient": {"_LookupExpired", "lookup", "_lookup", "prefetch", "peek", "discard"},
        "MooncakeStoreScheduler": {"get_num_new_matched_tokens", "start_lookup_prefetch",
                                   "k31_ensure_lookup", "peek_external_hit"},
    }.items():
        nodes[cls].body = [node for node in nodes[cls].body if getattr(node, "name", None) in members]
    server_init = next(node for node in nodes["LookupKeyServer"].body if getattr(node, "name", None) == "__init__")
    request_handler = next(node for node in server_init.body if getattr(node, "name", None) == "process_request")
    request_handler.args.args = [ast.arg(arg="self")]
    ast.fix_missing_locations(request_handler)
    names = ("TailKeyBoundary", "MooncakeLookupResult", "BlobBlockHashes", "encode_lookup_response", "decode_lookup_response",
             "_K31ProbeError", "LookupState", "_lookup_signature", "MooncakeStoreWorker", "LookupKeyClient",
             "MooncakeStoreScheduler")
    native = {"__name__": __name__, "dataclass": dataclasses.dataclass, "field": dataclasses.field,
              "dataclasses": dataclasses, "functools": functools, "Sequence": Sequence, "BlockHash": bytes,
              "time": time, "Future": Future, "logger": logging.getLogger(__name__), "LoadSpec": SimpleNamespace,
              "prefill_shadow": vllm_prefill_reuse_shadow,
              "_K31_LOOKUP_HIER": True, "_K31_LOOKUP_HIER_SHADOW": 0, "_K31_TAIL_STORE": False,
              "_k31_draft_swa_reach": lambda spec: None, "_k31_store_bypass": lambda: False,
              "_k31_skip_lookup": lambda request: False,
              "PoolKey": SimpleNamespace(build_key_string=lambda prefix, value: f"{prefix}:{value}")}
    ast_nodes = (ast.parse("from __future__ import annotations").body + constants
                 + [nodes[name] for name in names] + [request_handler])
    exec(compile(ast.Module(body=ast_nodes, type_ignores=[]), str(source), "exec"), native)
    return native


def client_and_scheduler(native):
    client = native["LookupKeyClient"]()
    client._lookups = {}
    client._lookup_timeout_s = 5
    client.discard = lambda req_id: client._lookups.pop(req_id)
    client.circuit_breaker = SimpleNamespace(allow=lambda: True, record_success=lambda: None,
                                            record_failure=lambda: None)
    scheduler = native["MooncakeStoreScheduler"]()
    scheduler.enable_lookup = True
    scheduler._lookup_align = lambda: 16
    scheduler.lookup_async = False
    scheduler.load_async = False
    scheduler.load_specs = {}
    scheduler.client = client
    return client, scheduler


def audit(source: Path) -> dict:
    native = load_native(source)
    result, encode = native["MooncakeLookupResult"], native["encode_lookup_response"]
    hashes = [b"block-a", b"block-b"]
    requests = []

    def exists(keys):
        requests.append(keys)
        return [0] * len(keys)

    def store_error(keys):
        requests.append(keys)
        raise ConnectionError("scripted store outage")

    def hierarchical_error(plan, tokens, aligned, prompt, probe, stats):
        try:
            probe(["hierarchical-key"])
        except ConnectionError as error:
            raise native["_K31ProbeError"]() from error
        raise AssertionError("expected scripted hierarchical lookup failure")

    store = native["MooncakeStoreWorker"]()
    store._capacity_only = False
    store._k31_hier = False
    store.coord = SimpleNamespace(align_lookup_length=lambda length: length, enable_partial_hash_hits=True)
    store._kv_cache_groups = [SimpleNamespace(kv_cache_spec=SimpleNamespace(prefix_cacheable=True, block_size=16))]
    store.token_dbs = [SimpleNamespace(chunk_size=16)]
    store.hash_block_size = 16
    store._lookup_key_prefixes = [["worker-0"]]
    store._selective_lease = None
    store.store = SimpleNamespace(batch_is_exist=exists)
    store._finish_lookup = lambda tokens, aligned, prompt, present, tails, op: result(16 if present else 0)
    store._record_kv_connector_operation = lambda *args, **kwargs: None
    miss = encode(store.lookup(32, hashes))
    store.store.batch_is_exist = lambda keys: [1] * len(keys)
    hit = encode(store.lookup(32, hashes))
    store.store.batch_is_exist = store_error
    store_failure = encode(store.lookup(32, hashes))
    store._k31_hier = True
    store._k31_hier_plan = lambda: {"enabled": True}
    store._k31_hier_stats_obj = lambda: SimpleNamespace(add=lambda **kwargs: None)
    store._k31_hier_exists = hierarchical_error
    hierarchy_failure = encode(store.lookup(32, hashes))

    client, scheduler = client_and_scheduler(native)
    offer = SimpleNamespace(request_id="fixture", num_tokens=32, block_hashes=hashes)
    timed_out = []

    def timeout(frames, deadline):
        timed_out.append(frames[0])
        raise TimeoutError("scripted lookup transport timeout")

    with ThreadPoolExecutor(max_workers=1) as client.executor:
        client._request = lambda frames, deadline: miss
        miss_delta = scheduler.get_num_new_matched_tokens(offer, 0)
        client._request = lambda frames, deadline: hit
        covered_hit = scheduler.get_num_new_matched_tokens(offer, 16)
        positive_delta = scheduler.get_num_new_matched_tokens(offer, 0)
        client._request = timeout
        client_failure = encode(client.lookup(offer.request_id, 32, hashes))
        client.circuit_breaker.allow = lambda: False
        breaker_open = encode(client.lookup(offer.request_id, 32, hashes))
        scheduler.enable_lookup = False
        skipped = scheduler.get_num_new_matched_tokens(offer, 0)

    responses = {"queriedMiss": miss.hex(), "storeException": store_failure.hex(),
                 "hierarchicalProbeException": hierarchy_failure.hex(), "transportTimeout": client_failure.hex(),
                 "openCircuitBreaker": breaker_open.hex()}
    deltas = {"queriedMiss": list(miss_delta), "hitCoveredByLocalPrefix": list(covered_hit),
              "lookupDisabled": list(skipped)}
    if (list(map(len, requests)) != [2, 2, 1] or timed_out != [native["LOOKUP_MSG"]]
            or len(set(responses.values())) != 1 or positive_delta != (16, False)
            or miss != b"\0" * 4 or native["decode_lookup_response"](hit).hit_length != 16
            or any(delta != [0, False] for delta in deltas.values())):
        raise ValueError("Pinned Mooncake lookup ambiguity controls did not reproduce")
    return {"scope": "native Python methods with scripted store, transport and prefix matching",
            "engineRevision": REVISION, "sourceSha256": SOURCE, "zeroResultEncodingHex": responses,
            "positiveControlEncodingHex": hit.hex(), "positiveControlDelta": list(positive_delta),
            "schedulerDeltas": deltas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.source), indent=2) + "\n")


if __name__ == "__main__":
    main()
