"""Read the scheduler's actual per-request cache statistics on the prefill role."""

import json
import logging
import os


SCOPE = os.environ.get("DYNO_LEAN_PREFILL_REUSE_SCOPE")
CAPTURE_STORE = bool(SCOPE) and os.environ.get("DYNO_LEAN_MOONCAKE_PROVENANCE") == "1"
MARKER = "DYNO_LEAN_PREFILL_NATIVE "
LOGGER = logging.getLogger("vllm.dyno_lean.prefill_shadow")
LOOKUP_EXTENSION = b"dyno-lean-lookup-provenance-v1"
REPLY_MAGIC = b"\x00DLP\x01"
OUTCOMES = ("unavailable", "checked_miss", "checked_hit", "lease_lost")


class StoreProbe:
    """Record whether every existence probe returned one binary result per key."""

    def __init__(self):
        self.queried = False
        self.complete = True

    def bind(self, exists):
        def observe(keys):
            values = exists(keys)
            if keys:
                self.queried = True
                self.complete &= (isinstance(values, (list, tuple)) and len(values) == len(keys)
                                  and all(type(value) is int and value in (0, 1) for value in values))
            return values

        return observe

    def finish(self, hit, before_lease):
        if self.queried and self.complete:
            if hit.hit_length > 0:
                hit.dyno_lean_lookup = "checked_hit"
            elif before_lease > 0:
                hit.dyno_lean_lookup = "lease_lost"
            else:
                hit.dyno_lean_lookup = "checked_miss"


def encode_lookup_reply(payload, hit):
    return REPLY_MAGIC + bytes([OUTCOMES.index(hit.dyno_lean_lookup or "unavailable")]) + payload


def decode_lookup_reply(payload, decode):
    header = len(REPLY_MAGIC) + 1
    if len(payload) >= header + 4 and (len(payload) - header - 4) % 8 == 0 and payload.startswith(REPLY_MAGIC):
        hit = decode(payload[header:])
        code = payload[header - 1]
        if code < len(OUTCOMES):
            hit.dyno_lean_lookup = OUTCOMES[code]
        return hit
    return decode(payload)


def remember_store_lookup(request, result=None):
    if not getattr(request, "dyno_lean_prefill_external", None):
        return
    if result is None:
        request.dyno_lean_store_lookup = {"outcome": "skipped", "hitTokens": 0}
    else:
        request.dyno_lean_store_lookup = {
            "outcome": result.dyno_lean_lookup or "unavailable", "hitTokens": result.hit_length,
        }


def remember(request, engine_input):
    if engine_input.external_req_id and not engine_input.resumable:
        request.dyno_lean_prefill_external = engine_input.external_req_id


def record(scheduler, output):
    for entry in output.scheduled_new_reqs:
        request = scheduler.requests.get(entry.req_id)
        external = getattr(request, "dyno_lean_prefill_external", None)
        if not external or request.num_preemptions:
            continue
        # One first admission per native request. An absent or default stats object
        # supplies no evidence, even when the worker's wire counter defaults to zero.
        request.dyno_lean_prefill_external = None
        stats = request.prefill_stats
        if not stats or stats.num_prompt_tokens != request.num_prompt_tokens or stats.num_prompt_tokens == 0:
            continue
        evidence = {
            "schemaVersion": 1, "requestId": external, "attemptId": entry.req_id, "scope": SCOPE,
            "engineDpRank": scheduler.parallel_config.data_parallel_index, "promptTokens": stats.num_prompt_tokens,
            "localCachedTokens": stats.num_local_cached_tokens, "externalCachedTokens": stats.num_external_cached_tokens,
        }
        if lookup := getattr(request, "dyno_lean_store_lookup", None):
            evidence["storeLookup"] = lookup
        LOGGER.info("%s%s", MARKER, json.dumps(evidence, separators=(",", ":")))
