"""Opt-in SGLang recorder for a bounded Ergo prefill diagnostic."""

import json
import logging
import os
from pathlib import Path
from time import monotonic_ns


MARKER = "DYNO_LEAN_ERGO_PREFILL "
DISPATCH_MARKER = "DYNO_LEAN_ERGO_DISPATCH "
LOGGER = logging.getLogger(__name__)


class PrefillTrace:
    def __init__(self, config):
        self.scope = config["scope"]
        self.salt = config["cacheSalt"]
        self.remaining = config["maxRecords"]
        if (not isinstance(self.scope, str) or not self.scope
                or not isinstance(self.salt, str) or not self.salt
                or type(self.remaining) is not int or not 1 <= self.remaining <= 64):
            raise ValueError("Ergo trace requires a scope, a dedicated cache salt and 1–64 records")
        self.dispatch_remaining = self.remaining

    def dispatched(self, cache_salt, request_id, engine_request_id, worker_id, dp_rank):
        if self.dispatch_remaining and cache_salt == self.salt:
            self.dispatch_remaining -= 1
            LOGGER.info("%s%s", DISPATCH_MARKER, json.dumps({
                "schemaVersion": 1, "scope": self.scope, "frontendRequestId": request_id,
                "engineRequestId": engine_request_id, "workerId": worker_id, "dpRank": dp_rank,
            }, separators=(",", ":")))

    def needs(self, req):
        return bool(self.remaining and req.cache_salt == self.salt and req.extend_batch_idx == 0)

    def matched(self, req, result, input_tokens, prefix_limit):
        if not self.needs(req):
            return
        req._dyno_lean_ergo_match = {
            "matchedNs": monotonic_ns(),
            "inputTokens": input_tokens,
            "prefixLimit": prefix_limit,
            "fullHitTokens": result.full_kv_hit_length,
            "fullDeviceMatchTokens": result.full_device_match_len,
            "devicePrefixTokens": result.device_prefix_len,
            "hostFullHitTokens": result.host_hit_length,
            "windowHostHitTokens": [{"group": name, "tokens": tokens}
                                    for name, tokens in sorted(result.window_host_hit_lengths.items())],
        }

    def prepared(self, req, parallel, seq_len, prefix_len):
        if (not self.remaining or req.cache_salt != self.salt or req.extend_batch_idx != 1
                or getattr(req, "_dyno_lean_ergo_emitted", False)):
            return
        req._dyno_lean_ergo_emitted = True
        self.remaining -= 1
        record = {
            "schemaVersion": 1,
            "scope": self.scope,
            "engineRequestId": req.rid,
            "worldRank": parallel.world_rank,
            "replicaRank": parallel.dp_rank,
            "attentionDpRank": parallel.attn_dp_rank,
            "beforeLoad": getattr(req, "_dyno_lean_ergo_match", None),
            "firstPrepared": {
                "preparedNs": monotonic_ns(),
                "prefixTokens": prefix_len,
                "sequenceTokens": seq_len,
                "scheduledExtendTokens": req.extend_len,
                "residentDeviceTokens": req.cached_tokens_device,
                "loadedHostTokens": req.cached_tokens_host,
                "loadedStorageTokens": req.cached_tokens_storage,
                "breakdownComputed": req._cache_breakdown_computed,
            },
        }
        LOGGER.info("%s%s", MARKER, json.dumps(record, separators=(",", ":")))


def configure():
    config = os.environ.get("DYNO_LEAN_ERGO_PREFILL_TRACE")
    return PrefillTrace(json.loads(Path(config).read_text())) if config else None


TRACE = configure()
