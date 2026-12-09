"""Read the scheduler's actual per-request cache statistics on the prefill role."""

import json
import logging
import os


SCOPE = os.environ.get("DYNO_LEAN_PREFILL_REUSE_SCOPE")
MARKER = "DYNO_LEAN_PREFILL_NATIVE "
LOGGER = logging.getLogger("vllm.dyno_lean.prefill_shadow")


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
        LOGGER.info("%s%s", MARKER, json.dumps({
            "schemaVersion": 1, "requestId": external, "attemptId": entry.req_id, "scope": SCOPE,
            "engineDpRank": scheduler.parallel_config.data_parallel_index, "promptTokens": stats.num_prompt_tokens,
            "localCachedTokens": stats.num_local_cached_tokens, "externalCachedTokens": stats.num_external_cached_tokens,
        }, separators=(",", ":")))
