"""Read the scheduler's actual per-request cache statistics on the prefill role."""

from functools import cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from socket import gethostname
from time import monotonic_ns


SCOPE = os.environ.get("DYNO_LEAN_PREFILL_REUSE_SCOPE")
CAPTURE_STORE = bool(SCOPE) and os.environ.get("DYNO_LEAN_MOONCAKE_PROVENANCE") == "1"
CAPTURE_TIMING = bool(SCOPE) and os.environ.get("DYNO_LEAN_PREFILL_STAGE_TIMING") == "1"
CAPTURE_QUEUE_GATES = CAPTURE_TIMING and os.environ.get("DYNO_LEAN_PREFILL_QUEUE_GATES") == "1"
CAPTURE_STORE_LOADS = CAPTURE_TIMING and os.environ.get("DYNO_LEAN_PREFILL_STORE_LOAD_TIMING") == "1"
MARKER = "DYNO_LEAN_PREFILL_NATIVE "
STORE_LOAD_MARKER = "DYNO_LEAN_PREFILL_STORE_LOAD "
STORE_REPORT_MARKER = "DYNO_LEAN_PREFILL_STORE_REPORT "
LOGGER = logging.getLogger("vllm.dyno_lean.prefill_shadow")
LOOKUP_EXTENSION = b"dyno-lean-lookup-provenance-v1"
REPLY_MAGIC = b"\x00DLP\x01"
OUTCOMES = ("unavailable", "checked_miss", "checked_hit", "lease_lost")
MAX_TIMING_SPANS = 64


@cache
def clock_domain():
    # Match the ranked-forward capture's Linux clock identity.
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        namespace = os.readlink("/proc/self/ns/time")
    except OSError:
        return None
    return sha256(f"{gethostname()}\n{boot}\n{namespace}".encode()).hexdigest()


def store_load_submitted(meta, worker, load_spec):
    record = {"schemaVersion": 1, "scope": SCOPE, "attemptId": meta.req_id, "dpRank": worker.dp_rank,
              "ppRank": worker.pp_rank, "pcpRank": worker.pcp_rank, "tpRank": worker.tp_rank,
              "pid": os.getpid(), "clock": clock_domain(), "submittedNs": monotonic_ns(),
              "sameStep": bool(getattr(load_spec, "k31_same_step", False))}
    meta.dyno_lean_store_load = record
    LOGGER.info("%s%s", STORE_LOAD_MARKER, json.dumps({**record, "phase": "submitted"}, separators=(",", ":")))


def store_load_started(meta):
    if capture := getattr(meta, "dyno_lean_store_load", None):
        capture["startedNs"] = monotonic_ns()


def store_load_returned(meta, key_count):
    if capture := getattr(meta, "dyno_lean_store_load", None):
        row = {**capture, "phase": "returned", "returnedNs": monotonic_ns(), "keys": key_count}
        LOGGER.info("%s%s", STORE_LOAD_MARKER, json.dumps(row, separators=(",", ":")))


def store_worker_report(output_index, result):
    if not result.finished_recving:
        return
    row = {"schemaVersion": 1, "scope": SCOPE, "outputIndex": output_index,
           "clock": clock_domain(), "observedNs": monotonic_ns()}
    failed = result.failed_recving or ()
    for attempt in sorted(result.finished_recving):
        payload = {**row, "attemptId": attempt, "failed": attempt in failed}
        LOGGER.info("%s%s", STORE_REPORT_MARKER, json.dumps(payload, separators=(",", ":")))


class PrefillTiming:
    """Track one native request on its scheduler's monotonic clock."""

    def __init__(self):
        self.created_ns = monotonic_ns()
        self.enqueued_ns = None
        self.considered_ns = None
        self.scheduled_ns = None
        self.remote_started_ns = None
        self.store_lookup = None
        self.incomplete = None
        self.spans = []
        self.first_pending_gates = {}

    def add_span(self, kind, start_ns):
        if len(self.spans) == MAX_TIMING_SPANS:
            self.incomplete = "span_limit"
            return
        self.spans.append({"kind": kind, "startNs": start_ns, "endNs": monotonic_ns()})

    def evidence(self):
        if self.incomplete:
            return {"timingOmitted": self.incomplete}
        if self.remote_started_ns is not None:
            return {"timingOmitted": "remote_wait_open"}
        if None in (self.enqueued_ns, self.considered_ns, self.scheduled_ns):
            return {"timingOmitted": "missing_native_boundary"}
        timing = {"createdNs": self.created_ns, "enqueuedNs": self.enqueued_ns,
                  "consideredNs": self.considered_ns, "scheduledNs": self.scheduled_ns,
                  "spans": self.spans}
        if self.store_lookup is not None:
            timing["storeLookupTiming"] = self.store_lookup
        if CAPTURE_QUEUE_GATES:
            timing["pendingGates"] = list(self.first_pending_gates.values())
        if CAPTURE_STORE_LOADS:
            timing["schedulerClock"] = clock_domain()
        return {"timing": timing}


def active_timing(request):
    timing = getattr(request, "dyno_lean_prefill_timing", None)
    return timing if timing is not None and timing.scheduled_ns is None else None


class LookupTiming:
    """Carry one result's timing from the Mooncake executor back to the scheduler."""

    def __init__(self, request_timing):
        self.owner = request_timing
        self.submitted_ns = monotonic_ns()
        self.started_ns = None
        self.returned_ns = None
        self.observed_ns = None
        self.consumed_ns = None
        self.result = None

    def run(self, lookup, *args):
        self.started_ns = monotonic_ns()
        result = lookup(*args)
        self.returned_ns = monotonic_ns()
        self.result = result
        return result


def submit_lookup(executor, lookup, request, *args):
    timing = active_timing(request)
    if timing is None:
        return executor.submit(lookup, *args)
    capture = LookupTiming(timing)
    future = executor.submit(capture.run, lookup, *args)
    future.dyno_lean_lookup_timing = capture
    return future


def lookup_observed(request, future, result, *, consumed):
    timing = active_timing(request)
    if timing is None:
        return
    capture = getattr(future, "dyno_lean_lookup_timing", None)
    if (capture is None or capture.owner is not timing or capture.returned_ns is None
            or capture.result is not result):
        if consumed:
            timing.store_lookup = None
        return
    if capture.observed_ns is None or (consumed and capture.consumed_ns is None):
        now = monotonic_ns()
        if capture.observed_ns is None:
            capture.observed_ns = now
        if consumed:
            capture.consumed_ns = now
    if consumed:
        timing.store_lookup = {
            "submittedNs": capture.submitted_ns, "startedNs": capture.started_ns, "returnedNs": capture.returned_ns,
            "observedNs": capture.observed_ns, "consumedNs": capture.consumed_ns,
        }


def enqueued(request):
    if timing := active_timing(request):
        timing.enqueued_ns = monotonic_ns()


def considered(request):
    if (timing := active_timing(request)) and timing.considered_ns is None:
        timing.considered_ns = monotonic_ns()


def scheduled(request):
    if timing := active_timing(request):
        timing.scheduled_ns = monotonic_ns()


def time_lookup(kind, request, lookup, *args):
    timing = active_timing(request)
    if timing is None:
        return lookup(request, *args)
    start_ns = monotonic_ns()
    try:
        return lookup(request, *args)
    finally:
        timing.add_span(kind, start_ns)


def remote_started(request):
    if timing := active_timing(request):
        if timing.remote_started_ns is not None:
            timing.incomplete = "overlapping_remote_waits"
        timing.remote_started_ns = monotonic_ns()


def remote_reported(request):
    if timing := active_timing(request):
        if timing.remote_started_ns is None:
            timing.incomplete = "remote_wait_missing_start"
        else:
            timing.add_span("remotePending", timing.remote_started_ns)
            timing.remote_started_ns = None


def pending_gate(request, scheduler, remote_status, active_count, token_budget, input_budget,
                 draft_slots, scheduled_loras):
    timing = active_timing(request)
    if (timing is None or timing.remote_started_ns is None or request.status != remote_status
            or request.request_id in scheduler.finished_recving_kv_req_ids):
        return
    active_limit = scheduler.max_num_active_reqs
    stale = bool(request.num_stale_output_tokens and not request.drop_stale_output)
    prior_load = bool(scheduler._k31_ss_fresh and request.request_id in scheduler._k31_ss_fresh)
    lora = bool(scheduler.lora_config and request.lora_request
                and len(scheduled_loras) == scheduler.lora_config.max_loras
                and request.lora_request.lora_int_id not in scheduled_loras)
    if active_count >= active_limit or token_budget <= 0 or input_budget <= draft_slots:
        reason = "no_compute_budget"
    elif stale:
        reason = "undrained_output"
    elif prior_load:
        reason = "prior_load_report_pending"
    elif lora:
        reason = "lora_limit"
    else:
        reason = "initial_gates_clear"
    if reason not in timing.first_pending_gates:
        timing.first_pending_gates[reason] = {
            "observedNs": monotonic_ns(), "reason": reason, "activeCount": active_count,
            "activeLimit": active_limit, "tokenBudget": token_budget, "inputBudget": input_budget,
            "draftSlots": draft_slots, "undrainedOutput": stale, "priorLoadReportPending": prior_load,
            "loraLimit": lora,
        }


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
        if CAPTURE_TIMING:
            request.dyno_lean_prefill_timing = PrefillTiming()


def record(scheduler, output):
    for entry in output.scheduled_new_reqs:
        request = scheduler.requests.get(entry.req_id)
        external = getattr(request, "dyno_lean_prefill_external", None)
        if not external or request.num_preemptions:
            continue
        # One first admission per native request. An absent or default stats object
        # supplies no evidence, even when the worker's wire counter defaults to zero.
        request.dyno_lean_prefill_external = None
        timing = getattr(request, "dyno_lean_prefill_timing", None)
        if timing is not None:
            request.dyno_lean_prefill_timing = None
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
        if timing is not None:
            evidence.update(timing.evidence())
        LOGGER.info("%s%s", MARKER, json.dumps(evidence, separators=(",", ":")))
