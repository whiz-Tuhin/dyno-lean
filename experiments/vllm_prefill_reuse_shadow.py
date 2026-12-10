"""Read the scheduler's actual per-request cache statistics on the prefill role."""

from collections import OrderedDict
from contextlib import nullcontext
from functools import cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from socket import gethostname
from threading import Lock
from time import monotonic_ns
from uuid import uuid4


SCOPE = os.environ.get("DYNO_LEAN_PREFILL_REUSE_SCOPE")
CAPTURE_STORE = bool(SCOPE) and os.environ.get("DYNO_LEAN_MOONCAKE_PROVENANCE") == "1"
CAPTURE_TIMING = bool(SCOPE) and os.environ.get("DYNO_LEAN_PREFILL_STAGE_TIMING") == "1"
CAPTURE_QUEUE_GATES = CAPTURE_TIMING and os.environ.get("DYNO_LEAN_PREFILL_QUEUE_GATES") == "1"
CAPTURE_STORE_LOADS = CAPTURE_TIMING and os.environ.get("DYNO_LEAN_PREFILL_STORE_LOAD_TIMING") == "1"
CAPTURE_DESTINATION = CAPTURE_STORE_LOADS and os.environ.get("DYNO_LEAN_PREFILL_DESTINATION") == "1"
CAPTURE_DEVICE_FORWARD = CAPTURE_DESTINATION and os.environ.get("DYNO_LEAN_PREFILL_DEVICE_FORWARD") == "1"
CAPTURE_PREFILL_WINDOW = CAPTURE_TIMING and os.environ.get("DYNO_LEAN_PREFILL_WINDOW") == "1"
CAPTURE_PREFIX_FORWARD = CAPTURE_PREFILL_WINDOW and os.environ.get("DYNO_LEAN_PREFILL_PREFIX_FORWARD") == "1"
CAPTURE_STORE_PRESSURE = bool(SCOPE) and os.environ.get("DYNO_LEAN_PREFILL_STORE_PRESSURE") == "1"
CAPTURE_LOOKUP_SERVICE = CAPTURE_TIMING and os.environ.get("DYNO_LEAN_PREFILL_LOOKUP_SERVICE") == "1"
MARKER = "DYNO_LEAN_PREFILL_NATIVE "
PREFILL_RESULT_MARKER = "DYNO_LEAN_PREFILL_RESULT "
STORE_LOAD_MARKER = "DYNO_LEAN_PREFILL_STORE_LOAD "
STORE_REPORT_MARKER = "DYNO_LEAN_PREFILL_STORE_REPORT "
PREFIX_FORWARD_MARKER = "DYNO_LEAN_PREFILL_PREFIX_FORWARD "
PROMPT_END_FORWARD_MARKER = "DYNO_LEAN_PREFILL_PROMPT_END_FORWARD "
STORE_PRESSURE_MARKER = "DYNO_LEAN_PREFILL_STORE_PRESSURE "
LOGGER = logging.getLogger("vllm.dyno_lean.prefill_shadow")
LOOKUP_EXTENSION = b"dyno-lean-lookup-provenance-v1"
REPLY_MAGIC = b"\x00DLP\x01"
OUTCOMES = ("unavailable", "checked_miss", "checked_hit", "lease_lost")
MAX_TIMING_SPANS = 64
_forward_lock = Lock()
_pending_forwards = OrderedDict()
_pending_store_reports = OrderedDict()
_FORWARD_CAPACITY = 4096
_DEVICE_BATCH_CAPACITY = 128
_STORE_PRESSURE_SAMPLES = 8
_STORE_PRESSURE_INTERVAL_NS = 15_000_000_000
_STORE_PRESSURE_REFS = 8192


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
    if CAPTURE_DESTINATION and not record["sameStep"]:
        record["loadedSlots"] = slots_digest(meta.block_ids)
        record["counts"] = [len(group) for group in meta.block_ids]
        with _forward_lock:
            _pending_forwards.pop(meta.req_id, None)
            _pending_store_reports.pop(meta.req_id, None)
    meta.dyno_lean_store_load = record
    LOGGER.info("%s%s", STORE_LOAD_MARKER, json.dumps({**record, "phase": "submitted"}, separators=(",", ":")))


def store_load_started(meta):
    if capture := getattr(meta, "dyno_lean_store_load", None):
        capture["startedNs"] = monotonic_ns()


def store_load_returned(meta, key_count, *, returned_ns=None, get_batches=None):
    if capture := getattr(meta, "dyno_lean_store_load", None):
        row = {**capture, "phase": "returned",
               "returnedNs": monotonic_ns() if returned_ns is None else returned_ns, "keys": key_count}
        if get_batches is not None:
            row["getBatches"] = get_batches
        if "loadedSlots" in capture:
            if capture["loadedSlots"] == slots_digest(meta.block_ids):
                with _forward_lock:
                    _pending_forwards[meta.req_id] = dict(capture)
                    _pending_forwards.move_to_end(meta.req_id)
                    if len(_pending_forwards) > _FORWARD_CAPACITY:
                        _pending_forwards.popitem(last=False)
                    if CAPTURE_PREFIX_FORWARD and row["clock"] is not None:
                        token = slots_digest([row[key] for key in ("scope", "attemptId", "tpRank", "pid", "clock",
                                                                   "submittedNs", "returnedNs", "loadedSlots")])
                        row["readToken"] = token
                        _pending_store_reports[meta.req_id] = token
                        _pending_store_reports.move_to_end(meta.req_id)
                        if len(_pending_store_reports) > _FORWARD_CAPACITY:
                            _pending_store_reports.popitem(last=False)
            else:
                row.pop("loadedSlots")
        LOGGER.info("%s%s", STORE_LOAD_MARKER, json.dumps(row, separators=(",", ":")))


def store_empty_load(meta):
    if capture := getattr(meta, "dyno_lean_store_load", None):
        capture["startedNs"] = monotonic_ns()
        store_load_returned(meta, 0, returned_ns=capture["startedNs"])


def store_worker_report(output_index, result):
    if not result.finished_recving:
        return
    row = {"schemaVersion": 1, "scope": SCOPE, "outputIndex": output_index,
           "clock": clock_domain(), "observedNs": monotonic_ns()}
    failed = result.failed_recving or ()
    for attempt in sorted(result.finished_recving):
        payload = {**row, "attemptId": attempt, "failed": attempt in failed}
        LOGGER.info("%s%s", STORE_REPORT_MARKER, json.dumps(payload, separators=(",", ":")))


def stage_mooncake_report(worker, completed, failed):
    with _forward_lock:
        acknowledgements = {}
        for attempt in completed:
            token = _pending_store_reports.pop(attempt, None)
            if token and attempt not in failed:
                acknowledgements[attempt] = token
    if acknowledgements:
        pending = getattr(worker, "dyno_lean_store_acknowledgements", {})
        pending.update(acknowledgements)
        worker.dyno_lean_store_acknowledgements = pending


def take_mooncake_report(worker):
    pending = getattr(worker, "dyno_lean_store_acknowledgements", {})
    worker.dyno_lean_store_acknowledgements = {}
    return pending


def observe_mooncake_report(output_index, result):
    metadata = result.kv_connector_worker_meta
    mixed = type(metadata).__name__ == "MultiKVConnectorWorkerMetadata"
    children = list(metadata.metadata) if mixed else [metadata]
    changed = False
    for index, child in enumerate(children):
        tokens = getattr(child, "dyno_lean_store_acknowledgements", None)
        if type(child).__name__ != "MooncakeStoreWorkerMetadata" or not tokens:
            continue
        changed = True
        observed = monotonic_ns()
        for attempt, token in tokens.items():
            if attempt not in (result.finished_recving or ()):
                continue
            payload = {"schemaVersion": 1, "scope": SCOPE, "outputIndex": output_index,
                       "attemptId": attempt, "clock": clock_domain(), "observedNs": observed,
                       "failed": attempt in (result.failed_recving or ()), "readToken": token}
            LOGGER.info("%s%s", STORE_REPORT_MARKER, json.dumps(payload, separators=(",", ":")))
        child.dyno_lean_store_acknowledgements = {}
        if not child.completed_saves:
            children[index] = None
    if changed:
        if mixed and any(child is not None for child in children):
            metadata.metadata = tuple(children)
        else:
            result.kv_connector_worker_meta = None if mixed else children[0]


def slots_digest(groups):
    return sha256(json.dumps(groups, separators=(",", ":")).encode()).hexdigest()


def pool_token(pool):
    token = getattr(pool, "dyno_lean_pool_token", None)
    if token is None:
        token = pool.dyno_lean_pool_token = uuid4().hex
    return token


def emit_store_pressure(phase, pool, observed_ns, **fields):
    row = {"schemaVersion": 1, "phase": phase, "scope": SCOPE, "pid": os.getpid(),
           "clock": clock_domain(), "pool": pool_token(pool), "observedNs": observed_ns, **fields}
    LOGGER.info("%s%s", STORE_PRESSURE_MARKER, json.dumps(row, separators=(",", ":")))


def store_allocation_denied(scheduler, request, pool, gate, free, allocation, watermark, reserved):
    external = getattr(request, "dyno_lean_prefill_external", None)
    seen = getattr(request, "dyno_lean_store_pressure", {})
    if not external or request.num_preemptions or gate in seen:
        return
    observed_ns = monotonic_ns()
    interval = observed_ns // _STORE_PRESSURE_INTERVAL_NS
    prior_interval, used = getattr(scheduler, "dyno_lean_store_pressure_interval", (interval, 0))
    if prior_interval != interval:
        used = 0
    if used >= _STORE_PRESSURE_SAMPLES:
        if used == _STORE_PRESSURE_SAMPLES:
            scheduler.dyno_lean_store_pressure_interval = (interval, used + 1)
            emit_store_pressure("sample_limit", pool, observed_ns, interval=interval, maxSamples=_STORE_PRESSURE_SAMPLES)
        return
    scheduler.dyno_lean_store_pressure_interval = (interval, used + 1)
    sample = getattr(scheduler, "dyno_lean_store_pressure_samples", 0)
    scheduler.dyno_lean_store_pressure_samples = sample + 1
    seen[gate] = sample
    request.dyno_lean_store_pressure = seen
    connector = scheduler.connector
    children = connector.sub_connectors if type(connector).__name__ == "MultiConnector" else [connector]
    mooncake = [child.connector_scheduler for child in children if type(child).__name__ == "MooncakeStoreConnector"]
    store = mooncake[0] if len(mooncake) == 1 else None
    coverage = "connector_or_pool_unresolved"
    jobs, blocks = [], []
    if store is not None and store._gpu_block_pool is pool:
        refs = sum(len(ids) for ids, _ in store._pinned_saves.values())
        if refs <= _STORE_PRESSURE_REFS:
            coverage = "complete"
            jobs = [{"id": job, "blocks": ids, "pendingRanks": remaining}
                    for job, (ids, remaining) in store._pinned_saves.items()]
            pinned = sorted({block for job in jobs for block in job["blocks"]})
            blocks = [{"id": block, "refs": pool.blocks[block].ref_cnt} for block in pinned]
            if jobs:
                watched = getattr(store, "dyno_lean_store_pressure_watched", set())
                watched.update(job["id"] for job in jobs)
                store.dyno_lean_store_pressure_watched = watched
        else:
            coverage = "pin_limit"
    emit_store_pressure("denied", pool, observed_ns, pressureId=sample, gate=gate, requestId=external,
                        engineDpRank=scheduler.parallel_config.data_parallel_index, attemptId=request.request_id,
                        free=free, allocation=allocation, watermark=watermark, reserved=reserved,
                        pendingRankLimit=store._num_workers if store is not None else 0,
                        coverage=coverage, blocks=blocks, saves=jobs)


def store_save_retired(store, pool, job, blocks):
    watched = getattr(store, "dyno_lean_store_pressure_watched", ())
    if job in watched:
        watched.remove(job)
        emit_store_pressure("retired", pool, monotonic_ns(), storeJob=job, blocks=blocks,
                            newlyFree=[block for block in blocks if pool.blocks[block].ref_cnt == 0],
                            free=pool.get_num_free_blocks())


def allocation_released(pool, block):
    epochs = getattr(pool, "dyno_lean_release_epochs", None)
    if epochs is None:
        epochs = pool.dyno_lean_release_epochs = {}
    epochs[block.block_id] = epochs.get(block.block_id, 0) + 1


def allocation_snapshot(scheduler, request, counts=None):
    indices = scheduler.kv_cache_config.prefix_cacheable_group_ids
    blocks = scheduler.kv_cache_manager.get_blocks(request.request_id).blocks
    groups = [blocks[index] for index in indices]
    if counts is not None:
        if len(groups) != len(counts) or any(len(group) < count for group, count in zip(groups, counts)):
            return None
        groups = [group[:count] for group, count in zip(groups, counts)]
    slots, generations = [], []
    for group in groups:
        slots.append([])
        generations.append([])
        for block in group:
            slots[-1].append(block.block_id)
            if block.is_null:
                generations[-1].append(None)
                continue
            pool = block.pool() if block.pool else None
            if pool is None or block.ref_cnt <= 0:
                return None
            token = pool_token(pool)
            epoch = getattr(pool, "dyno_lean_release_epochs", {}).get(block.block_id, 0)
            generations[-1].append((token, epoch))
    if not any(any(generation is not None for generation in group) for group in generations):
        return None
    return {"counts": [len(group) for group in slots], "slots": slots_digest(slots),
            "generations": slots_digest(generations)}


def allocation_reserved(scheduler, request):
    if timing := active_timing(request):
        # A repeated load under the same request ID is ambiguous.
        if timing.destination_seen:
            timing.destination = None
        else:
            timing.destination_seen = True
            timing.destination = allocation_snapshot(scheduler, request)


def allocation_scheduled(scheduler, request):
    if (timing := active_timing(request)) and timing.destination is not None:
        before = timing.destination
        after = allocation_snapshot(scheduler, request, before["counts"])
        timing.destination = {"reserved": before, "scheduled": after}


def store_blocks_installed(runner, attempt, block_ids):
    with _forward_lock:
        capture = _pending_forwards.get(attempt)
        if capture is None:
            return
        groups = [block_ids[group] for group in runner.kv_cache_config.prefix_cacheable_group_ids]
        counts = capture["counts"]
        if len(groups) == len(counts) and all(len(group) >= count for group, count in zip(groups, counts)):
            capture["installedSlots"] = slots_digest([group[:count] for group, count in zip(groups, counts)])


def store_first_forward(runner, input_batch, output, mode, *, host_issue=None, attempts=None):
    marks = []
    if not _pending_forwards or runner.pcp_manager is not None:
        return marks
    if len(input_batch.req_ids) != len(input_batch.is_prefilling_np) or len(input_batch.req_ids) != len(input_batch.num_scheduled_tokens):
        return marks
    with _forward_lock:
        for attempt, prefill, tokens in zip(input_batch.req_ids, input_batch.is_prefilling_np,
                                            input_batch.num_scheduled_tokens, strict=True):
            if attempts is not None and attempt not in attempts:
                continue
            capture = _pending_forwards.get(attempt)
            if not capture or "installedSlots" not in capture:
                continue
            _pending_forwards.pop(attempt)
            if bool(prefill) and tokens > 0 and output.num_scheduled_tokens.get(attempt, 0) > 0:
                marks.append({**capture, "phase": "first_forward", "mode": mode, "scheduledTokens": int(tokens)})
    if marks:
        host_issue = monotonic_ns() if host_issue is None else host_issue
        for row in marks:
            row["hostIssueNs"] = host_issue
            LOGGER.info("%s%s", STORE_LOAD_MARKER, json.dumps(row, separators=(",", ":")))
    return marks


def setup_store_forward(runner):
    from torch import cuda
    from .vllm_ranked_forward_events import ForwardCompletionBounds

    stream = cuda.current_stream(runner.device)
    runner.dyno_lean_store_cuda = cuda
    runner.dyno_lean_store_forward = ForwardCompletionBounds(cuda, stream, _DEVICE_BATCH_CAPACITY)


def poll_store_forward(runner):
    if capture := getattr(runner, "dyno_lean_store_forward", None):
        for dispatch, bounds in capture.poll():
            for member in dispatch:
                row = {**member, **bounds, "phase": "device_forward"}
                LOGGER.info("%s%s", STORE_LOAD_MARKER, json.dumps(row, separators=(",", ":")))


def store_forward_region(runner, input_batch, output, mode, dummy_run):
    if dummy_run or not CAPTURE_DESTINATION:
        return nullcontext()
    dispatch = store_first_forward(runner, input_batch, output, mode)
    capture = getattr(runner, "dyno_lean_store_forward", None)
    if CAPTURE_DEVICE_FORWARD and capture is not None and dispatch:
        stream = runner.dyno_lean_store_cuda.current_stream(runner.device)
        return capture.forward(mode, stream, dispatch)
    return nullcontext()


def setup_prefix_forward(runner):
    from torch import cuda
    from vllm.distributed.parallel_state import get_tp_group
    from .vllm_ranked_forward_events import ForwardCompletionBounds

    config = runner.parallel_config
    clock = clock_domain()
    if (runner.use_pp or runner.pcp_manager is not None or config.data_parallel_size != 1
            or config.tensor_parallel_size != 8 or runner.dcp_size != 8 or clock is None):
        return
    stream = cuda.current_stream(runner.device)
    runner.dyno_lean_prefix_cuda = cuda
    runner.dyno_lean_prefix_coordinates = {"dpRank": config.data_parallel_index,
                                           "tpRank": get_tp_group().rank_in_group,
                                           "dcpRank": runner.dcp_rank, "clock": clock, "pid": os.getpid()}
    runner.dyno_lean_prefix_capture = ForwardCompletionBounds(cuda, stream, _DEVICE_BATCH_CAPACITY)


def placeholder_count(drafts):
    # Pinned vLLM uses -1 for the reserved slots after a one-token prefill.
    return len(drafts) if all(token == -1 for token in drafts) else 0


def prefix_forward_region(runner, batch, scheduler_output, mode, dummy_run):
    capture = getattr(runner, "dyno_lean_prefix_capture", None)
    # is_padding is a device mask. Use the real CPU rows and dummy flag below.
    if not CAPTURE_PREFIX_FORWARD or not capture or dummy_run or not batch.has_prefill:
        return nullcontext()
    drafts_by_attempt = scheduler_output.scheduled_spec_decode_tokens
    if drafts_by_attempt and runner.adaptive_verification is not None:
        # The adaptive path can change the packed row widths on the GPU.
        return nullcontext()
    if not (len(batch.req_ids) == len(batch.num_computed_tokens_np)
            == len(batch.num_scheduled_tokens) == len(batch.is_prefilling_np)
            == len(batch.idx_mapping_np) == len(batch.prefill_len_np)):
        return nullcontext()
    rows = [(attempt, int(start), int(tokens), bool(prefilling)) for attempt, start, tokens, prefilling in zip(
        batch.req_ids, batch.num_computed_tokens_np, batch.num_scheduled_tokens, batch.is_prefilling_np, strict=True)]
    if int(batch.num_tokens) != sum(tokens for _, _, tokens, _ in rows):
        return nullcontext()
    digest_rows = rows
    if drafts_by_attempt:
        offsets = list(map(int, batch.query_start_loc_np[:len(rows) + 1]))
        if (len(offsets) != len(rows) + 1 or offsets[0] != 0 or offsets[-1] != int(batch.num_tokens)
                or any(end - begin != row[2] for row, begin, end in zip(rows, offsets[:-1], offsets[1:], strict=True))):
            return nullcontext()
        digest_rows = [(row, len(drafts_by_attempt.get(row[0], ()))) for row in rows]
    admitted = {entry.req_id for entry in scheduler_output.scheduled_new_reqs}
    dispatch = []
    prompt_lengths = runner.req_states.prompt_len.np
    for (attempt, start, tokens, prefilling), slot, prefill_length in zip(
            rows, batch.idx_mapping_np, batch.prefill_len_np, strict=True):
        if not prefilling or not 0 < tokens == scheduler_output.num_scheduled_tokens.get(attempt, 0):
            continue
        prompt_length = int(prompt_lengths[slot])
        first = attempt in admitted
        drafts = drafts_by_attempt.get(attempt, ())
        placeholders = placeholder_count(drafts)
        if drafts and (not first or not placeholders or runner.speculative_config is None
                       or placeholders != runner.speculative_config.num_speculative_tokens
                       or tokens != placeholders + 1 or start + 1 != prompt_length
                       or prompt_length != int(prefill_length)):
            continue
        # The runner can also prefill previously produced tokens after a retry.
        # Require its active prefill sequence to end at the original prompt boundary.
        terminal = start + tokens - placeholders == int(prefill_length) == prompt_length
        if first or terminal:
            member = {
                "attemptId": attempt, "firstScheduledPosition": start, "scheduledTokens": tokens,
            }
            if placeholders:
                member["placeholderTokens"] = placeholders
            dispatch.append((first, prompt_length if terminal else None, member))
    if not dispatch:
        return nullcontext()
    issue = monotonic_ns()
    common = {"schemaVersion": 1, "scope": SCOPE, **runner.dyno_lean_prefix_coordinates,
              "batchTokens": int(batch.num_tokens), "batchDigest": slots_digest(digest_rows),
              "mode": mode, "hostIssueNs": issue}
    stores = {}
    opening_attempts = {member["attemptId"] for first, _, member in dispatch if first}
    if CAPTURE_DESTINATION and opening_attempts:
        stores = {row["attemptId"]: row["installedSlots"] for row in
                  store_first_forward(runner, batch, scheduler_output, mode, host_issue=issue, attempts=opening_attempts)}
    for _, _, member in dispatch:
        member.update(common)
        if member["attemptId"] in stores:
            member["installedStoreSlots"] = stores[member["attemptId"]]
    stream = runner.dyno_lean_prefix_cuda.current_stream(runner.device)
    return capture.forward(mode, stream, dispatch)


def poll_prefix_forward(runner):
    if capture := getattr(runner, "dyno_lean_prefix_capture", None):
        for dispatch, bounds in capture.poll():
            for first, prompt_length, member in dispatch:
                row = {**member, **bounds}
                if first:
                    LOGGER.info("%s%s", PREFIX_FORWARD_MARKER, json.dumps(row, separators=(",", ":")))
                if prompt_length is not None:
                    LOGGER.info("%s%s", PROMPT_END_FORWARD_MARKER,
                                json.dumps({**row, "promptTokens": prompt_length}, separators=(",", ":")))


class PrefillTiming:
    """Track one native request on its scheduler's monotonic clock."""

    def __init__(self):
        self.created_ns = monotonic_ns()
        self.enqueued_ns = None
        self.considered_ns = None
        self.scheduled_ns = None
        self.remote_started_ns = None
        self.store_lookup = None
        self.lookup_poll = None
        self.consumed_lookup_in_pass = None
        self.incomplete = None
        self.spans = []
        self.first_pending_gates = {}
        self.destination_seen = False
        self.destination = None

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
        if CAPTURE_STORE_LOADS or CAPTURE_PREFILL_WINDOW:
            timing["schedulerClock"] = clock_domain()
        if self.destination is not None and "scheduled" in self.destination:
            timing["destination"] = self.destination
        return {"timing": timing}


def active_timing(request):
    timing = getattr(request, "dyno_lean_prefill_timing", None)
    return timing if timing is not None and timing.scheduled_ns is None else None


class LookupTiming:
    """Carry one result's timing from the Mooncake executor back to the scheduler."""

    def __init__(self, request_timing, origin):
        self.owner = request_timing
        self.origin = origin
        self.submitted_ns = monotonic_ns()
        self.started_ns = None
        self.returned_ns = None
        self.observed_ns = None
        self.consumed_ns = None
        self.result = None
        self.first_pending_ns = None
        self.last_pending_ns = None
        self.pending_polls = 0
        self.gates = []
        self.admission = None

    def run(self, lookup, *args):
        self.started_ns = monotonic_ns()
        result = lookup(*args)
        self.returned_ns = monotonic_ns()
        self.result = result
        return result


def submit_lookup(executor, lookup, request, *args, origin=None):
    timing = active_timing(request)
    if timing is None:
        return executor.submit(lookup, *args)
    capture = LookupTiming(timing, origin)
    future = executor.submit(capture.run, lookup, *args)
    future.dyno_lean_lookup_timing = capture
    return future


def lookup_pending(request, future, checked_ns):
    timing = active_timing(request)
    capture = getattr(future, "dyno_lean_lookup_timing", None)
    if timing is None or capture is None or capture.owner is not timing:
        return
    if capture.first_pending_ns is None:
        capture.first_pending_ns = checked_ns
    capture.last_pending_ns = checked_ns
    capture.pending_polls += 1
    timing.lookup_poll = capture


def lookup_capacity(request, scheduler, running, token_budget, input_budget, draft_slots, step_loads):
    timing = active_timing(request)
    if timing is None or timing.lookup_poll is None:
        return
    capture, timing.lookup_poll = timing.lookup_poll, None
    if capture.pending_polls <= 8:
        capture.gates.append({
            "poll": capture.pending_polls, "observedNs": capture.last_pending_ns,
            "running": running, "activeLimit": scheduler.max_num_active_reqs, "tokenBudget": token_budget,
            "inputBudget": input_budget, "draftSlots": draft_slots, "stepLoads": step_loads,
            "stepLoadLimit": scheduler.scheduler_config.max_async_kv_loads_per_step or None,
            "admitsInflight": scheduler._admits_inflight_kv_load(),
        })


def lookup_observed(request, future, result, *, consumed):
    timing = active_timing(request)
    if timing is None:
        return
    capture = getattr(future, "dyno_lean_lookup_timing", None)
    if (capture is None or capture.owner is not timing or capture.returned_ns is None
            or capture.result is not result):
        if consumed:
            timing.store_lookup = None
            timing.consumed_lookup_in_pass = None
        return
    if capture.observed_ns is None or (consumed and capture.consumed_ns is None):
        now = monotonic_ns()
        if capture.observed_ns is None:
            capture.observed_ns = now
        if consumed:
            capture.consumed_ns = now
    if consumed:
        timing.consumed_lookup_in_pass = capture
        timing.store_lookup = {
            "submittedNs": capture.submitted_ns, "startedNs": capture.started_ns, "returnedNs": capture.returned_ns,
            "observedNs": capture.observed_ns, "consumedNs": capture.consumed_ns,
        }
        if capture.origin is not None:
            timing.store_lookup["origin"] = capture.origin
        if capture.pending_polls:
            timing.store_lookup["pending"] = {"firstNs": capture.first_pending_ns, "lastNs": capture.last_pending_ns,
                                               "polls": capture.pending_polls, "gates": capture.gates}
        if capture.admission is not None:
            timing.store_lookup["admission"] = capture.admission


def lookup_admitted(request, load_async, external_tokens):
    timing = active_timing(request)
    if timing is None or timing.consumed_lookup_in_pass is None or timing.store_lookup is None:
        return
    capture = timing.consumed_lookup_in_pass
    if capture.admission is None:
        capture.admission = {"observedNs": monotonic_ns(), "loadAsync": load_async,
                             "externalTokens": external_tokens}
        timing.store_lookup["admission"] = capture.admission


def enqueued(request):
    if timing := active_timing(request):
        timing.enqueued_ns = monotonic_ns()


def considered(request):
    if timing := active_timing(request):
        if CAPTURE_LOOKUP_SERVICE:
            timing.lookup_poll = None
            timing.consumed_lookup_in_pass = None
        if timing.considered_ns is None:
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


def prefill_result(request, tokens, stale, failed, *, scheduler=None):
    identity = getattr(request, "dyno_lean_prefill_result", None)
    if identity is None or not tokens or stale or failed or request.num_preemptions:
        return
    request.dyno_lean_prefill_result = None
    counts = identity.pop("destinationCounts", None)
    event = {"schemaVersion": 1, **identity, "clock": clock_domain(), "completedNs": monotonic_ns()}
    if counts is not None and scheduler is not None:
        event["destinationAtResult"] = allocation_snapshot(scheduler, request, counts)
    LOGGER.info("%s%s", PREFILL_RESULT_MARKER, json.dumps(event, separators=(",", ":")))


def prefix_replay_decision(request, window, hit, window_loaded, replay, sample, *, remote, load_failed):
    if getattr(request, "dyno_lean_prefill_external", None) and not request.num_preemptions:
        request.dyno_lean_prefix_replay = {
            "contextTokens": request.num_tokens, "windowTokens": window, "hitTokens": hit,
            "windowLoaded": window_loaded, "replayTokens": replay, "samplingTokens": sample,
            "remote": remote, "loadFailed": load_failed,
        }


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
        if replay := getattr(request, "dyno_lean_prefix_replay", None):
            evidence["prefixReplay"] = {**replay, "firstScheduledPosition": entry.num_computed_tokens,
                                        "scheduledTokens": output.num_scheduled_tokens[entry.req_id]}
            if CAPTURE_PREFIX_FORWARD:
                drafts = output.scheduled_spec_decode_tokens.get(entry.req_id, ())
                if placeholders := placeholder_count(drafts):
                    evidence["prefixReplay"]["placeholderTokens"] = placeholders
            request.dyno_lean_prefix_replay = None
        if timing is not None:
            evidence.update(timing.evidence())
        if CAPTURE_STORE_PRESSURE and (pressure := getattr(request, "dyno_lean_store_pressure", None)):
            if evidence.get("timing", {}).get("schedulerClock"):
                emit_store_pressure("scheduled", scheduler.kv_cache_manager.block_pool, timing.scheduled_ns,
                                    pressureIds=list(pressure.values()), requestId=external,
                                    attemptId=entry.req_id, engineDpRank=scheduler.parallel_config.data_parallel_index)
            request.dyno_lean_store_pressure = None
        if CAPTURE_PREFILL_WINDOW and "timing" in evidence:
            request.dyno_lean_prefill_result = {key: evidence[key] for key in ("requestId", "attemptId", "scope", "engineDpRank")}
            if CAPTURE_DESTINATION and "destination" in evidence["timing"]:
                request.dyno_lean_prefill_result["destinationCounts"] = evidence["timing"]["destination"]["reserved"]["counts"]
        LOGGER.info("%s%s", MARKER, json.dumps(evidence, separators=(",", ":")))
