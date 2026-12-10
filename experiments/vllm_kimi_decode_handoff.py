"""Observe the pinned AgentX NIXL pull and decode scheduler without changing either."""

from contextlib import nullcontext
from functools import cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from socket import gethostname
from time import monotonic_ns


ENABLED = os.environ.get("DYNO_LEAN_KIMI_DECODE_HANDOFF") == "1"
CAPTURE_DEVICE = ENABLED and os.environ.get("DYNO_LEAN_KIMI_DECODE_DEVICE") == "1"
MARKER = "DYNO_LEAN_KIMI_DECODE_HANDOFF "
LOGGER = logging.getLogger("vllm.dyno_lean.decode_handoff")
_rank_returns = {}
_RANK_RETURN_LIMIT = 4096


@cache
def clock_domain():
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        namespace = os.readlink("/proc/self/ns/time")
    except OSError:
        return None
    return digest(f"{gethostname()}\n{boot}\n{namespace}")


def digest(value):
    return sha256(value.encode()).hexdigest()


def remember(request, engine_input):
    params = request.kv_transfer_params or {}
    if not engine_input.external_req_id or engine_input.resumable or not params.get("do_remote_prefill"):
        return
    remote_attempt = params.get("remote_request_id")
    remote_engine = params.get("remote_engine_id")
    if not (isinstance(remote_attempt, str) and remote_attempt and isinstance(remote_engine, str) and remote_engine):
        return
    request.dyno_lean_decode_handoff = {"requestId": engine_input.external_req_id,
                                      "prefillAttempt": digest(remote_attempt), "prefillEngine": digest(remote_engine)}


def pending(scheduler, request, external_tokens):
    trace = getattr(request, "dyno_lean_decode_handoff", None)
    if not trace or request.num_preemptions or not external_tokens:
        return
    if "pendingNs" in trace:
        # A second allocation cannot use timestamps belonging to the first load.
        request.dyno_lean_decode_handoff = None
        return
    connector = scheduler.connector
    if type(connector).__name__ != "MultiConnector":
        return
    index = connector._requests_to_connector.get(request.request_id)
    if index is None:
        return
    selected = connector._connectors[index]
    if type(selected).__name__ != "NixlPullConnector" or not selected.engine_id:
        return
    trace.update(decodeEngine=digest(selected.engine_id), pendingNs=monotonic_ns(), externalTokens=external_tokens)
    # A pull starting inside a scheduler turn cannot join that turn. Retain
    # every complete turn from the next one, before the report is visible.
    trace["firstPendingTurnSeq"] = getattr(scheduler, "dyno_lean_turn_seq", 0) + 1
    if not hasattr(scheduler, "dyno_lean_pending_pulls"):
        scheduler.dyno_lean_pending_pulls = {}
    scheduler.dyno_lean_pending_pulls[request.request_id] = request


def reported(scheduler, request, output):
    trace = getattr(request, "dyno_lean_decode_handoff", None)
    if not trace:
        return
    if request.request_id in (output.failed_recving or ()):
        request.dyno_lean_decode_handoff = None
    elif "pendingNs" in trace and "readyNs" not in trace and not request.num_preemptions:
        trace["readyNs"] = monotonic_ns()
        trace["firstObservedTurnSeq"] = getattr(scheduler, "dyno_lean_turn_seq", 0) + 1
        if expected := getattr(output, "expected_finished_count", None):
            trace["reportExpectedRanks"] = expected


def open_turn(scheduler):
    pulls = getattr(scheduler, "dyno_lean_pending_pulls", None)
    if not pulls:
        return None
    for attempt, request in list(pulls.items()):
        if (scheduler.requests.get(attempt) is not request or not getattr(request, "dyno_lean_decode_handoff", None)
                or request.num_preemptions):
            pulls.pop(attempt)
    if not pulls:
        return None
    scheduler.dyno_lean_turn_seq = getattr(scheduler, "dyno_lean_turn_seq", 0) + 1
    engines = {request.dyno_lean_decode_handoff["decodeEngine"] for request in pulls.values()}
    if len(engines) != 1 or not (clock := clock_domain()):
        return None
    engine, = engines
    return {"seq": scheduler.dyno_lean_turn_seq, "openedNs": monotonic_ns(),
            "decodeEngine": engine, "clock": clock, "schedulerPid": os.getpid()}


def close_turn(scheduler, turn, output, tokens_left, inputs_left, pages_used, preempted):
    active = len(scheduler.running) + scheduler.num_waiting_for_streaming_input
    active_left = min(scheduler.max_num_active_reqs, scheduler.max_num_running_reqs) - active
    pages_left = scheduler.max_prefill_context_pages
    if pages_left is not None:
        pages_left = max(0, pages_left - pages_used)
    row = {"schemaVersion": 1, "phase": "turn", **turn, "sealedNs": monotonic_ns(),
           "activeLeft": max(0, active_left), "tokensLeft": tokens_left, "inputsLeft": inputs_left,
           "pagesLeft": pages_left, "hasStockForward": output.total_num_scheduled_tokens > 0,
           "unpausedNoPreemption": scheduler._pause_state.name == "UNPAUSED" and not preempted}
    LOGGER.info("%s%s", MARKER, json.dumps(row, separators=(",", ":")))


def admitted(scheduler, request, turn, work_tokens, draft_slots, context_pages):
    trace = getattr(request, "dyno_lean_decode_handoff", None)
    pulls = getattr(scheduler, "dyno_lean_pending_pulls", None)
    if pulls and pulls.get(request.request_id) is request:
        pulls.pop(request.request_id)
    if trace and "readyNs" in trace and "admittedNs" not in trace and not request.num_preemptions:
        trace["admittedNs"] = monotonic_ns()
        if turn and turn["decodeEngine"] == trace["decodeEngine"]:
            trace["stockTurn"] = {"seq": turn["seq"], "tokens": work_tokens, "inputs": work_tokens + draft_slots,
                                  "pages": context_pages, "schedulerPid": turn["schedulerPid"]}


def first_result(request, tokens, stale, failed):
    trace = getattr(request, "dyno_lean_decode_handoff", None)
    if not trace:
        return
    request.dyno_lean_decode_handoff = None
    if ("admittedNs" in trace and tokens and not stale and not failed
            and not request.num_preemptions and (clock := clock_domain())):
        LOGGER.info("%s%s", MARKER, json.dumps({"schemaVersion": 1, "phase": "scheduler", **trace,
                    "decodeAttempt": digest(request.request_id), "clock": clock, "firstResultNs": monotonic_ns()},
                    separators=(",", ":")))


def remember_worker_read(rows, request_id, meta):
    remote = meta.remote
    if remote is not None and remote.engine_id and remote.request_id:
        rows.append((request_id, remote.engine_id, remote.request_id))


def worker_returns(worker, rows):
    if (not rows or worker.world_size != 8 or worker.dcp_size != 8 or worker.pcp_size != 1 or worker.pp_size != 1
            or not (clock := clock_domain())):
        return
    observed = monotonic_ns()
    for attempt, remote_engine, remote_attempt in rows:
        rank = {"decodeAttempt": digest(attempt), "decodeEngine": digest(worker.engine_id),
                "prefillEngine": digest(remote_engine), "prefillAttempt": digest(remote_attempt),
                "clock": clock, "tpRank": worker.tp_rank, "dcpRank": worker.dcp_rank,
                "pid": os.getpid()}
        if CAPTURE_DEVICE:
            if len(_rank_returns) >= _RANK_RETURN_LIMIT:
                _rank_returns.pop(next(iter(_rank_returns)))
            _rank_returns[attempt] = rank
        LOGGER.info("%s%s", MARKER, json.dumps({"schemaVersion": 1, "phase": "worker", **rank,
                                                 "returnedNs": observed}, separators=(",", ":")))


def setup_device_forward(runner):
    from torch import cuda
    from .vllm_ranked_forward_events import ForwardCompletionBounds

    config = runner.parallel_config
    if runner.use_pp or runner.pcp_manager is not None or config.tensor_parallel_size != 8 or runner.dcp_size != 8:
        return
    runner.dyno_lean_decode_capture = ForwardCompletionBounds(cuda, cuda.current_stream(runner.device), 32)
    runner.dyno_lean_decode_cuda = cuda


def forward_members(output, batch):
    if not output.scheduled_new_reqs or not _rank_returns:
        return []
    actual = set(batch.req_ids)
    members = []
    for entry in output.scheduled_new_reqs:
        attempt = entry.req_id
        rank = _rank_returns.pop(attempt, None)
        if rank is not None and attempt in actual and output.num_scheduled_tokens.get(attempt, 0) > 0:
            members.append(rank)
    if not members:
        return []
    batch_id = digest(json.dumps(sorted(output.num_scheduled_tokens.items()), separators=(",", ":")))
    return [{**rank, "batch": batch_id} for rank in members]


def forward_region(runner, members, mode):
    capture = getattr(runner, "dyno_lean_decode_capture", None)
    if not members or capture is None:
        return nullcontext()
    stream = runner.dyno_lean_decode_cuda.current_stream(runner.device)
    return capture.forward(mode, stream, [{**member, "mode": mode} for member in members])


def poll_device_forward(runner):
    capture = getattr(runner, "dyno_lean_decode_capture", None)
    if capture is None:
        return
    for members, bounds in capture.poll():
        for rank in members:
            LOGGER.info("%s%s", MARKER, json.dumps({"schemaVersion": 1, "phase": "device", **rank, **bounds},
                                                     separators=(",", ":")))
