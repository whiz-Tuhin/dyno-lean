"""Observe the pinned AgentX NIXL pull and decode scheduler without changing either."""

from functools import cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from socket import gethostname
from time import monotonic_ns


ENABLED = os.environ.get("DYNO_LEAN_KIMI_DECODE_HANDOFF") == "1"
MARKER = "DYNO_LEAN_KIMI_DECODE_HANDOFF "
LOGGER = logging.getLogger("vllm.dyno_lean.decode_handoff")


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


def reported(request, output):
    trace = getattr(request, "dyno_lean_decode_handoff", None)
    if not trace:
        return
    if request.request_id in (output.failed_recving or ()):
        request.dyno_lean_decode_handoff = None
    elif "pendingNs" in trace and "readyNs" not in trace and not request.num_preemptions:
        trace["readyNs"] = monotonic_ns()


def admitted(request):
    trace = getattr(request, "dyno_lean_decode_handoff", None)
    if trace and "readyNs" in trace and "admittedNs" not in trace and not request.num_preemptions:
        trace["admittedNs"] = monotonic_ns()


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
        LOGGER.info("%s%s", MARKER, json.dumps({"schemaVersion": 1, "phase": "worker",
                    "decodeAttempt": digest(attempt), "decodeEngine": digest(worker.engine_id),
                    "prefillEngine": digest(remote_engine), "prefillAttempt": digest(remote_attempt),
                    "clock": clock, "tpRank": worker.tp_rank, "dcpRank": worker.dcp_rank,
                    "pid": os.getpid(), "returnedNs": observed}, separators=(",", ":")))
