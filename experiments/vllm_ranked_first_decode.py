"""Optional first-decode annotations for the pinned Kimi vLLM engine."""

from base64 import urlsafe_b64encode
from contextlib import nullcontext
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from socket import gethostname
from time import monotonic_ns
from uuid import uuid4


NATIVE_EVENTS_DIR = os.environ.get("DYNO_LEAN_RANKED_EVENTS_DIR")
ENABLED = bool(NATIVE_EVENTS_DIR) or os.environ.get("DYNO_LEAN_RANKED_FIRST_DECODE") == "1"
DECODE_SCOPE = os.environ.get("DYNO_LEAN_DECODE_SCOPE") or None
MARKER = "dynolean.ranked-first-decode:"
RECEIVE_MARKER = "dynolean.nixl-receive:"
native_capture = None


@cache
def clock_domain():
    # Linux monotonic timestamps are comparable across processes on the same
    # boot and in the same time namespace. No remote clock subtraction.
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        namespace = os.readlink("/proc/self/ns/time")
    except OSError:
        return None
    return sha256(f"{gethostname()}\n{boot}\n{namespace}".encode()).hexdigest()


def remember_request(request, native_input):
    if native_input.external_req_id and not native_input.resumable:
        request.dyno_lean_frontend_id = native_input.external_req_id


def reported_ready(request, connector_output):
    """Remember a successful scheduler report, after connector aggregation."""
    if not getattr(request, "dyno_lean_frontend_id", None) or request.num_preemptions:
        return
    prior = getattr(request, "dyno_lean_ready", None)
    count = connector_output.expected_finished_count
    if (prior is not None or request.request_id in (connector_output.failed_recving or ())
            or connector_output.invalid_block_ids or type(count) is not int or count <= 0):
        request.dyno_lean_ready = False
        return
    request.dyno_lean_ready = monotonic_ns(), count


def attach_batch(scheduler, output):
    prepared_ns = monotonic_ns()
    members = []
    for entry in output.scheduled_new_reqs:
        request = scheduler.requests.get(entry.req_id)
        receipt = getattr(request, "dyno_lean_ready", None)
        if receipt and not request.num_preemptions:
            tokens = output.num_scheduled_tokens[entry.req_id]
            ready_ns, receivers = receipt
            request.dyno_lean_ready = False
            members.append([request.dyno_lean_frontend_id, entry.req_id, ready_ns, receivers, tokens])
    if not members:
        return
    if not hasattr(scheduler, "dyno_lean_epoch"):
        scheduler.dyno_lean_epoch = uuid4().hex
        scheduler.dyno_lean_batch = 0
    scheduler.dyno_lean_batch += 1
    output.dyno_lean_first_decode = {
        "epoch": scheduler.dyno_lean_epoch, "batch": scheduler.dyno_lean_batch,
        "schedulerClock": clock_domain(), "preparedNs": prepared_ns, "members": members,
        "decodeScope": DECODE_SCOPE,
    }


def first_dispatch(output, input_batch):
    sent = output.dyno_lean_first_decode
    if not sent or sent["decodeScope"] != DECODE_SCOPE:
        return None
    attempts_on_rank = set(input_batch.req_ids)
    members = [member for member in sent["members"] if member[1] in attempts_on_rank]
    return {**sent, "members": members} if members else None


def forward_marker(output, input_batch, runner, mode):
    if not ENABLED or (NATIVE_EVENTS_DIR and native_capture is None):
        return nullcontext()
    sent = first_dispatch(output, input_batch)
    if NATIVE_EVENTS_DIR:
        from torch import cuda

        return native_capture[0].forward(mode, cuda.current_stream(runner.device), sent)
    if sent is None:
        return nullcontext()

    from torch.distributed import get_rank
    from torch.profiler import record_function

    payload = {**sent, "mode": mode, "dpRank": runner.dp_rank,
               "workerRank": get_rank(), "pid": os.getpid(), "workerClock": clock_domain(),
               "forwardNs": monotonic_ns()}
    wire = urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode("ascii")
    return record_function(MARKER + wire)


def record_receive_boundary(attempts, boundary):
    """Record a rank-local observation before NIXL reports receives to the scheduler."""
    if not attempts or NATIVE_EVENTS_DIR:
        return
    observed = monotonic_ns()
    from torch.profiler import record_function

    payload = {"boundary": boundary, "attempts": sorted(attempts), "observedNs": observed}
    wire = urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode("ascii")
    with record_function(RECEIVE_MARKER + wire):
        pass


def native_profile_control(worker, is_start, prefix, max_iterations, profiler_kwargs):
    global native_capture
    from torch import cuda
    from .vllm_ranked_forward_events import RankedForwardEvents

    with cuda.device(worker.device):
        if is_start:
            if native_capture is not None or getattr(worker.profiler_config, "profiler", None):
                raise RuntimeError("native capture requires an inactive worker without Torch profiling")
            if not all(value and re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in (prefix, DECODE_SCOPE)):
                raise ValueError("native capture needs a safe profile prefix and decode scope")
            budget = max_iterations if max_iterations is not None else int(os.environ.get(
                "DYNO_LEAN_RANKED_EVENTS_BUDGET", "128"))
            if type(budget) is not int or not 1 <= budget <= 512:
                raise ValueError("native capture accepts 1 through 512 forward calls per rank")
            directory = Path(NATIVE_EVENTS_DIR)
            directory.mkdir(parents=True, exist_ok=True)
            rank = {"decodeScope": DECODE_SCOPE, "dpRank": worker.model_runner.dp_rank,
                    "workerRank": worker.rank}
            target = directory / f"{prefix}-{DECODE_SCOPE}-dp{rank['dpRank']}-rank{rank['workerRank']}.json"
            if target.exists():
                raise ValueError("native capture prefix already has a receipt for this rank")
            native_capture = (RankedForwardEvents(cuda, cuda.current_stream(worker.device), budget), rank, target)
        elif native_capture is not None:
            capture, rank, target = native_capture
            native_capture = None
            receipt = capture.snapshot(discard=(profiler_kwargs or {}).get("dyno_lean_discard") is True)
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps({**receipt, "rank": rank, "workerClock": clock_domain(),
                                        "pid": os.getpid()}))
            temp.replace(target)
