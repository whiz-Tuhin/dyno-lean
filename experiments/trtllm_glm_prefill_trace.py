"""Bounded diagnostic events installed only in the pinned GLM prefill image."""

import atexit
from contextlib import contextmanager, nullcontext
from hashlib import blake2b
import json
import os
from pathlib import Path
import socket
from struct import Struct
from threading import Lock, get_native_id
from time import monotonic_ns, time_ns

from tensorrt_llm.logger import logger


MARKER = "DYNO_LEAN_GLM_PREFILL "
NS_RANGE = "dyno_lean.glm_prefill"
SCOPE = os.environ.get("DYNO_LEAN_GLM_TRACE_SCOPE")
ENABLED = os.environ.get("DYNO_LEAN_GLM_PREFILL_TRACE") == "1" and bool(SCOPE)
NVTX = ENABLED and os.environ.get("DYNO_LEAN_GLM_PREFILL_NVTX") == "1"
GRAPH_LAUNCH_STREAMS = NVTX and os.environ.get("DYNO_LEAN_GLM_GRAPH_LAUNCH_STREAMS") == "1"
NATIVE_TRANSFERS = ENABLED and os.environ.get("DYNO_LEAN_GLM_NATIVE_TRANSFERS") == "1"
FIRST_TOKEN = os.environ.get("DYNO_LEAN_GLM_FIRST_TOKEN") == "1" and bool(SCOPE)
STRIDE = int(os.environ.get("DYNO_LEAN_GLM_PREFILL_STRIDE", "8")) if ENABLED else 8
FIRST_TOKEN_STRIDE = int(os.environ.get("DYNO_LEAN_GLM_FIRST_TOKEN_STRIDE", "8")) if FIRST_TOKEN else 8
RESPONSE_GATHER = FIRST_TOKEN and os.environ.get("DYNO_LEAN_GLM_FIRST_TOKEN_RESPONSE_GATHER") == "1"
RANK_TIMING_DIRECTORY = os.environ.get("DYNO_LEAN_GLM_RANK_TIMING_DIR") if RESPONSE_GATHER else None
RANK_TIMING_ROW = Struct("<QQQQ")
RECEIVE_STAGES = FIRST_TOKEN and os.environ.get("DYNO_LEAN_GLM_RECEIVE_STAGES") == "1"
RECEIVE_POLL_BRACKETS = RECEIVE_STAGES and os.environ.get("DYNO_LEAN_GLM_RECEIVE_POLL_BRACKETS") == "1"
HANDOFF_PHASES = RECEIVE_STAGES and os.environ.get("DYNO_LEAN_GLM_HANDOFF_PHASES") == "1"
EARLY_RECEIVE_MODE = os.environ.get("DYNO_LEAN_GLM_EARLY_RECEIVE_MODE") if HANDOFF_PHASES else None
PADDING_TRACE = HANDOFF_PHASES and os.environ.get("DYNO_LEAN_GLM_PADDING_TRACE") == "1"
PADDING_ELISION_MODE = os.environ.get("DYNO_LEAN_GLM_PADDING_ELISION_MODE") if PADDING_TRACE else None
IDLE_BATCH_MODE = os.environ.get("DYNO_LEAN_GLM_IDLE_BATCH_MODE") if RECEIVE_STAGES else None
if not 1 <= STRIDE <= 256 or not 1 <= FIRST_TOKEN_STRIDE <= 256:
    raise ValueError("GLM trace sample strides must be between 1 and 256")
WORKSPACE_STRIDE = 64
limit_env = "DYNO_LEAN_GLM_FIRST_TOKEN_EVENT_LIMIT" if FIRST_TOKEN else "DYNO_LEAN_GLM_PREFILL_EVENT_LIMIT"
EVENT_LIMIT = int(os.environ.get(limit_env, "100000")) if ENABLED or FIRST_TOKEN else 100_000
if not 1 <= EVENT_LIMIT <= 1_000_000:
    raise ValueError("GLM trace event limit must be between 1 and 1000000")
_lock = Lock()
_pid = None
_epoch = None
_rows = 0
_host = socket.gethostname() if ENABLED or FIRST_TOKEN else None


def _in_sample(native_id, stride=STRIDE):
    return blake2b(str(native_id).encode(), digest_size=1).digest()[0] < 256 // stride


def selected(native_id):
    return ENABLED and _in_sample(native_id)


def mark_pair_eligibility(plans, local_peer):
    """Record only the result of the staged mover's eligibility checks."""
    for index, (group, geometry) in enumerate(plans):
        if group is None:
            continue
        eligible = False
        if geometry is not None and index + 1 < len(plans):
            following, next_geometry = plans[index + 1]
            if (following is not None and next_geometry is not None and
                    group["peer"] != local_peer and following["peer"] not in (local_peer, group["peer"])):
                owner, spans = geometry
                next_owner, next_spans = next_geometry
                if owner != next_owner:
                    ordered = sorted(spans + next_spans)
                    eligible = all(end <= next_start for (_, end), (next_start, _) in zip(ordered, ordered[1:]))
        group["nextPairEligible"] = eligible


def emit(event, **fields):
    global _pid, _epoch, _rows
    if not (ENABLED or FIRST_TOKEN):
        return
    with _lock:
        pid = os.getpid()
        if pid != _pid:
            _pid, _epoch, _rows = pid, time_ns(), 0
        if _rows > EVENT_LIMIT:
            return
        if _rows == EVENT_LIMIT:
            event, fields = "limit", {}
        _rows += 1
        row = {"schemaVersion": 1, "event": event, "scope": SCOPE, "hostname": _host,
               "pid": _pid, "processEpoch": _epoch, "sequence": _rows, **fields}
        if ENABLED and _rows == 1:
            row["prefillMonotonicClock"] = _clock_scope()
    logger.info(MARKER + json.dumps(row, separators=(",", ":")))


def rpc(request_id, client_id, trace_headers):
    headers = trace_headers or {}
    emit("rpc", requestId=request_id, clientId=int(client_id),
         traceparent=headers.get("traceparent"), timestampNs=monotonic_ns())


def _clock_scope():
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return f"{_host}/{boot}/{os.readlink('/proc/self/ns/time')}"
    except OSError:
        return None


FIRST_TOKEN_CLOCK = _clock_scope() if FIRST_TOKEN else None


def first_token_context_result(client_id, params):
    tokens = params.first_gen_tokens or ()
    if len(tokens) == 1:
        emit("firstTokenContextResult", clientId=int(client_id), contextId=str(params.req_id),
             tokenId=int(tokens[0]), clock=FIRST_TOKEN_CLOCK, timestampNs=monotonic_ns())


def first_token_imported(req, tokens):
    if req.py_client_id is None or len(tokens) != 1 or not _in_sample(int(req.py_client_id), FIRST_TOKEN_STRIDE):
        return
    emit("firstTokenImport", clientId=int(req.py_client_id), nativeId=int(req.request_id),
         tokenId=int(tokens[0]), contextId=str(req.context_phase_params.req_id),
         clock=FIRST_TOKEN_CLOCK, timestampNs=monotonic_ns())


def first_token_response_prepared(executor, req, response):
    context = req.context_phase_params
    if (context is None or len(context.first_gen_tokens or ()) != 1 or req.is_child
            or req.py_client_id is None or response.client_id != req.py_client_id
            or response.request_id != req.py_request_id or not _in_sample(req.py_client_id, FIRST_TOKEN_STRIDE)):
        return
    pending = executor.__dict__.setdefault("_dyno_prepared_first_tokens", {})
    if len(pending) >= 4096:
        emit("limit")
        return
    pending[id(response)] = (response, {
        "clientId": int(req.py_client_id), "nativeId": int(req.request_id), "contextId": str(context.req_id),
        "tokenId": int(context.first_gen_tokens[0]), "preparedNs": monotonic_ns(),
        "rank": executor.dist.rank, "iteration": executor.iter_counter, "clock": FIRST_TOKEN_CLOCK,
    })


def first_token_pending_transfer(executor, responses):
    pending = getattr(executor, "_dyno_prepared_first_tokens", None)
    if not pending:
        return
    when = monotonic_ns()
    for _, response in responses:
        if (match := pending.get(id(response))) and match[0] is response:
            match[1]["transferQueue"] = {"queuedNs": when}


def first_token_transfer_merged(executor, responses, terminations):
    pending = getattr(executor, "_dyno_prepared_first_tokens", None)
    if not pending and not RANK_TIMING_DIRECTORY:
        return
    when = monotonic_ns()
    if RANK_TIMING_DIRECTORY:
        executor._dyno_rank_merge = (int(executor.iter_counter), when)
    if not pending:
        return
    counts = {}
    for request_id, _ in responses:
        counts[request_id] = counts.get(request_id, 0) + 1
    terminating = {request.py_request_id for request in terminations}
    for request_id, response in responses:
        match = pending.get(id(response))
        if match and match[0] is response and (queue := match[1].get("transferQueue")) and "mergedNs" not in queue:
            queue["mergedNs"] = when
            queue["selectiveEligible"] = (counts[request_id] == 1 and request_id not in terminating
                                          and executor._merged_transfer_flush is None and not executor._stage_responses
                                          and response.result is not None and not response.result.is_final)


def first_token_gather_started(executor, responses):
    pending = getattr(executor, "_dyno_prepared_first_tokens", {})
    if not pending and not RANK_TIMING_DIRECTORY:
        return None
    tracked = []
    for _, response in responses:
        if match := pending.pop(id(response), None):
            original, fields = match
            if original is response:
                tracked.append(fields)
    if not tracked and not RANK_TIMING_DIRECTORY:
        return None
    mode = "local"
    if executor.enable_attention_dp and executor.dist.world_size != 1:
        mode = "all-gather" if executor.gather_all_responses else "tp-gather"
    return monotonic_ns(), mode, tracked


def first_token_gather_finished(executor, capture, ordinal=None):
    if capture is not None:
        start, mode, tracked = capture
        done = monotonic_ns()
        for fields in tracked:
            emit("firstTokenResponseGather", **fields, gatherStartNs=start, timestampNs=done, mode=mode,
                 **({"gatherOrdinal": ordinal} if ordinal is not None else {}))
        if RANK_TIMING_DIRECTORY and ordinal is not None:
            rank_gather_wait(executor, ordinal, start)


def rank_gather_wait(executor, ordinal, start):
    mark = executor.__dict__.pop("_dyno_rank_merge", None)
    if mark is None or mark[0] != executor.iter_counter or mark[1] > start or ordinal > 2_000_000:
        return
    tape = getattr(executor, "_dyno_rank_tape", None)
    if tape is False:
        return
    try:
        if tape is None:
            directory = Path(RANK_TIMING_DIRECTORY)
            directory.mkdir(parents=True, exist_ok=True)
            rank = int(executor.dist.rank)
            filename = f"rank-{rank:02d}-{_host}-{os.getpid()}.bin"
            tape = (directory / filename).open("xb", buffering=65_536)
            executor._dyno_rank_tape = tape
            atexit.register(tape.close)
            emit("firstTokenRankTimingTape", rank=rank, filename=filename, format=2, clock=FIRST_TOKEN_CLOCK)
        tape.write(RANK_TIMING_ROW.pack(ordinal, mark[0], mark[1], start))
    except OSError:
        executor._dyno_rank_tape = False
        emit("firstTokenRankTimingLost", rank=int(executor.dist.rank))


def first_token_gather_ordinal(executor):
    # The c640 recipe is one 32-rank TP world. Other topologies have no owner witness.
    if executor.dist.world_size != 32:
        return None
    if not hasattr(executor, "_dyno_gather_ordinal"):
        if tuple(executor.dist.mapping.tp_group) != tuple(range(32)):
            return None
        executor._dyno_gather_ordinal = 0
    executor._dyno_gather_ordinal += 1
    return executor._dyno_gather_ordinal


def first_token_gather_owners(executor, ordinal, contributions):
    if getattr(executor, "_dyno_gather_owner_gap", False):
        return
    if (not isinstance(contributions, (list, tuple)) or len(contributions) != 32
            or any(not isinstance(part, (list, tuple)) for part in contributions)):
        executor._dyno_gather_owner_gap = True
        emit("firstTokenGatherOwnersGap", gatherOrdinal=ordinal)
        return
    seen = executor.__dict__.setdefault("_dyno_gather_seen_requests", set())
    first = {}
    for rank, part in enumerate(contributions):
        for request_id, response in part:
            native = int(request_id)
            if native < 0 or native in seen:
                continue
            ranks, clients = first.setdefault(native, ([], set()))
            ranks.append(rank)
            client_id = response.client_id
            if client_id is not None and int(client_id) >= 0 and _in_sample(int(client_id), FIRST_TOKEN_STRIDE):
                clients.add(int(client_id))
    if len(seen) + len(first) > EVENT_LIMIT:
        emit("limit")
        return
    seen.update(first)
    owners = [{"nativeId": native, "clientId": client, "ranks": ranks}
              for native, (ranks, clients) in first.items() for client in sorted(clients)]
    if owners:
        emit("firstTokenGatherOwners", gatherOrdinal=ordinal, iteration=executor.iter_counter, world=32,
             owners=owners)


def first_token_receive_stage(event, req, **observation):
    if (not RECEIVE_STAGES or req.py_client_id is None or req.context_phase_params is None
            or not _in_sample(int(req.py_client_id), FIRST_TOKEN_STRIDE)):
        return
    emit(event, clientId=int(req.py_client_id), nativeId=int(req.request_id),
         contextId=str(req.context_phase_params.req_id), clock=FIRST_TOKEN_CLOCK, timestampNs=monotonic_ns(),
         **observation)


def receive_fetch_returned(req):
    if (req.py_client_id is not None and req.context_phase_params is not None
            and _in_sample(int(req.py_client_id), FIRST_TOKEN_STRIDE)):
        req.py_dyno_receive_poll = [monotonic_ns(), None, None, 0]


def receive_poll_completed(req, session):
    window = getattr(req, "py_dyno_receive_poll", None)
    if window is None:
        return session.is_completed()
    before = monotonic_ns()
    complete = session.is_completed()
    if window[1] is None:
        window[1] = before
    window[3] += 1
    if complete:
        after = monotonic_ns()
        req.py_dyno_receive_poll = None
        first_token_receive_stage("firstTokenReceivePollBracket", req, fetchReturnedNs=window[0],
                                  firstPollBeforeNs=window[1], lastPendingBeforeNs=window[2],
                                  completedPollBeforeNs=before, completedPollAfterNs=after, polls=window[3])
    else:
        window[2] = before
    return complete


def probe_early_receive(requests):
    label = Path(EARLY_RECEIVE_MODE).read_text().strip()
    arm, separator, _ = label.partition(":")
    if not separator or arm not in ("stock", "early"):
        raise ValueError("invalid early receive trial arm")
    emit("genBeforeForward", arm=label, clock=FIRST_TOKEN_CLOCK,
         nativeIds=[int(req.request_id) for req in requests])
    return arm == "early"


def padding_forward_start(executor, batch):
    requests = list(batch.all_requests())
    emit("adpForwardStart", iteration=executor.iter_counter, rank=executor.dist.rank,
         world=executor.dist.world_size, clock=FIRST_TOKEN_CLOCK, timestampNs=monotonic_ns(),
         rows=len(requests), realRows=sum(not request.is_attention_dp_dummy for request in requests))


def padding_forward_end(executor):
    emit("adpForwardPassEnd", iteration=executor.iter_counter, rank=executor.dist.rank,
         world=executor.dist.world_size, clock=FIRST_TOKEN_CLOCK, timestampNs=monotonic_ns())


def padding_elision_arm():
    arm, separator, block = Path(PADDING_ELISION_MODE).read_text().strip().partition(":")
    if block == "primer" and arm == "stock":
        return 0
    prefix, marker, index = block.rpartition("b")
    if (not separator or arm not in ("stock", "skip") or not marker or index not in "01234567"
            or len(index) != 1 or prefix not in (f"{arm}-", f"{arm}-warm-")):
        raise ValueError("invalid padding elision trial arm")
    return 4 * (int(index) + 1) + 2 * prefix.endswith("warm-") + int(arm == "skip")


def padding_elision_vote(executor, batch, requests, pending, arm, skip):
    emit("adpElisionVote", iteration=executor.iter_counter, rank=executor.dist.rank,
         world=executor.dist.world_size, clock=FIRST_TOKEN_CLOCK, timestampNs=monotonic_ns(), arm=arm, skipped=skip,
         state=dict(rows=len(requests), realRows=sum(not request.is_attention_dp_dummy for request in requests),
                    encoderRows=len(batch.encoder_requests), hasPendingDummy=pending is not None,
                    scheduledPendingDummy=any(req is pending for req in requests),
                    pendingGeneration=any(req is pending for req in batch.generation_requests),
                    preparedDummy=getattr(pending, 'py_seq_slot', None) is not None,
                    previousBatch=executor.previous_batch is not None))

def idle_batch_policy(items):
    if not (IDLE_BATCH_MODE and items and all(item.is_normal_request for item in items)):
        return None
    label = Path(IDLE_BATCH_MODE).read_text().strip()
    arm, separator, _ = label.partition(":")
    if not separator or arm not in ("stock", "idle4"):
        raise ValueError("invalid idle batch trial arm")
    return label, 4 if arm == "idle4" else 0


def finish_idle_batch(items, policy):
    if policy is not None:
        arm, timeout = policy
        emit("idleGenBatch", arm=arm, timeoutMs=timeout, nativeIds=[item.id for item in items if item.is_normal_request])
    return items


class FirstTokenRpc:
    def __init__(self, request_id, client_id, traceparent, prefill):
        self.keys = dict(requestId=request_id, clientId=client_id, traceparent=traceparent, clock=FIRST_TOKEN_CLOCK)
        self.prefill = prefill
        self.engine_seen = False
        self.updates_after_first_token = 0
        self.format_input_ns = None
        self.format_done_ns = None
        self.token_seen = False
        self.text_seen = False

    def result(self, result):
        if self.prefill or self.token_seen:
            return
        self.format_done_ns = None
        if self.engine_seen:
            self.updates_after_first_token += 1
            self.format_input_ns = monotonic_ns()
            return
        for output in result.outputs:
            if output.index == 0 and output.token_ids:
                self.engine_seen = True
                self.format_input_ns = monotonic_ns()
                emit("firstTokenEngineResult", **self.keys, timestampNs=self.format_input_ns,
                     tokenId=int(output.token_ids[0]))
                return

    def formatted(self):
        if not self.token_seen and self.format_input_ns is not None:
            self.format_done_ns = monotonic_ns()

    def before_yield(self, response, holdback=None):
        if self.prefill:
            if self.token_seen or not response.HasField("prefill_ready"):
                return
            self.token_seen = True
            session = response.prefill_ready.kv_session
            values = session.attributes_struct.fields.get("first_gen_tokens")
            members = list(values.list_value.values) if values is not None else []
            first = (int(members[0].number_value) if len(members) == 1 and
                     members[0].WhichOneof("kind") == "number_value" else None)
            native_session = session.attributes_struct.fields.get("disagg_request_id")
            native_id = native_session.string_value if native_session is not None else session.session_id
            emit("firstTokenHandoff", **self.keys, timestampNs=monotonic_ns(),
                 tokenId=first, contextId=session.session_id, nativeContextId=native_id)
            return
        if ((self.token_seen and self.text_seen) or not response.HasField("token") or
                response.token.output_index != 0):
            return
        output = response.token
        if not self.token_seen and output.tokens:
            self.token_seen = True
            formatter = {} if self.format_done_ns is None else {
                "formatter": {"inputNs": self.format_input_ns, "doneNs": self.format_done_ns,
                              "laterEngineUpdates": self.updates_after_first_token}}
            emit("firstTokenRpcYield", **self.keys, timestampNs=monotonic_ns(), tokenId=int(output.tokens[0].token_id),
                 carriesText=bool(output.text), holdbackTokens=holdback, laterEngineUpdates=self.updates_after_first_token,
                 **formatter)
        if not self.text_seen and output.text:
            self.text_seen = True
            emit("firstTokenRpcText", **self.keys, timestampNs=monotonic_ns(), carriesTokenIds=bool(output.tokens))


def first_token_rpc(request_id, client_id, trace_headers, params, *, received_at):
    if params is None or params.request_type not in ("context_only", "generation_only"):
        return None
    traceparent = (trace_headers or {}).get("traceparent")
    if not traceparent:
        return None
    prefill = params.request_type == "context_only"
    client_id = int(client_id)
    if not prefill and not _in_sample(client_id, FIRST_TOKEN_STRIDE):
        return None
    probe = FirstTokenRpc(request_id, client_id, traceparent, prefill)
    if not prefill:
        tokens = params.first_gen_tokens or []
        native_id = params.disagg_request_id if params.disagg_request_id is not None else params.ctx_request_id
        emit("firstTokenHandoffReceive", **probe.keys, timestampNs=received_at,
             tokenId=int(tokens[0]) if len(tokens) == 1 else None,
             contextId=str(params.ctx_request_id) if params.ctx_request_id is not None else None,
             nativeContextId=str(native_id) if native_id is not None else None)
    return probe


def context_rows(scheduled):
    return [{"nativeId": int(req.request_id), "clientId": int(req.py_client_id)}
            for req in scheduled.context_requests if req.is_first_context_chunk and not req.is_dummy
            and req.py_client_id is not None and selected(int(req.request_id))]


def scheduled(executor, batch):
    if rows := context_rows(batch):
        emit("scheduled", rank=executor.global_rank, iteration=executor.iter_counter,
             timestampNs=monotonic_ns(), requests=rows)


def workspace_sample(executor):
    return ENABLED and not executor.is_warmup and executor.iter_counter % WORKSPACE_STRIDE == 0


def workspace(executor, candidates, admitted, generation):
    # Read the native workspace gate while the dropped chunks still carry their prior size.
    contexts = [
        {"nativeId": int(req.request_id), "clientId": int(req.py_client_id) if req.py_client_id is not None else None,
         "attended": executor._context_attended_kv_len(req),
         "estimatedCompute": executor._compute_scheduled_tokens([req], [])}
        for req in candidates
    ]
    emit("workspace", rank=executor.global_rank, iteration=executor.iter_counter,
         timestampNs=monotonic_ns(), workspaceCap=executor._get_ctx_mla_kv_len_cap(),
         tokenBudget=executor.max_num_tokens, generationEstimate=executor._compute_scheduled_tokens([], generation),
         candidates=contexts, admitted=[int(req.request_id) for req in admitted])


def forward_marker(executor):
    return f"{NS_RANGE}/{SCOPE}/{os.getpid()}/{executor.global_rank}/{executor.iter_counter}/{monotonic_ns()}"


@contextmanager
def executor_ordering_wait(executor, batch):
    if not GRAPH_LAUNCH_STREAMS or not context_rows(batch):
        yield None
        return
    from torch.cuda import nvtx
    from tensorrt_llm.dyno_lean_glm_graph_launch_marker import ORDERING_WAIT_PREFIX

    marker = forward_marker(executor)
    with nvtx.range(ORDERING_WAIT_PREFIX + marker):
        yield marker


@contextmanager
def forward(executor, batch, ordering_marker=None):
    rows = context_rows(batch)
    sampled_workspace = bool(batch.context_requests) and workspace_sample(executor)
    if not rows and not sampled_workspace:
        yield
        return
    if sampled_workspace:
        emit("workspaceForward", rank=executor.global_rank, iteration=executor.iter_counter,
             timestampNs=monotonic_ns(), issued=[int(req.request_id) for req in batch.context_requests])
    if not rows:
        yield
        return
    marker = None
    enclosing = nullcontext()
    graph_replays = nullcontext()
    if NVTX:
        from torch.cuda import nvtx

        marker = ordering_marker or forward_marker(executor)
        enclosing = nvtx.range(marker)
    if GRAPH_LAUNCH_STREAMS:
        import torch
        from tensorrt_llm.dyno_lean_glm_graph_launch_marker import mark_graph_replays

        graph_replays = mark_graph_replays(torch)
    with graph_replays:
        tid, started = get_native_id(), monotonic_ns()
        marker_pushed = None
        try:
            with enclosing:
                if marker is not None:
                    marker_pushed = monotonic_ns()
                yield
        finally:
            # Keep logging outside the measured range and preserve the pre-forward host timestamp.
            emit("forward", rank=executor.global_rank, iteration=executor.iter_counter,
                 timestampNs=started, threadId=tid, marker=marker, markerPushedNs=marker_pushed, requests=rows)
