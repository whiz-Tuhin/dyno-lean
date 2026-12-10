"""Build the trace-only overlay for the TensorRT-LLM image used in GLM c640."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from .qualify_glm_nixl_descriptor_drain import MOVER_SHA256
from .vllm_nixl_receive_probe import patch_source


REVISION = "095d87ef8f5402c8e436749da04f4b0d28d086bd"
EXECUTOR = "tensorrt_llm/_torch/pyexecutor/py_executor.py"
ADAPTER = "tensorrt_llm/_torch/pyexecutor/kv_pool_adapter.py"
CONNECTOR = "tensorrt_llm/_torch/pyexecutor/connectors/kv_pool/__init__.py"
GRPC = "tensorrt_llm/grpc/openengine/servicer.py"
TRANSCEIVER = "tensorrt_llm/_torch/disaggregation/transceiver.py"
TRANSCEIVER_SHA256 = "13e7e0212327f053b8bc394e0aab8af8a23f6fee04cc351a012ebf3fc2e2ee92"
COORDINATOR = "tensorrt_llm/_torch/disaggregation/orchestration/coordinator.py"
COORDINATOR_SHA256 = "f95e7f50415b6fad1245d7960c8931a4f745b0d9f2a71efab8a4fc44dd1ea187"
REQUEST_QUEUE = "tensorrt_llm/_torch/pyexecutor/executor_request_queue.py"
REQUEST_QUEUE_SHA256 = "e02c6a90d458b707af12b64f2789804ff680c18115f7146a358055bc9688b1c1"
RESULT = "tensorrt_llm/executor/result.py"
RESULT_SHA256 = "64d4636b914ade9bf04179125046b4628bfa391160112e59e61a01b859f87257"
PROBE = "tensorrt_llm/dyno_lean_glm_prefill.py"
GRAPH_LAUNCH_PROBE = "tensorrt_llm/dyno_lean_glm_graph_launch_marker.py"
MOVER = "kv_pool/mover/nixl.py"
TRANSFER_ENV = "DYNO_LEAN_GLM_NATIVE_TRANSFERS"
FIRST_TOKEN_ENV = "DYNO_LEAN_GLM_FIRST_TOKEN"
RESPONSE_GATHER_ENV = "DYNO_LEAN_GLM_FIRST_TOKEN_RESPONSE_GATHER"
RANK_TIMING_ENV = "DYNO_LEAN_GLM_RANK_TIMING_DIR"
RANK_TIMING_DIRECTORY = "/logs/dyno-lean-first-token-ranks"
RECEIVE_STAGES_ENV = "DYNO_LEAN_GLM_RECEIVE_STAGES"
FIRST_TOKEN_DEPENDENCIES = {
    "streaming.py": "e5e76917cd633661420cabffc08d2a1c09c70ce74025e725c041c9716bef3c62",
    "formatting.py": "f963631b42ffd63b712498c57de43f9b59dfd723a0ff0eac8d7fe5d934b35715",
    "disagg.py": "3d743f8c94411ee2b55ab0777739689afc11f2515c7baaed6e9d650d5b5db097",
}
SOURCES = {
    EXECUTOR: "5d017565f398696f7faae38bfa34092d6938e4f69cb6980d4cf0636ec5d2462c",
    ADAPTER: "a543f231732cfbdc39e499f94e365c486a815ccfc91576e2fb3f668bc1a367be",
    CONNECTOR: "424a7d3833f87a804ccf2c4abe7f95f102ded57c91cae49737617e196e688238",
    GRPC: "1068a80fdc7a36a686ffe3746f1c4c4bcd1c7e9569a0bb4169fa43044f2feb7f",
}
TRACE_IMPORT = "from tensorrt_llm import dyno_lean_glm_prefill as dyno_trace\n"
LOGGER = "from tensorrt_llm.logger import logger\n"
FORWARD = ("                outputs = forward(scheduled_requests, self.resource_manager,\n"
           "                                  new_tensors_device, cache_indirection_buffer)")
ORDERING_WAIT = ("            if not self._loop_on_execution_stream:\n"
                 "                self._stream_ordering_events[0].record(current_cuda_stream())\n"
                 "                self.execution_stream.wait_event(\n"
                 "                    self._stream_ordering_events[0])\n"
                 "            self._attach_encoder_output_to_execution_stream(scheduled_requests)")
SCHEDULED = "        return scheduled_batch, iter_stats"
WORKSPACE_GATE = ("        scheduled_context_requests = self._cap_context_by_total_kv_len(\n"
                  "            scheduled_context_requests)")
RPC = "        local_request.bind_engine(result_handle)"
RPC_SUBMIT = "        try:\n            result_handle = self._llm.generate_async("
RPC_FORMAT = "                responses = _format_result(result, format_state)"
RPC_YIELD = "                    watchdog.pending()\n                    yield resp\n                    watchdog.delivered()"
IMPORT_TOKEN = "            _import_first_gen_tokens(req, beam_width)"
CONTEXT_RESULT = '                # Use `replace` to preserve things like `mrope_position_ids_handle` and'
FIRST_TOKEN_RESULT_PATCHES = (
    ("from ..logger import logger\n", "from ..logger import logger\n" + TRACE_IMPORT),
    (CONTEXT_RESULT, "                if dyno_trace.FIRST_TOKEN and remote_tail_start is None:\n"
                     "                    dyno_trace.first_token_context_result(self.id, context_phase_params)\n"
                     + CONTEXT_RESULT),
)
FIRST_TOKEN_GRPC_PATCHES = (
    (RPC_SUBMIT, "        received_at = dyno_trace.monotonic_ns() if dyno_trace.FIRST_TOKEN else None\n" + RPC_SUBMIT),
    (RPC, RPC + "\n        first_token = (dyno_trace.first_token_rpc(\n"
                "            request_id, result_handle.request_id, trace_headers, disaggregated_params, received_at=received_at\n"
                "        ) if dyno_trace.FIRST_TOKEN else None)"),
    (RPC_FORMAT, "                if first_token is not None:\n                    first_token.result(result)\n"
                 + RPC_FORMAT + "\n                if first_token is not None:\n                    first_token.formatted()"),
    (RPC_YIELD, "                    if first_token is not None:\n"
                "                        first_token.before_yield(resp, format_state.token_holdback)\n" + RPC_YIELD),
)
FIRST_TOKEN_EXECUTOR_PATCH = (IMPORT_TOKEN, IMPORT_TOKEN + "\n            if dyno_trace.FIRST_TOKEN:\n"
                                                          "                dyno_trace.first_token_imported(req, first_gen_tokens)")
FIRST_TOKEN_RESPONSE = "                new_responses.append((req.py_request_id, response))"
FIRST_TOKEN_TRANSFER_QUEUE = "            self._pending_transfer_responses.extend(new_responses)\n"
FIRST_TOKEN_TRANSFER_MERGE = "            if self._merged_transfer_flush is None:\n"
GATHER_INPUT = "        responses = list(responses)\n"
GATHER_TP = "                responses_list = self.dist.tp_gather(responses)\n"
GATHER_OUTPUT = "                    responses = gather_responses\n"
FIRST_TOKEN_GATHER_PATCHES = (
    (FIRST_TOKEN_RESPONSE, FIRST_TOKEN_RESPONSE + "\n                if dyno_trace.RESPONSE_GATHER:\n"
                           "                    dyno_trace.first_token_response_prepared(self, req, response)"),
    (FIRST_TOKEN_TRANSFER_QUEUE, FIRST_TOKEN_TRANSFER_QUEUE + "            if dyno_trace.RESPONSE_GATHER:\n"
     "                dyno_trace.first_token_pending_transfer(self, new_responses)\n"),
    (FIRST_TOKEN_TRANSFER_MERGE, "            if dyno_trace.RESPONSE_GATHER:\n"
     "                dyno_trace.first_token_transfer_merged(self, responses, requests_to_terminate)\n"
     + FIRST_TOKEN_TRANSFER_MERGE),
    (GATHER_INPUT, GATHER_INPUT + "        first_token_gather = (dyno_trace.first_token_gather_started(self, responses)\n"
                                 "                              if dyno_trace.RESPONSE_GATHER else None)\n"
                                 "        first_token_ordinal = None\n"),
    (GATHER_TP, "                if dyno_trace.RESPONSE_GATHER:\n"
                "                    first_token_ordinal = dyno_trace.first_token_gather_ordinal(self)\n"
                + GATHER_TP),
    (GATHER_OUTPUT, GATHER_OUTPUT + "        if first_token_gather is not None:\n"
                                   "            dyno_trace.first_token_gather_finished(self, first_token_gather, first_token_ordinal)\n"
                                   "        if first_token_ordinal is not None and self.dist.rank == 0:\n"
                                   "            dyno_trace.first_token_gather_owners(self, first_token_ordinal, responses_list)\n"),
)
SCHEDULE_RECEIVES = "        completed_receives = self.disagg.completed_gen_receives(scheduled_batch)"
RECEIVE_FETCH = "            fetches.fetch(extent, expected_write_bytes=paged_bytes + state_bytes)\n        except Exception:"
RECEIVE_LOCAL_READY = "        local_completed, local_failed = self._collect_done(self._recv_sessions, self._recv_reqs)"
RECEIVE_LOCAL = "            elif result == WaitResult.COMPLETED:\n                req = self._recv_reqs[rid]"
RECEIVE_COMPLETE_STATE = "            req.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE\n"
RECEIVE_PUBLISHED = RECEIVE_COMPLETE_STATE + "            del self._recv_reqs[rid]"
TRANSCEIVER_RECEIVE_PATCHES = (
    ("from tensorrt_llm import logger\n", "from tensorrt_llm import logger\n" + TRACE_IMPORT),
    (RECEIVE_FETCH, "            dyno_trace.first_token_receive_stage('firstTokenReceivePosted', req)\n" + RECEIVE_FETCH),
    (RECEIVE_LOCAL_READY, RECEIVE_LOCAL_READY + "\n        if dyno_trace.RECEIVE_STAGES:\n"
                          "            for rid in local_completed:\n"
                          "                dyno_trace.first_token_receive_stage('firstTokenLocalReady', self._recv_reqs[rid])"),
    (RECEIVE_LOCAL, RECEIVE_LOCAL + "\n                dyno_trace.first_token_receive_stage('firstTokenLocalComplete', req)"),
    (RECEIVE_PUBLISHED, RECEIVE_COMPLETE_STATE + "            dyno_trace.first_token_receive_stage(\n"
                                                "                'firstTokenReceivePublished', req)\n"
                                                "            del self._recv_reqs[rid]"),
)
RECEIVE_POLL_SCAN = "        for rid, session in sessions.items():\n            if session.is_completed():"
RECEIVE_POLL_WINDOW = (
    ("            fetches.fetch(extent, expected_write_bytes=paged_bytes + state_bytes)\n        except Exception:",
     "            fetches.fetch(extent, expected_write_bytes=paged_bytes + state_bytes)\n"
     "            if dyno_trace.RECEIVE_POLL_BRACKETS:\n"
     "                dyno_trace.receive_fetch_returned(req)\n"
     "        except Exception:"),
    (RECEIVE_POLL_SCAN, "        for rid, session in sessions.items():\n"
     "            if dyno_trace.RECEIVE_POLL_BRACKETS and sessions is self._recv_sessions:\n"
     "                is_completed = dyno_trace.receive_poll_completed(reqs.get(rid), session)\n"
     "            else:\n"
     "                is_completed = session.is_completed()\n"
     "            if is_completed:"),
)
ACTIVATION = "        self.active_requests.extend(validated_requests)"
GEN_ADMISSION = "        if not admitted:\n            return\n        if defer and self._is_kv_manager_v2 and uses_async_gen_transfer():"
GEN_START = "            self._transceiver.request_and_receive_async(req)"
PEER_OPEN = "        fetches = self._open_peer_source(req)\n        # Claimed to be transferring"
BEFORE_FORWARD = "                        self._stage_mark('pre_forward')"
AFTER_FORWARD_PASS = "                self._stage_mark('tail')"
QUEUE_GATHER = "            batch_sizes = self.dist.tp_cp_allgather_int64(\n                [scheduled_batch.batch_size])[:, 0]"
PADDING_VOTE = """            if (dyno_trace.PADDING_ELISION_MODE and self.dist.world_size == 2
                    and self.dist.pp_size == 1 and self.dist.cp_size == 1
                    and self._is_kv_manager_v2 and self.kv_connector_manager is None
                    and not self.disable_overlap_scheduler
                    and not self.is_warmup and not self.is_benchmark_disagg):
                requests = scheduled_batch.all_requests()
                pending = self._pending_adp_dummy_request
                fresh_dummy_only = (pending is not None and len(requests) == 1
                                    and requests[0] is pending and pending.is_attention_dp_dummy
                                    and len(scheduled_batch.generation_requests) == 1
                                    and getattr(pending, 'py_seq_slot', None) is None
                                    and not scheduled_batch.encoder_requests and self.previous_batch is None)
                # Rank zero selects the treatment in the vote all ranks already share.
                # Arm-file switches between blocks cannot split the forward decision.
                arm = (dyno_trace.padding_elision_arm() if self.dist.rank == 0 and fresh_dummy_only else 0)
                votes = self.dist.tp_cp_allgather_int64(
                    [scheduled_batch.batch_size, int(fresh_dummy_only), arm]).tolist()
                if votes[0][2] and all(total == 1 and fresh for total, fresh, _ in votes):
                    skip = bool(votes[0][2] & 1)
                    dyno_trace.padding_elision_vote(self, scheduled_batch, requests, pending, votes[0][2], skip)
                    # The normal veto path rolls back growth and the freshly allocated dummy.
                    if skip:
                        return False, False
                return all(total > 0 for total, _, _ in votes), scheduled_batch.batch_size > 0
"""
DEFERRED_SIGNATURE = ('    @nvtx_range("start_deferred_gen_receives")\n'
                      '    def start_deferred_gen_receives(self, wait_all: bool = True) -> None:')
DEFERRED_EMPTY = "        if not self._deferred_gen_receives:\n            return\n        deferred, self._deferred_gen_receives = self._deferred_gen_receives, []"
DEFERRED_START = "        self._started_gen_receives.update((req.py_request_id, req) for req in admitted)\n        self._start_gen_receives(admitted)\n\n    def _wait_gen_receive_ready"
REAP_AT_START = "        self._stamp_gen_transfer_start(admitted)\n        self.reap_gen_receives(0)\n\n    def _align_sync_receive"
EARLY_RECEIVE_PATCHES = (
    (DEFERRED_SIGNATURE, DEFERRED_SIGNATURE.replace("wait_all: bool = True)",
                                                   "wait_all: bool = True, *, before_forward=False)")),
    (DEFERRED_EMPTY, DEFERRED_EMPTY.replace("        deferred,", "        if before_forward:\n"
                     "            if not (self._post_ready_gen_receives_first and\n"
                     "                    getattr(self._transceiver, '_gen_need_sync', None) is False):\n"
                     "                return\n"
                     "            if not dyno_trace.probe_early_receive(self._deferred_gen_receives):\n"
                     "                return\n        deferred,")),
    (DEFERRED_START, DEFERRED_START.replace("        self._start_gen_receives(admitted)",
                     "        if before_forward:\n"
                     "            for req in admitted:\n"
                     "                dyno_trace.first_token_receive_stage('firstTokenGenEarlyFence', req)\n"
                     "        self._start_gen_receives(admitted, reap=not before_forward)")),
    ("    def _start_gen_receives(self, admitted: List[LlmRequest]) -> None:",
     "    def _start_gen_receives(self, admitted: List[LlmRequest], *, reap=True) -> None:"),
    (REAP_AT_START, REAP_AT_START.replace("        self.reap_gen_receives(0)",
                                        "        if reap:\n            self.reap_gen_receives(0)")),
)


def handoff_phase_patch(source):
    marker = "dyno_trace.first_token_receive_stage"
    if source == EXECUTOR:
        return ((ACTIVATION, ACTIVATION + "\n        if dyno_trace.HANDOFF_PHASES:\n"
                        "            for req in validated_requests:\n"
                        f"                {marker}('firstTokenGenActivated', req)"),)
    if source == TRANSCEIVER:
        return ((PEER_OPEN, "        if dyno_trace.HANDOFF_PHASES:\n"
                           f"            {marker}('firstTokenGenPeerOpen', req)\n" + PEER_OPEN),)
    return ((LOGGER, LOGGER + TRACE_IMPORT),
            (GEN_ADMISSION, GEN_ADMISSION.replace("        if defer and", "        if dyno_trace.HANDOFF_PHASES:\n"
                              "            for req in admitted:\n"
                              f"                {marker}('firstTokenGenAdmitted', req)\n"
                              "        if defer and")),
            ("        for req in admitted:\n" + GEN_START, "        for req in admitted:\n"
             "            if dyno_trace.HANDOFF_PHASES:\n"
             f"                {marker}('firstTokenGenReleased', req)\n" + GEN_START),
            ("            del self._unpublished_gen_receives[request_id]\n" + GEN_START,
             "            del self._unpublished_gen_receives[request_id]\n"
             "            if dyno_trace.HANDOFF_PHASES:\n"
             f"                {marker}('firstTokenGenReleased', req)\n" + GEN_START))


FETCH_QUEUE = '            if idle_tick is not None:\n                fetch_kwargs["idle_tick"] = idle_tick'
BATCH_WAIT = ('        if not wait_for_batch or self.batch_wait_timeout_ms == 0:\n            return items\n\n'
              '        if len(items) >= self.max_batch_size:\n            return items\n\n'
              '        deadline = time.monotonic() + self.batch_wait_timeout_ms / 1000.0')
QUEUE_PATCHES = (
    ("from .llm_request import ExecutorRequest\n", "from .llm_request import ExecutorRequest\n" + TRACE_IMPORT),
    ("        wait_for_batch: bool = True,\n", "        wait_for_batch: bool = True,\n        idle_batch_trial: bool = False,\n"),
    (BATCH_WAIT, "        policy = (dyno_trace.idle_batch_policy(items) if idle_batch_trial and wait_for_batch else None)\n"
                 "        timeout_ms = self.batch_wait_timeout_ms if policy is None else policy[1]\n"
                 "        if not wait_for_batch or timeout_ms == 0 or len(items) >= self.max_batch_size:\n"
                 "            return dyno_trace.finish_idle_batch(items, policy)\n\n"
                 "        deadline = time.monotonic() + timeout_ms / 1000.0"),
    ("                items.append(item)\n            except queue.Empty:\n                break\n\n        return items",
     "                items.append(item)\n                if policy is not None and not item.is_normal_request:\n"
     "                    break\n            except queue.Empty:\n                break\n\n"
     "        return dyno_trace.finish_idle_batch(items, policy)"),
)
SLOT_WAIT = "                ready.synchronize()\n                t0 = time.monotonic()"
POOL_READ = "                nbytes = self._read(grant, dst)"
PEER_GROUP_START = "                t0 = time.monotonic()\n                if r == me:"
PEER_GROUP_END = "                part[where][0] += nbytes"
REMOTE_MOVE = "                    nbytes = self.mover.move(READ, self.gpu, dst[idx], layout, slot[idx], info=info)"
POOL_PUBLISH = "                    self._load_done[rid] = failed\n                    s = self._stats"
POOL_LOOKUP = "        grant = pool.acquire(keys[first:last])"

PATCHES = {
    GRPC: ((LOGGER, LOGGER + TRACE_IMPORT),
           (RPC, RPC + "\n        if dyno_trace.ENABLED and format_state.is_context_only:\n"
                       "            dyno_trace.rpc(request_id, result_handle.request_id, trace_headers)")),
    CONNECTOR: ((LOGGER, LOGGER + TRACE_IMPORT + "from time import monotonic_ns\n"),
                (POOL_LOOKUP, "        traced = dyno_trace.selected(int(request.request_id))\n"
                              "        lookup_started = monotonic_ns() if traced else None\n"
                              + POOL_LOOKUP + "\n"
                              "        if traced:\n"
                              "            dyno_trace.emit('lookup', nativeId=int(request.request_id),\n"
                              "                            clientId=int(request.py_client_id),\n"
                              "                            startedNs=lookup_started, timestampNs=monotonic_ns(),\n"
                              "                            grantedBlocks=int(grant.n) if grant else 0)")),
    EXECUTOR: ((LOGGER, LOGGER + TRACE_IMPORT),
               (WORKSPACE_GATE, "        workspace_candidates = (scheduled_context_requests\n"
                                "                                if scheduled_context_requests and "
                                "dyno_trace.workspace_sample(self) else None)\n"
                                + WORKSPACE_GATE + "\n"
                                "        if workspace_candidates is not None:\n"
                                "            dyno_trace.workspace(self, workspace_candidates, scheduled_context_requests,\n"
                                "                                 scheduler_output.generation_requests)"),
               (SCHEDULED, "        if dyno_trace.ENABLED:\n"
                           "            dyno_trace.scheduled(self, scheduled_batch)\n" + SCHEDULED),
               (FORWARD, "                if dyno_trace.ENABLED:\n"
                         "                    with dyno_trace.forward(self, scheduled_requests):\n"
                         "                        outputs = forward(scheduled_requests, self.resource_manager,\n"
                         "                                          new_tensors_device, cache_indirection_buffer)\n"
                         "                else:\n" + "\n".join("    " + line for line in FORWARD.splitlines()))),
    ADAPTER: (("from ...logger import logger\n", "from ...logger import logger\n" + TRACE_IMPORT),
              ("    def _read(self, grant, dst) -> int:",
               "    def _read(self, grant, dst, peer_groups=None) -> int:"),
              ("        info = {}\n        for r in np.unique(src).tolist():",
               "        info = {}\n"
               "        observed_pairs = [] if peer_groups is not None and dyno_trace.NATIVE_TRANSFERS else None\n"
               "        for r in np.unique(src).tolist():"),
              (PEER_GROUP_START, "                t0 = time.monotonic()\n"
                                 "                group_start = time.monotonic_ns() if peer_groups is not None else None\n"
                                 "                if r == me:"),
              (REMOTE_MOVE, "                    if peer_groups is not None and dyno_trace.NATIVE_TRANSFERS:\n"
                            "                        info['dyno_lean_transfer_windows'] = []\n" + REMOTE_MOVE),
              (PEER_GROUP_END, "                if peer_groups is not None:\n"
                               "                    observed = info.pop('dyno_lean_transfer_windows', None)\n"
                               "                    group = None\n"
                               "                    if nbytes:\n"
                               "                        group = dict(peer=int(r), tier='gpu' if k == ON_GPU else 'host',\n"
                               "                                     startNs=group_start, endNs=time.monotonic_ns(),\n"
                               "                                     bytes=int(nbytes), observedTransfers=observed)\n"
                               "                        peer_groups.append(group)\n"
                               "                    if observed_pairs is not None:\n"
                               "                        observed_pairs.append((group, info.pop('dyno_lean_pair_geometry', None)))\n"
                               + PEER_GROUP_END),
              ("        with self._lock:\n            s = self._stats\n            s.from_gpu_bytes",
               "        if observed_pairs is not None:\n"
               "            dyno_trace.mark_pair_eligibility(observed_pairs, me)\n"
               "        with self._lock:\n            s = self._stats\n            s.from_gpu_bytes"),
              ("    def load_finished(self, started_ids):\n"
               "        \"\"\"Requests whose blocks have arrived (or failed to), among the ones the engine parked.\"\"\"\n"
               "        with self._lock:",
               "    def load_finished(self, started_ids):\n"
               "        \"\"\"Requests whose blocks have arrived (or failed to), among the ones the engine parked.\"\"\"\n"
               "        observed = []\n        with self._lock:"),
              ("                    self._load_failed.add(rid)\n                out.append(rid)\n        return out",
               "                    self._load_failed.add(rid)\n"
               "                if dyno_trace.selected(int(rid)):\n"
               "                    observed.append((int(rid), failed, time.monotonic_ns()))\n"
               "                out.append(rid)\n"
               "        for rid, failed, at in observed:\n"
               "            dyno_trace.emit('poolPolled', nativeId=rid, rank=mpi_rank(), failed=failed, timestampNs=at)\n"
               "        return out"),
              ("            rid, grant, dst, ready, queued_at = job\n            failed, nbytes = False, 0",
               "            rid, grant, dst, ready, queued_at = job\n"
               "            traced = dyno_trace.selected(int(rid))\n"
               "            dequeued = time.monotonic_ns() if traced else None\n"
               "            slot_ready, read_finished = None, None\n"
               "            peer_groups = [] if traced else None\n"
               "            failed, nbytes = False, 0"),
              (SLOT_WAIT, SLOT_WAIT + "\n                if traced:\n                    slot_ready = time.monotonic_ns()"),
              (POOL_READ, "                nbytes = self._read(grant, dst, peer_groups)\n"
                          "                if traced:\n                    read_finished = time.monotonic_ns()"),
              (POOL_PUBLISH, "                    self._load_done[rid] = failed\n"
                             "                    published_at = time.monotonic_ns() if traced else None\n"
                             "                    s = self._stats"),
              ("                    s.read_max = max(s.read_max, t1 - t0)\n",
               "                    s.read_max = max(s.read_max, t1 - t0)\n"
               "                if traced:\n"
               "                    dyno_trace.emit('poolLoad', nativeId=int(rid), rank=mpi_rank(),\n"
               "                                    queuedNs=round(queued_at * 1_000_000_000),\n"
               "                                    dequeuedNs=dequeued, slotReadyNs=slot_ready,\n"
               "                                    readFinishedNs=read_finished, timestampNs=published_at,\n"
               "                                    failed=failed, bytes=int(nbytes), localPeer=int(self.link.rank),\n"
               "                                    peerGroups=peer_groups,\n"
               "                                    leaseDeadlineNs=round(grant.deadline * 1_000_000_000)\n"
               "                                    if dyno_trace.NATIVE_TRANSFERS else None)\n")),
}

ORDERING_WAIT_PATCHES = (
    (ORDERING_WAIT, "            ordering_marker = None\n"
                    "            if not self._loop_on_execution_stream:\n"
                    "                self._stream_ordering_events[0].record(current_cuda_stream())\n"
                    "                with dyno_trace.executor_ordering_wait(self, scheduled_requests) as ordering_marker:\n"
                    "                    self.execution_stream.wait_event(self._stream_ordering_events[0])\n"
                    "            self._attach_encoder_output_to_execution_stream(scheduled_requests)"),
    ("with dyno_trace.forward(self, scheduled_requests):",
     "with dyno_trace.forward(self, scheduled_requests, ordering_marker):"),
)

MOVER_SUBMIT = """        t0 = time.perf_counter()
        pending = []
        failed = None
        for i in range(0, la.size, self.max_ranges):"""
MOVER_REQUEST = """                pending.append(
                    self.agent.submit_transfer_requests(
                        b.TransferRequest(nixl_op, ldesc, rdesc, remote.owner, None)
                    )
                )"""
MOVER_WAIT = """        for st in pending:
            while True:
                state = st.wait(0)
                if state == ok:
                    break
                if state != in_progress:
                    failed = failed or f"transfer state {state}"
                    break
                time.sleep(self.poll_s)"""
MOVER_SUCCESS = """        if failed:
            raise TransferFailed(
                f"{self.name}: {op} of {la.size} ranges with {remote.owner} failed: {failed}"
            )
        return total"""
MOVER_PATCHES = (
    (MOVER_SUBMIT, "        observed = info.get('dyno_lean_transfer_windows') if info is not None and op == READ else None\n"
                   + MOVER_SUBMIT),
    (MOVER_REQUEST, """                request = b.TransferRequest(nixl_op, ldesc, rdesc, remote.owner, None)
                submitting = time.monotonic_ns() if observed is not None else None
                pending.append(self.agent.submit_transfer_requests(request))
                if observed is not None:
                    observed.append(dict(submitBeforeNs=submitting, submitAfterNs=time.monotonic_ns(),
                                         bytes=sum(n)))"""),
    (MOVER_WAIT, """        for index, st in enumerate(pending):
            transfer_window = observed[index] if observed is not None else None
            while True:
                polling = time.monotonic_ns() if transfer_window is not None else None
                state = st.wait(0)
                if state == ok:
                    if transfer_window is not None:
                        transfer_window['terminalObservedNs'] = time.monotonic_ns()
                    break
                if state != in_progress:
                    failed = failed or f"transfer state {state}"
                    break
                if transfer_window is not None:
                    transfer_window['lastPendingBeforeNs'] = polling
                time.sleep(self.poll_s)"""),
    (MOVER_SUCCESS, MOVER_SUCCESS.removesuffix("        return total") +
     "        if observed is not None and self._import_delay is None and la.size <= self.max_ranges:\n"
     "            spans = [(int(start), int(start) + int(length)) for start, length in zip(la, nb, strict=True)]\n"
     "            info['dyno_lean_pair_geometry'] = (remote.owner, spans)\n"
     "        return total"),
)


def mirror_package(source, destination, replacements):
    destination.mkdir()
    for entry in source.iterdir():
        if entry.name == "__pycache__":
            continue
        target = destination / entry.name
        under_entry = [parts[1:] for parts in replacements if parts[0] == entry.name]
        if not under_entry:
            target.symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
        elif entry.is_dir():
            mirror_package(entry, target, under_entry)


def stage(source, output, *, shadow_package=False, mover=None, graph_launch_streams=False, first_token=False,
          receive_stages=False, idle_batch_trial=False, handoff_phases=False, early_receive_trial=False,
          padding_trace=False, padding_elision_trial=False, receive_poll_brackets=False):
    source_hashes = dict(SOURCES)
    originals = {name: (source / name).read_bytes() for name in source_hashes}
    patches = dict(PATCHES)
    if graph_launch_streams:
        patches[EXECUTOR] += ORDERING_WAIT_PATCHES
    if first_token:
        directory = (source / GRPC).parent
        if any(sha256((directory / name).read_bytes()).hexdigest() != digest
               for name, digest in FIRST_TOKEN_DEPENDENCIES.items()):
            raise ValueError("first-token capture requires the pinned OpenEngine streaming and handoff sources")
        patches[GRPC] += FIRST_TOKEN_GRPC_PATCHES
        patches[EXECUTOR] += (FIRST_TOKEN_EXECUTOR_PATCH,) + FIRST_TOKEN_GATHER_PATCHES
        source_hashes[RESULT] = RESULT_SHA256
        originals[RESULT] = (source / RESULT).read_bytes()
        patches[RESULT] = FIRST_TOKEN_RESULT_PATCHES
    if receive_stages:
        if not first_token:
            raise ValueError("receive-stage capture requires first-token capture")
        source_hashes[TRANSCEIVER] = TRANSCEIVER_SHA256
        originals[TRANSCEIVER] = (source / TRANSCEIVER).read_bytes()
        patches[TRANSCEIVER] = TRANSCEIVER_RECEIVE_PATCHES
        patches[EXECUTOR] += ((SCHEDULE_RECEIVES, SCHEDULE_RECEIVES + "\n        if dyno_trace.RECEIVE_STAGES:\n"
                             "            for req in completed_receives:\n"
                             "                dyno_trace.first_token_receive_stage('firstTokenReceivePicked', req)"),)
    if handoff_phases:
        if not receive_stages:
            raise ValueError("handoff phases require receive-stage capture")
        source_hashes[COORDINATOR] = COORDINATOR_SHA256
        originals[COORDINATOR] = (source / COORDINATOR).read_bytes()
        for name in (EXECUTOR, TRANSCEIVER, COORDINATOR):
            patches[name] = patches.get(name, ()) + handoff_phase_patch(name)
    if early_receive_trial:
        if not handoff_phases:
            raise ValueError("early receive comparison requires handoff phase capture")
        patches[COORDINATOR] += EARLY_RECEIVE_PATCHES
        patches[EXECUTOR] += ((BEFORE_FORWARD, "                        if dyno_trace.EARLY_RECEIVE_MODE and self.kv_cache_transceiver:\n"
                             "                            self.disagg.start_deferred_gen_receives(\n"
                             "                                wait_all=False, before_forward=True)\n" + BEFORE_FORWARD),)
    if receive_poll_brackets:
        if not early_receive_trial:
            raise ValueError("receive poll brackets require both arms of the early receive comparison")
        patches[TRANSCEIVER] += RECEIVE_POLL_WINDOW
    if padding_trace:
        if not handoff_phases or early_receive_trial:
            raise ValueError("the padding observer requires the stock handoff phase capture")
        patches[EXECUTOR] += (
            (BEFORE_FORWARD, "                        if dyno_trace.PADDING_TRACE:\n"
             "                            dyno_trace.padding_forward_start(self, scheduled_batch)\n" + BEFORE_FORWARD),
            (AFTER_FORWARD_PASS, "                if dyno_trace.PADDING_TRACE and can_queue:\n"
             "                    dyno_trace.padding_forward_end(self)\n" + AFTER_FORWARD_PASS),
        )
    if padding_elision_trial:
        if not padding_trace or idle_batch_trial:
            raise ValueError("the padding trial needs stock forward observations and its own queue decision")
        patches[EXECUTOR] += ((QUEUE_GATHER, PADDING_VOTE + QUEUE_GATHER),)
    if idle_batch_trial:
        if not receive_stages:
            raise ValueError("idle batch trials require receive-stage capture")
        source_hashes[REQUEST_QUEUE] = REQUEST_QUEUE_SHA256
        originals[REQUEST_QUEUE] = (source / REQUEST_QUEUE).read_bytes()
        patches[REQUEST_QUEUE] = QUEUE_PATCHES
        patches[EXECUTOR] += ((FETCH_QUEUE, "            if dyno_trace.IDLE_BATCH_MODE is not None:\n"
                             "                fetch_kwargs['idle_batch_trial'] = (total_num_live_requests == 0 and not waiting_queue)\n"
                             + FETCH_QUEUE),)
    if mover is not None:
        source_hashes[MOVER] = MOVER_SHA256
        originals[MOVER] = mover.read_bytes()
        patches[MOVER] = MOVER_PATCHES
    for name, raw in originals.items():
        if sha256(raw).hexdigest() != source_hashes[name]:
            raise ValueError(f"{name} does not match the pinned source {REVISION}")
    files = {name: patch_source(originals[name].decode(), edits, name) for name, edits in patches.items()}
    files[PROBE] = Path(__file__).with_name("trtllm_glm_prefill_trace.py").read_bytes()
    if graph_launch_streams:
        files[GRAPH_LAUNCH_PROBE] = Path(__file__).with_name("glm_graph_launch_marker.py").read_bytes()
    for name, raw in files.items():
        compile(raw, name, "exec")
    package = source / "tensorrt_llm"
    if shadow_package and (mover is not None or not (package / "__init__.py").is_file()
                           or output.resolve().is_relative_to(package.resolve())):
        raise ValueError("a shadow needs the full installed TensorRT-LLM package and its own directory; use the bootstrap for NIXL")
    output.mkdir(parents=True, exist_ok=False)
    if shadow_package:
        mirror_package(package, output / package.name, [Path(name).parts[1:] for name in files])
    for name, raw in files.items():
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    manifest = {"sourceRevision": REVISION, "sourceSha256": source_hashes,
                "overlaySha256": {name: sha256(raw).hexdigest() for name, raw in files.items()}}
    if first_token:
        manifest["firstTokenDependencySha256"] = FIRST_TOKEN_DEPENDENCIES
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shadow-package", action="store_true", help="shadow an installed package without modifying it")
    parser.add_argument("--mover", type=Path, help="pinned stock NIXL source for transfer observation")
    parser.add_argument("--receive-stages", action="store_true", help="trace decode receive through scheduler pickup")
    args = parser.parse_args()
    print(json.dumps(stage(args.source, args.output, shadow_package=args.shadow_package, mover=args.mover,
                           first_token=args.receive_stages, receive_stages=args.receive_stages), sort_keys=True))


if __name__ == "__main__":
    main()
