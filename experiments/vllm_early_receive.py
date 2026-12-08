"""Bounded experiment overlay for the pinned vLLM EngineCore."""

import json
import os
from pathlib import Path
from threading import Thread

from dynosim.capture import json_bytes, sha256
from . import vllm_decode_graph as graph_dispatch
from .vllm_nixl_receive_probe import CORE_SOURCE_SHA256, patch_source


BEFORE = "early-receive-before.json"
AFTER = "early-receive-after.json"
FIELDS = ("receiveBatches", "copyPending", "earlyBatches", "earlyRequests", "earlyDispatchedRequests")
FIRST_OUTPUT_ENV = "DYNO_LEAN_READY_FIRST_TOKEN"
FIRST_OUTPUT_FIELDS = ("batches", "eligibleRequests", "emittedRequests")


class ReceiveGate:
    def __init__(self, mode: str, fifo: Path, output: Path, scheduler_capacity: tuple[int, int] | None,
                 first_output_mode: str | None = None):
        self.enabled = mode == "1"
        self.fifo, self.output = fifo, output
        self.copy_pending = 0
        self.early = (0, 0, 0)
        self.scheduler_capacity = scheduler_capacity
        self.first_output_mode = first_output_mode
        self.first_output = (0, 0, 0)
        from vllm.v1.executor.uniproc_executor import AsyncOutputFuture
        from vllm.v1.request import RequestStatus
        from vllm.v1.worker.gpu.async_utils import AsyncOutput

        self.future_type = AsyncOutputFuture
        self.output_type = AsyncOutput
        self.waiting = RequestStatus.WAITING_FOR_REMOTE_KVS
        self.running = RequestStatus.RUNNING
        Thread(target=self.snapshot, daemon=True, name="dyno-lean-early-receive").start()

    @classmethod
    def from_env(cls, scheduler=None):
        mode = os.environ.get("DYNO_LEAN_EARLY_RECEIVE")
        if mode is None:
            return None
        if mode not in {"0", "1"}:
            raise ValueError("expected early receive setting 0 or 1")
        first_output_mode = os.environ.get(FIRST_OUTPUT_ENV)
        if first_output_mode is not None and (first_output_mode not in {"0", "1"} or mode != "1"):
            raise ValueError("the first-token output comparison requires early receive in both arms")
        capacity = (scheduler.max_num_running_reqs, scheduler.max_num_active_reqs) if scheduler is not None else None
        return cls(mode, Path(os.environ["DYNO_LEAN_EARLY_RECEIVE_FIFO"]),
                   Path(os.environ["DYNO_LEAN_EARLY_RECEIVE_OUTPUT"]), capacity, first_output_mode)

    def snapshot(self) -> None:
        for name in (BEFORE, AFTER):
            while True:
                with self.fifo.open("rb", buffering=0) as command:
                    marker = command.read(1)
                if marker == b"F":
                    break
                # A writer may disconnect without delivering the next command.
                if marker:
                    return
            target = self.output / name
            temp = target.with_suffix(".tmp")
            batches, requests, dispatched = self.early
            pending = self.copy_pending
            counts = {"receiveBatches": pending + batches, "copyPending": pending,
                      "earlyBatches": batches, "earlyRequests": requests, "earlyDispatchedRequests": dispatched}
            record = {"schemaVersion": 1, "enginePid": os.getpid(), "enabled": self.enabled, "counts": counts}
            if self.scheduler_capacity is not None:
                record["schedulerCapacity"] = self.scheduler_capacity
            if self.first_output_mode is not None:
                record["firstOutput"] = {"enabled": self.first_output_mode == "1",
                                         **dict(zip(FIRST_OUTPUT_FIELDS, self.first_output))}
            if graph_dispatch.enabled:
                record["decodeGraphs"] = graph_dispatch.dispatches.copy()
                if (context := graph_dispatch.context_snapshot()) is not None:
                    record["graphContext"] = context
            if "DYNO_LEAN_LENGTH_BATCH_MODE" in os.environ:
                from .vllm_length_batch import snapshot as length_batch_snapshot

                record["lengthBatching"] = length_batch_snapshot()
            temp.write_bytes(json_bytes(record))
            temp.replace(target)

    def oldest_async_output(self, engine):
        if not self.enabled or not engine.batch_queue or len(engine.batch_queue) != 1 or engine.check_for_draft_tokens:
            return None
        future = engine.batch_queue[-1][0]
        if type(future) is not self.future_type:
            return None
        output = future.async_output
        if type(output) is not self.output_type or output.pending_aux_output is not None or output._has_fault is not None:
            return None
        return output

    def ready_requests(self, engine) -> frozenset[str] | None:
        output = self.oldest_async_output(engine)
        if output is None:
            return None
        kv = output.get_kv_connector_output()
        if not kv or not kv.finished_recving or kv.finished_sending or kv.failed_recving or kv.invalid_block_ids:
            return None
        requests = engine.scheduler.requests
        if any(req not in requests or requests[req].status != self.waiting for req in kv.finished_recving):
            return None
        if not output.copy_event.query():
            self.copy_pending += 1
            return None
        return frozenset(kv.finished_recving)

    def ready_first_tokens(self, engine) -> frozenset[str]:
        if self.first_output_mode != "1" or not engine.aborts_queue.empty():
            return frozenset()
        output = self.oldest_async_output(engine)
        if output is None:
            return frozenset()
        kv = output.get_kv_connector_output()
        if kv and (kv.finished_recving or kv.finished_sending or kv.failed_recving or kv.invalid_block_ids):
            return frozenset()
        requests = engine.scheduler.requests
        candidates = [(index, attempt) for index, attempt in enumerate(output.model_runner_output.req_ids)
                      if (request := requests.get(attempt)) is not None and request.status == self.running
                      and request.num_output_tokens == 0 and not request.num_stale_output_tokens]
        if not candidates or not output.copy_event.query():
            return frozenset()
        # The event guards the CPU view of the asynchronous output copy.
        return frozenset(attempt for index, attempt in candidates if output.num_sampled_tokens_np[index] > 0)

    def record_first_output(self, eligible, outputs) -> None:
        emitted = {out.request_id for batch in (outputs or {}).values() for out in batch.outputs
                   if out.request_id in eligible and out.new_token_ids}
        batches, candidates, successes = self.first_output
        self.first_output = (batches + 1, candidates + len(eligible), successes + len(emitted))

    def record_drained(self, requests: int) -> None:
        batches, drained, dispatched = self.early
        self.early = (batches + 1, drained + requests, dispatched)

    def record_dispatch(self, requests: int) -> None:
        batches, drained, dispatched = self.early
        self.early = (batches, drained, dispatched + requests)


def compose_core(source: Path, *, capture_capacity: bool = False, device_trace: bool = False,
                 passive_handoff: bool = False, first_output: bool = False, priority_output: bool = False) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != CORE_SOURCE_SHA256:
        raise ValueError("EngineCore does not match the measured GB300 image source")
    code = raw.decode()
    imports = "import vllm.envs as envs"
    init = "        self.async_scheduling = vllm_config.scheduler_config.async_scheduling"
    start = code.index("    def step_with_batch_queue(")
    end = code.index("    def _process_aborts_queue(", start)
    header = "        self,\n    ) -> tuple[dict[int, EngineCoreOutputs] | None, bool]:"
    has_work = "        if self.scheduler.has_requests():"
    after_execute = "            if not self.is_mm_encoder_only:"
    batch = patch_source(code[start:end].replace("    def step_with_batch_queue", "def step_with_batch_queue", 1), (
        (header, header.replace("self,", "self, *, receive_only: bool = False, early_receives: frozenset[str] = frozenset(),")),
        (has_work, "        if not receive_only and self.scheduler.has_requests():"),
        (after_execute, "            if early_receives:\n"
                        "                self._early_receive.record_dispatch(len(early_receives.intersection(scheduler_output.num_scheduled_tokens)))\n"
                        + after_execute),
    ), source.name).decode()
    code = code[:start] + "    " + batch + code[end:]
    step = "        outputs, model_executed = self.step_fn()"
    scheduler = "self.scheduler" if capture_capacity else ""
    priority_step = ("        elif gate is not None and (first_tokens := gate.ready_first_tokens(self)):\n"
                     "            ready_outputs, _ = self.step_with_batch_queue(receive_only=True)\n"
                     "            gate.record_first_output(first_tokens, ready_outputs)\n"
                     "            for ready_output in ready_outputs.items() if ready_outputs else ():\n"
                     "                self.output_queue.put_nowait(ready_output)\n"
                     "            outputs, model_executed = self.step_fn()\n") if priority_output else ""
    code = patch_source(code, (
        (imports, "from experiments.vllm_early_receive import ReceiveGate\n" + imports),
        (init, init + f"\n        self._early_receive = ReceiveGate.from_env({scheduler})"),
        (step, "        gate = self._early_receive\n"
               "        if gate is not None and (receives := gate.ready_requests(self)):\n"
               "            ready_outputs, _ = self.step_with_batch_queue(receive_only=True)\n"
               "            gate.record_drained(len(receives))\n"
               "            for ready_output in ready_outputs.items() if ready_outputs else ():\n"
               "                self.output_queue.put_nowait(ready_output)\n"
               "            outputs, model_executed = self.step_with_batch_queue(early_receives=receives)\n"
               + priority_step + "        else:\n    " + step),
    ), source.name)
    decode_init = "        self._early_receive = ReceiveGate.from_env(self.scheduler)"
    remember = "        frontend_hashes = frontend_block_hashes(request, self.prefix_hash_config)"
    update = "        engine_core_outputs = self.scheduler.update_from_output("
    direct = "        future = self.model_executor.execute_model(scheduler_output, non_block=True)"
    queued = ("                exec_future = self.model_executor.execute_model(\n"
              "                    scheduler_output, non_block=True\n"
              "                )")
    if not device_trace and not passive_handoff:
        return code
    code = code.decode()
    if code.count(update) != 2:
        raise ValueError("expected both pinned scheduler result paths")
    if passive_handoff:
        code = code.replace(update, "        if _passive_handoff.enabled:\n"
                                    "            _passive_handoff.consume(model_output, self.scheduler.requests)\n" + update)
        if first_output:
            result = "        self._attach_iteration_details(engine_core_outputs, iteration_details)"
            if code.count(result) != 2:
                raise ValueError("expected both pinned scheduler output paths")
            code = code.replace(result, "        if _passive_handoff.enabled and _passive_handoff.outputs is not None:\n"
                                        "            _passive_handoff.outputs.scheduler(model_output, engine_core_outputs,\n"
                                        "                                                _passive_handoff.pass_id)\n" + result)
            normal = "        for output in outputs.items() if outputs else ():\n            self.output_queue.put_nowait(output)"
            early = "                self.output_queue.put_nowait(ready_output)"
            socket = ("                tracker = self._send_msg_tracking_payload(\n"
                      "                    sockets[client_index], buffers\n                )")
            code = patch_source(code, (
                (normal, normal.replace("            self.output_queue.put_nowait(output)",
                         "            if _passive_handoff.enabled and _passive_handoff.outputs is not None:\n"
                         "                _passive_handoff.outputs.boundary(output[1], 'queuedNs')\n"
                         "            self.output_queue.put_nowait(output)")),
                (early, "                if _passive_handoff.enabled and _passive_handoff.outputs is not None:\n"
                        "                    _passive_handoff.outputs.boundary(ready_output[1], 'queuedNs')\n" + early),
                (socket, "                if _passive_handoff.enabled and _passive_handoff.outputs is not None:\n"
                         "                    _passive_handoff.outputs.boundary(outputs, 'socketNs')\n" + socket),
            ), source.name).decode()
        gate = "        gate = self._early_receive"
        return patch_source(code, (
            (imports, "from experiments.vllm_passive_handoff import trace as _passive_handoff\n" + imports),
            (gate, "        if _passive_handoff.enabled:\n            _passive_handoff.start_pass()\n" + gate),
            (remember, "        if _passive_handoff.enabled:\n"
                       "            _passive_handoff.register(request.request_id, request.external_req_id)\n" + remember),
            (direct, "        if _passive_handoff.enabled:\n"
                     "            _passive_handoff.submit(scheduler_output.num_scheduled_tokens)\n" + direct),
            (queued, "                if _passive_handoff.enabled:\n"
                     "                    _passive_handoff.submit(scheduler_output.num_scheduled_tokens)\n" + queued),
        ), source.name)
    code = code.replace(update, "        if self._decode_markers is not None:\n"
                                "            self._decode_markers.ready(model_output)\n" + update)
    return patch_source(code, (
        (imports, "from experiments.vllm_decode_gpu_trace import DecodeMarkers\n" + imports),
        (decode_init, decode_init + "\n        self._decode_markers = (DecodeMarkers()"
         " if os.environ.get('DYNO_LEAN_DECODE_DEVICE_TRACE') == '1' else None)"),
        (remember, "        if self._decode_markers is not None:\n"
                   "            self._decode_markers.remember(request)\n" + remember),
        (direct, "        future = (self._decode_markers.execute(self.model_executor, scheduler_output)\n"
                 "                  if self._decode_markers is not None else\n"
                 "                  self.model_executor.execute_model(scheduler_output, non_block=True))"),
        (queued, "                exec_future = (\n"
                 "                    self._decode_markers.execute(self.model_executor, scheduler_output)\n"
                 "                    if self._decode_markers is not None else\n"
                 "                    self.model_executor.execute_model(scheduler_output, non_block=True)\n"
                 "                )"),
    ), source.name)


def observed_delta(directory: Path, expected: bool, *, capacity: tuple[int, int] | None = None,
                   priority: bool | None = None, graph: bool | None = None) -> dict:
    initial, final = [json.loads((directory / name).read_bytes()) for name in (BEFORE, AFTER)]
    for row in (initial, final):
        counts = row["counts"]
        if (row["schemaVersion"] != 1 or row["enabled"] is not expected or type(row["enginePid"]) is not int
                or row["enginePid"] <= 0 or counts.keys() != set(FIELDS)
                or row.get("schedulerCapacity") != (list(capacity) if capacity is not None else None)
                or any(type(value) is not int or value < 0 for value in counts.values())):
            raise ValueError("invalid early-receive counter snapshot")
    counts = {key: final["counts"][key] - initial["counts"][key] for key in FIELDS}
    if (initial["enginePid"] != final["enginePid"] or min(counts.values()) < 0 or (not expected and any(counts.values()))
            or counts["receiveBatches"] != counts["copyPending"] + counts["earlyBatches"]
            or counts["earlyBatches"] > counts["earlyRequests"]
            or counts["earlyDispatchedRequests"] > counts["earlyRequests"]):
        raise ValueError("inconsistent early-receive accounting")
    if priority is not None:
        prior, after = (frame["firstOutput"] for frame in (initial, final))
        for frame in (prior, after):
            if (frame.keys() != {"enabled", *FIRST_OUTPUT_FIELDS} or frame["enabled"] is not priority
                    or any(type(frame[key]) is not int or frame[key] < 0 for key in FIRST_OUTPUT_FIELDS)):
                raise ValueError("invalid first-token priority counter snapshot")
        delta = {key: after[key] - prior[key] for key in FIRST_OUTPUT_FIELDS}
        if (min(delta.values()) < 0 or (not priority and any(delta.values()))
                or max(delta["batches"], delta["emittedRequests"]) > delta["eligibleRequests"]):
            raise ValueError("inconsistent first-token priority accounting")
        counts["firstOutput"] = delta
    elif any("firstOutput" in frame for frame in (initial, final)):
        raise ValueError("unexpected first-token priority counters")
    if graph is not None:
        before_graph, after_graph = (frame["decodeGraphs"] for frame in (initial, final))
        for frame in (before_graph, after_graph):
            if (frame.keys() != set(graph_dispatch.FIELDS)
                    or any(type(count) is not int or count < 0 for count in frame.values())):
                raise ValueError("invalid decode graph dispatch counters")
        modes = {mode: after_graph[mode] - before_graph[mode] for mode in graph_dispatch.FIELDS}
        if (min(modes.values()) < 0 or sum(modes.values()) == 0 or modes["PIECEWISE"]
                or not graph and modes["FULL"]):
            raise ValueError("inconsistent decode graph dispatch accounting")
        counts["decodeGraphs"] = modes
    elif any("decodeGraphs" in frame for frame in (initial, final)):
        raise ValueError("unexpected decode graph dispatch counters")
    return counts
