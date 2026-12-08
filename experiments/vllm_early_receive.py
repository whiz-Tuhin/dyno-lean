"""Bounded experiment overlay for the pinned vLLM EngineCore."""

import json
import os
from pathlib import Path
from threading import Thread

from dynosim.capture import json_bytes, sha256
from .vllm_nixl_receive_probe import CORE_SOURCE_SHA256, patch_source


BEFORE = "early-receive-before.json"
AFTER = "early-receive-after.json"
FIELDS = ("receiveBatches", "copyPending", "earlyBatches", "earlyRequests", "earlyDispatchedRequests")


class ReceiveGate:
    def __init__(self, mode: str, fifo: Path, output: Path, scheduler_capacity: tuple[int, int] | None):
        self.enabled = mode == "1"
        self.fifo, self.output = fifo, output
        self.copy_pending = 0
        self.early = (0, 0, 0)
        self.scheduler_capacity = scheduler_capacity
        from vllm.v1.executor.uniproc_executor import AsyncOutputFuture
        from vllm.v1.request import RequestStatus
        from vllm.v1.worker.gpu.async_utils import AsyncOutput

        self.future_type = AsyncOutputFuture
        self.output_type = AsyncOutput
        self.waiting = RequestStatus.WAITING_FOR_REMOTE_KVS
        Thread(target=self.snapshot, daemon=True, name="dyno-lean-early-receive").start()

    @classmethod
    def from_env(cls, scheduler=None):
        mode = os.environ.get("DYNO_LEAN_EARLY_RECEIVE")
        if mode is None:
            return None
        if mode not in {"0", "1"}:
            raise ValueError("expected early receive setting 0 or 1")
        capacity = (scheduler.max_num_running_reqs, scheduler.max_num_active_reqs) if scheduler is not None else None
        return cls(mode, Path(os.environ["DYNO_LEAN_EARLY_RECEIVE_FIFO"]),
                   Path(os.environ["DYNO_LEAN_EARLY_RECEIVE_OUTPUT"]), capacity)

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
            temp.write_bytes(json_bytes(record))
            temp.replace(target)

    def ready_requests(self, engine) -> frozenset[str] | None:
        if not self.enabled or not engine.batch_queue or len(engine.batch_queue) != 1 or engine.check_for_draft_tokens:
            return None
        future = engine.batch_queue[-1][0]
        if type(future) is not self.future_type:
            return None
        output = future.async_output
        if type(output) is not self.output_type or output.pending_aux_output is not None or output._has_fault is not None:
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

    def record_drained(self, requests: int) -> None:
        batches, drained, dispatched = self.early
        self.early = (batches + 1, drained + requests, dispatched)

    def record_dispatch(self, requests: int) -> None:
        batches, drained, dispatched = self.early
        self.early = (batches, drained, dispatched + requests)


def compose_core(source: Path, *, capture_capacity: bool = False, device_trace: bool = False,
                 passive_handoff: bool = False, first_output: bool = False) -> bytes:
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
               "        else:\n    " + step),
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


def observed_delta(directory: Path, expected: bool, *, capacity: tuple[int, int] | None = None) -> dict:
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
    return counts
