"""Passive single-device decode timing without a kernel profiler.

The pinned vLLM runner records forward checkpoints on its main CUDA stream.
After sampling, the native AsyncOutput copy stream waits on that main stream,
copies tokens, and records its regular blocking copy event. The probe requires
timing on that same copy event. The original get_output wait establishes that
the event and all preceding checkpoints are complete. All event elapsed-time
reads happen during snapshot, outside the serving window.

Prime the pool on the main stream before a normal warmup output wait. Register
the producing ID at the existing scheduler dispatch boundary and carry it
through the existing native token ledger. Enclose exactly the raw eager model
call or full graph replay in forward(), and call sampled() after the sampler
returns, before AsyncOutput's copy-stream dependency. Call output_materialized()
after the existing wait and native token materialization, output_retrieved()
after the EngineCore obtains that output, and output_applied() after its
scheduler consumes it. Snapshot the native ledger and this timing trace once
the decode worker drains. Only the matching native ledger supplies token IDs
and ordinals. A single stream of model work and ordinary one-token decode are
required. Separate host and device timelines preserve the actual boundaries.

Compose the EngineCore with device tracing disabled and the GPU runner with its
graph configuration overlay. Set the two distinct receipt paths on the decode
worker and complete a real decode warmup response before calling start_profile.
In that configuration, start_profile and stop_profile control this recorder
on the EngineCore loop. The timing receipt contains the joined native tokens.
"""

from contextlib import contextmanager
import json
from math import isfinite
from os import environ, getpid
from pathlib import Path
from time import monotonic_ns

from dynosim.capture import json_bytes
from . import vllm_token_production as token_production
from .vllm_nixl_receive_probe import patch_source


FILE = "decode-native-token-timeline.json"
ENV = "DYNO_LEAN_NATIVE_TOKEN_TIMELINE_FILE"
MAX_BATCHES = 2_048


class NativeTokenTimeline:
    def __init__(self, timed_event, capacity: int, *, clock=monotonic_ns):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("native decode timing requires a positive event budget")
        self.clock = clock
        self.origin = timed_event()
        self.pool = [tuple(timed_event() for _ in range(3)) for _ in range(capacity)]
        self.stream = None
        self.active = False
        self.error = None
        self.rows = {}
        self.native = {}

    def _invalidate(self, reason: str) -> None:
        if self.error is None:
            self.error = reason

    def prime(self, stream) -> None:
        """Initialize CUDA handles before measurement, with no explicit wait."""
        if self.stream is not None:
            raise ValueError("native timing pool was already primed")
        self.stream = stream
        for events in self.pool:
            for event in events:
                event.record(stream)
        self.origin.record(stream)

    def start(self) -> None:
        if self.stream is None or self.active or self.rows:
            raise ValueError("native timing requires a fresh, primed main stream")
        self.active = True

    def admitted(self, batch: int) -> None:
        """Mark the scheduler's selected batch immediately before model dispatch."""
        if not self.active or self.error:
            return
        if type(batch) is not int or batch < 1 or batch in self.rows or not self.pool:
            self._invalidate("invalid, duplicate, or excess producing batches")
            return
        self.rows[batch] = {"batch": batch, "events": self.pool.pop(), "engineAdmittedNs": self.clock()}

    @contextmanager
    def forward(self, batch: int, mode: str, stream):
        if not self.active or self.error:
            yield
            return
        row = self.rows.get(batch)
        if row is None or "modelCallBeginNs" in row or stream != self.stream or mode not in {"EAGER", "FULL"}:
            self._invalidate("missing, repeated, or unsupported model forward")
            yield
            return
        before, after, _ = row["events"]
        before.record(stream)
        row["mode"] = mode
        row["modelCallBeginNs"] = self.clock()
        yield
        row["modelCallEndNs"] = self.clock()
        after.record(stream)

    def sampled(self, batch: int, stream) -> bool:
        """Record the sampler-return checkpoint and request a timed native copy event."""
        if not self.active or self.error:
            return False
        row = self.rows.get(batch)
        if row is None or stream != self.stream or "modelCallEndNs" not in row or "sampleCallReturnedNs" in row:
            self._invalidate("sampling did not follow the marked forward on its stream")
            return False
        row["sampleCallReturnedNs"] = self.clock()
        row["events"][2].record(stream)
        return True

    def output_materialized(self, batch: int, native, copy_stream, waited_event,
                            wait_started_ns: int, wait_returned_ns: int) -> None:
        """Use the event that the pinned AsyncOutput already waited for."""
        if not self.active or self.error:
            return
        row = self.rows.get(batch)
        now = self.clock()
        if (row is None or copy_stream.device != self.stream.device or copy_stream == self.stream
                or "sampleCallReturnedNs" not in row or "copyEvent" in row or id(native) in self.native
                or not row["sampleCallReturnedNs"] <= wait_started_ns <= wait_returned_ns <= now):
            self._invalidate("native copy completion does not match the producing batch")
            return
        row.update(copyEvent=waited_event, nativeWaitBeginNs=wait_started_ns,
                   nativeWaitReturnedNs=wait_returned_ns, nativeMaterializedNs=now)
        self.native[id(native)] = native, batch

    def output_retrieved(self, native) -> None:
        match = self.native.get(id(native))
        if match is not None:
            row = self.rows[match[1]]
            if "engineRetrievedNs" in row:
                self._invalidate("native output was retrieved twice")
                return
            row["engineRetrievedNs"] = self.clock()

    def output_applied(self, native) -> None:
        match = self.native.pop(id(native), None)
        if match is not None:
            row = self.rows[match[1]]
            if "engineRetrievedNs" not in row:
                self._invalidate("scheduler applied an unretrieved native output")
                return
            row["engineAppliedNs"] = self.clock()

    def snapshot(self, production: dict) -> dict:
        """Return separate host and device timing joined to verified token production."""
        if not self.active or self.native or not self.rows:
            self._invalidate("native decode timing ended with unfinished or missing work")
        self.active = False
        if (production.get("kind") != "vllm-decode-token-production" or production.get("schemaVersion") != 1
                or production.get("enginePid") != getpid() or production.get("invalid") is not False
                or not production.get("produced")):
            self._invalidate("native decode timing requires a valid token production receipt")
        receipt = {"schemaVersion": 1, "kind": "vllm-native-token-timeline",
                   "invalid": True, "error": self.error}
        if self.error:
            return receipt

        batches = {}
        for batch, row in self.rows.items():
            if "engineAppliedNs" not in row:
                return {**receipt, "error": "a timed model forward did not complete through native output"}
            if not (row["engineAdmittedNs"] <= row["modelCallBeginNs"] <= row["modelCallEndNs"]
                    <= row["sampleCallReturnedNs"] <= row["nativeWaitBeginNs"] <= row["nativeWaitReturnedNs"]
                    <= row["nativeMaterializedNs"] <= row["engineRetrievedNs"] <= row["engineAppliedNs"]):
                return {**receipt, "error": "host timing boundaries are unordered"}
            try:
                offsets = [self.origin.elapsed_time(event) for event in (*row["events"], row["copyEvent"])]
            except RuntimeError:
                return {**receipt, "error": "a native wait did not establish CUDA event completion"}
            if (not all(isfinite(value) for value in offsets)
                    or not 0 <= offsets[0] <= offsets[1] <= offsets[2] <= offsets[3]):
                return {**receipt, "error": "CUDA timing boundaries are unordered"}
            batches[batch] = {key: value for key, value in row.items() if key not in {"events", "copyEvent"}}
            batches[batch].update(zip(("deviceForwardBeginOffsetNs", "deviceForwardEndOffsetNs",
                                       "deviceSampleCheckpointOffsetNs", "deviceCopyCheckpointOffsetNs"),
                                      (round(value * 1_000_000) for value in offsets)))

        tokens = production["produced"]
        if any(row["batch"] not in batches for row in tokens):
            return {**receipt, "error": "a native token lacks its producing forward timeline"}
        return {**receipt, "invalid": False, "enginePid": production["enginePid"],
                "dynamoRequestIdsByAttempt": production["dynamoRequestIdsByAttempt"],
                "produced": tokens, "batches": list(batches.values())}


class NativeTimingProbe:
    def __init__(self, path: Path | None):
        self.path = path
        self.timeline = None
        self.batch = 0

    @property
    def recording(self) -> bool:
        return self.timeline is not None and self.timeline.active

    def prime(self, stream, event_factory) -> None:
        self.timeline = NativeTokenTimeline(lambda: event_factory(enable_timing=True), MAX_BATCHES)
        self.timeline.prime(stream)

    def execute(self, executor, scheduled):
        if not scheduled.total_num_scheduled_tokens:
            return executor.execute_model(scheduled, non_block=True)
        self.batch += 1
        self.timeline.admitted(self.batch)
        with token_production.trace.producing(self.batch, scheduled):
            return executor.execute_model(scheduled, non_block=True)

    def profile(self, is_start: bool, drained: bool) -> None:
        production = token_production.trace
        if self.timeline is None:
            raise ValueError("native timing requires a decode warmup output in this EngineCore")
        if production.path is None or production.path.resolve() == self.path.resolve():
            raise ValueError("native timing requires a distinct token-production receipt path")
        if is_start:
            if not drained or production.active or production.closed:
                raise ValueError("native timing must start in a fresh, idle EngineCore")
            self.timeline.start()
            production.start(drained)
        else:
            production.stop(drained)
            receipt = self.timeline.snapshot(json.loads(production.path.read_bytes()))
            temporary = self.path.with_suffix(".tmp")
            temporary.write_bytes(json_bytes(receipt))
            temporary.replace(self.path)


_path = environ.get(ENV)
probe = NativeTimingProbe(Path(_path) if _path else None)
IMPORT = "from experiments.vllm_native_token_timeline import probe as _native_timing\n"


def instrument_core(source: Path, composed_core: bytes | None = None) -> bytes:
    """Compose on the pinned EngineCore without Torch device tracing."""
    code = token_production.instrument_core(source, composed_core).decode()
    before_apply = "        self._process_aborts_queue()\n        engine_core_outputs = self.scheduler.update_from_output("
    after_apply = "        _token_production.consume(scheduler_output, model_output, engine_core_outputs)"
    if code.count(before_apply) != 2 or code.count(after_apply) != 2:
        raise ValueError("native timing requires both pinned EngineCore scheduler paths")
    code = code.replace(before_apply, "        if _native_timing.recording:\n"
                                      "            _native_timing.timeline.output_retrieved(model_output)\n"
                                      + before_apply)
    code = code.replace(after_apply, "        if _native_timing.recording:\n"
                                     "            _native_timing.timeline.output_applied(model_output)\n"
                                     + after_apply)
    imports = "import vllm.envs as envs"
    profile = "        if _token_production.active and not is_start:"
    direct = "        future = self.model_executor.execute_model(scheduler_output, non_block=True)"
    queued = ("                exec_future = self.model_executor.execute_model(\n"
              "                    scheduler_output, non_block=True\n"
              "                )")
    return patch_source(code, (
        (imports, IMPORT + imports),
        (profile, "        if _native_timing.path is not None:\n"
                  "            drained = not self.scheduler.has_unfinished_requests() and not self.batch_queue\n"
                  "            _native_timing.profile(is_start, drained)\n"
                  "            return\n" + profile),
        (direct, "        if _native_timing.recording:\n"
                 "            future = _native_timing.execute(self.model_executor, scheduler_output)\n"
                 "        else:\n    " + direct),
        (queued, "                if _native_timing.recording:\n"
                 "                    exec_future = _native_timing.execute(self.model_executor, scheduler_output)\n"
                 "                else:\n" + "\n".join("    " + line for line in queued.splitlines())),
    ), source.name)


def instrument_runner(source: Path, composed_runner: bytes | None = None) -> bytes:
    """Compose on the pinned GPU runner and its graph configuration overlay."""
    code = token_production.instrument_runner(source, composed_runner).decode()
    imports = "from vllm.logger import init_logger"
    sample = ("        sampler_output, num_sampled, num_rejected = self.sample(\n"
              "            hidden_states, input_batch, grammar_output\n"
              "        )")
    async_output = "            pending_aux_output=pending_aux_output,\n        )"
    changes = [(imports, IMPORT + imports),
               (sample, "        if _native_timing.path is not None and _native_timing.timeline is None:\n"
                        "            _native_timing.prime(self.main_stream, torch.cuda.Event)\n"
                        + sample + "\n        native_timing_batch = None\n"
                        "        if _native_timing.recording and _native_timing.timeline.sampled(\n"
                        "            token_production_batch, torch.cuda.current_stream(self.device)\n"
                        "        ):\n            native_timing_batch = token_production_batch"),
               (async_output, "            pending_aux_output=pending_aux_output,\n"
                              "            dynolean_native_timing_batch=native_timing_batch,\n        )")]
    for forward, mode in (("            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)", "FULL"),
                          ("                    model_output = self.model(**model_inputs)", "EAGER")):
        indent = forward[:len(forward) - len(forward.lstrip())]
        changes.append((forward,
                        f"{indent}if _native_timing.recording:\n"
                        f"{indent}    with _native_timing.timeline.forward(\n"
                        f"{indent}        _token_production.current.get(), {mode!r}, torch.cuda.current_stream(self.device)\n"
                        f"{indent}    ):\n        {forward}\n"
                        f"{indent}else:\n    {forward}"))
    return patch_source(code, tuple(changes), source.name)


def instrument_async_output(source: Path) -> bytes:
    code = token_production.instrument_async_output(source).decode()
    start = code.index("class AsyncOutput(")
    end = code.index("    def get_kv_connector_output", start)
    arguments = '        pending_aux_output: "PendingAuxOutput | None",\n'
    event = "        self.copy_event = torch.cuda.Event(blocking=True)"
    wait = "        self.copy_event.synchronize()"
    returned = "        return self.model_runner_output"
    patched = patch_source(code[start:end], (
        (arguments, arguments + "        dynolean_native_timing_batch: int | None = None,\n"),
        (event, "        self._dynolean_native_timing_batch = dynolean_native_timing_batch\n"
                "        self._dynolean_timing_copy_stream = copy_stream\n"
                "        self.copy_event = torch.cuda.Event(\n"
                "            blocking=True, enable_timing=dynolean_native_timing_batch is not None\n"
                "        )"),
        (wait, "        native_timing_batch = self._dynolean_native_timing_batch\n"
               "        if native_timing_batch is not None:\n"
               "            native_wait_begin_ns = _native_timing.timeline.clock()\n" + wait + "\n"
               "        if native_timing_batch is not None:\n"
               "            native_wait_returned_ns = _native_timing.timeline.clock()"),
        (returned, "        if native_timing_batch is not None:\n"
                   "            _native_timing.timeline.output_materialized(\n"
                   "                native_timing_batch, self.model_runner_output, self._dynolean_timing_copy_stream,\n"
                   "                self.copy_event, native_wait_begin_ns, native_wait_returned_ns,\n"
                   "            )\n" + returned),
    ), source.name)
    code = code[:start] + patched.decode() + code[end:]
    imports = "from vllm.v1.outputs import ("
    return patch_source(code, ((imports, IMPORT + imports),), source.name)
