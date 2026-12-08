"""Follow the first emitted token through vLLM's async output path."""

from pathlib import Path
from time import monotonic_ns

from dynosim.capture import sha256
from .vllm_nixl_receive_probe import patch_source


SOURCE_SHA256 = "0e254a57005742254c36f159fd2d9fef0abd93dfaab45316cbbce3db6f61ff9c"
ENV = "DYNO_LEAN_FIRST_OUTPUT"


class FirstOutput:
    def __init__(self, gpu):
        self.gpu = gpu
        self.pending = set()
        self.retrieved = {}
        self.rows = {}
        self.copy_events = {}
        self.invalid = False

    def begin(self, attempts, pass_id, stream):
        if not self.pending or self.gpu.clock_start is None or self.gpu.closed:
            return None
        tracked = self.pending.intersection(attempts)
        if not tracked:
            return None
        if stream.device != self.gpu.stream.device:
            self.invalid = True
            return None
        return pass_id, tracked, monotonic_ns()

    def finish(self, marker, result, event, wait_start, wait_end):
        if marker is None:
            return
        pass_id, tracked, begin = marker
        tokens = {attempt: raw[0] for attempt, raw in zip(result.req_ids, result.sampled_token_ids, strict=True)
                  if attempt in tracked and raw}
        if tokens:
            self.retrieved[id(result)] = (result, pass_id, begin, wait_start, wait_end, monotonic_ns(), tokens, event)

    def scheduler(self, native, results, pass_id):
        record = self.retrieved.pop(id(native), None)
        if record is None:
            return
        _, producer_pass, begin, wait_start, wait_end, retrieved, tokens, event = record
        now = monotonic_ns()
        for batch in results.values():
            for output in batch.outputs:
                attempt, emitted = output.request_id, output.new_token_ids
                if attempt not in tokens or attempt not in self.pending or not emitted:
                    continue
                if tokens[attempt] != emitted[0]:
                    self.invalid = True
                    continue
                self.rows[attempt] = {"producerPass": producer_pass, "resultPass": pass_id,
                                      "tokenId": emitted[0], "copyBeginNs": begin, "waitStartNs": wait_start,
                                      "waitEndNs": wait_end, "retrievedNs": retrieved, "schedulerNs": now}
                self.copy_events[attempt] = event
                self.pending.remove(attempt)

    def boundary(self, outputs, edge):
        if not self.rows:
            return
        for output in outputs.outputs:
            if output.new_token_ids and (row := self.rows.get(output.request_id)) is not None and edge not in row:
                row[edge] = monotonic_ns()

    def snapshot(self, offset):
        elapsed = {}
        for attempt, event in self.copy_events.items():
            event_id = id(event)
            if event_id not in elapsed:
                elapsed[event_id] = offset(event)
            self.rows[attempt]["copyOffsetNs"] = elapsed[event_id]
        return {"invalid": self.invalid, "rows": self.rows}


def instrument_async_output(source: Path) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != SOURCE_SHA256:
        raise ValueError("async output differs from the pinned source")
    code = raw.decode()
    start = code.index("class AsyncOutput(")
    end = code.index("    def get_kv_connector_output", start)
    imports = "from vllm.v1.outputs import"
    if code.count(imports) != 1:
        raise ValueError("unexpected pinned async output imports")
    event = "        self.copy_event = torch.cuda.Event(blocking=True)"
    wait = "        self.copy_event.synchronize()"
    result = "        return self.model_runner_output"
    instrumented = patch_source(code[start:end], (
        (event, "        _probe = _output_trace.outputs\n"
         "        self._first_output = None if _probe is None else _probe.begin(\n"
         "            model_runner_output.req_ids, _output_trace.pass_id, copy_stream)\n"
         "        self.copy_event = torch.cuda.Event(blocking=True, enable_timing=self._first_output is not None)"),
        (wait, "        _tracked = self._first_output is not None\n"
         "        _wait_start = _monotonic_ns() if _tracked else 0\n" + wait + "\n"
         "        _wait_end = _monotonic_ns() if _tracked else 0"),
        (result, "        if _tracked:\n"
         "            _output_trace.outputs.finish(self._first_output, self.model_runner_output, self.copy_event,\n"
         "                                         _wait_start, _wait_end)\n" + result),
    ), source.name).decode()
    code = code[:start] + instrumented + code[end:]
    code = code.replace(imports, "from time import monotonic_ns as _monotonic_ns\n"
                        "from experiments.vllm_passive_handoff import trace as _output_trace\n" + imports)
    compile(code, source.name, "exec")
    return code.encode()
