"""CUDA event boundaries for the first decode forward in the pinned runner."""

from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from time import monotonic_ns

from dynosim.capture import sha256
from .vllm_nixl_receive_probe import patch_source


SOURCE_SHA256 = "25d555c2d2b7d25bea48bba4696d47f343a228eab29ef2631f231d60128817f2"


class ForwardEvents:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.lock = Lock()
        self.stream = None
        self.clock_start = None
        self.closed = False
        self.invalid = False
        self.pool = []
        self.batches = []

    def anchor(self):
        # Take the narrowest idle-stream bracket. Called outside the serving window.
        brackets = []
        for _ in range(3):
            event = self.cuda.Event(enable_timing=True)
            before = monotonic_ns()
            event.record(self.stream)
            event.synchronize()
            after = monotonic_ns()
            brackets.append((before, after, event))
        return min(brackets, key=lambda row: row[1] - row[0])

    def arm(self):
        if self.stream is None:
            raise ValueError("no decode runner stream was observed in warmup")
        with self.cuda.device(self.stream.device):
            self.pool = [(self.cuda.Event(enable_timing=True), self.cuda.Event(enable_timing=True))
                         for _ in range(self.capacity)]
            # PyTorch CUDA events initialize lazily on first record.
            for start, end in self.pool:
                start.record(self.stream)
                end.record(self.stream)
            self.stream.synchronize()
            self.clock_start = self.anchor()

    @contextmanager
    def forward(self, request_ids, rows, pass_id, device, mode):
        if self.stream is None:
            from torch import cuda

            self.cuda = cuda
            self.stream = cuda.current_stream(device)
        if self.clock_start is None or self.closed:
            yield
            return
        attempts = sorted(attempt for attempt in request_ids if attempt in rows
                          and rows[attempt].get("submittedPass") == pass_id)
        if not attempts:
            yield
            return
        with self.lock:
            if self.closed:
                yield
                return
            if not self.pool or self.cuda.current_stream(device) != self.stream:
                self.invalid = True
                yield
                return
            start, end = self.pool.pop()
            start.record(self.stream)
            yield
            end.record(self.stream)
            self.batches.append((pass_id, mode, len(request_ids), attempts, start, end))

    def stop(self, first_output=None) -> dict:
        with self.lock:
            self.closed = True
            with self.cuda.device(self.stream.device):
                before, after, last = self.anchor()
                origin_before, origin_after, first = self.clock_start
                def offset(event):
                    return round(first.elapsed_time(event) * 1_000_000)

                return {"invalid": self.invalid, "clockStartNs": [origin_before, origin_after],
                        "clockEndNs": [before, after], "deviceElapsedNs": offset(last),
                        **({"firstOutput": first_output.snapshot(offset)} if first_output is not None else {}),
                        "batches": [{"pass": pass_id, "mode": mode, "batchSize": size, "attemptIds": attempts,
                                     "startOffsetNs": offset(start), "endOffsetNs": offset(end)}
                                    for pass_id, mode, size, attempts, start, end in self.batches]}


def instrument_runner(source: Path) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != SOURCE_SHA256:
        raise ValueError("GPU model runner differs from the pinned source")
    anchors = (
        ("            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)", "FULL"),
        ("                    model_output = self.cudagraph_manager.run_pw_graph(\n"
         "                        self.model, model_inputs\n                    )", "PIECEWISE"),
        ("                    model_output = self.model(**model_inputs)", "EAGER"),
    )
    imports = "from vllm.logger import init_logger"
    replacements = [(imports, "from experiments.vllm_passive_handoff import trace as _handoff\n" + imports)]
    for statement, mode in anchors:
        indent = statement[:len(statement) - len(statement.lstrip())]
        # Keep the existing call path and do not instrument graph capture or ubatches.
        replacements.append((statement, f"{indent}with _handoff.forward(input_batch.req_ids, self.device, {mode!r}):\n"
                             + "\n".join("    " + line for line in statement.splitlines())))
    return patch_source(raw.decode(), replacements, source.name)
