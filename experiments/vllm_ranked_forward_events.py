"""Bounded CUDA stream checkpoints in a single vLLM worker."""

from contextlib import contextmanager
from math import isfinite
from time import monotonic_ns


class RankedForwardEvents:
    def __init__(self, cuda, stream, capacity, *, clock=monotonic_ns):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("a positive event budget is required")
        self.clock = clock
        self.stream = stream
        self.rows = []
        self.clipped = False
        self.invalid = None
        self.origin = cuda.Event(enable_timing=True)
        self.pool = [(cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)) for _ in range(capacity)]
        # PyTorch initializes CUDA events lazily. Pay that cost before issuing offers.
        for pair in self.pool:
            for event in pair:
                event.record(stream)
        self.origin.record(stream)
        stream.synchronize()

    @contextmanager
    def forward(self, mode, stream, dispatch):
        if self.invalid or not self.pool:
            self.clipped = True
            yield
            return
        if stream != self.stream or mode == "ubatch":
            self.invalid = "the capture left the qualified single-stream forward path"
            yield
            return
        start, end = self.pool.pop()
        start.record(stream)
        host_begin = self.clock()
        try:
            yield
        except BaseException:
            self.invalid = "model forward failed"
            raise
        host_end = self.clock()
        end.record(stream)
        self.rows.append((mode, dispatch, host_begin, host_end, start, end))

    def snapshot(self, *, discard=False):
        receipt = {"schemaVersion": 1, "kind": "ranked-native-forward", "clipped": self.clipped, "batches": []}
        if discard or self.invalid or not self.rows:
            return {**receipt, "invalid": self.invalid or "capture stopped before a complete drained window"}
        self.stream.synchronize()
        for ordinal, (mode, dispatch, host_begin, host_end, start, end) in enumerate(self.rows, 1):
            offsets = [self.origin.elapsed_time(event) for event in (start, end)]
            if not all(isfinite(value) and value >= 0 for value in offsets):
                return {**receipt, "invalid": "CUDA event offsets are invalid", "batches": []}
            begin_ns, end_ns = (round(value * 1_000_000) for value in offsets)
            receipt["batches"].append({
                "ordinal": ordinal, "mode": mode, "dispatch": dispatch,
                "forwardBeginNs": host_begin, "forwardEndNs": host_end,
                "deviceBeginOffsetNs": begin_ns, "deviceEndOffsetNs": end_ns,
            })
        return {**receipt, "invalid": None}
