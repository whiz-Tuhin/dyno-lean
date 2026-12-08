import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments import sglang_decode_graph as graph
from experiments.gb300_engine_codesign import flush_readiness


class SGLangDecodeGraphTests(unittest.TestCase):
    def test_arguments_hold_prefill_and_capacity_fixed(self):
        worker = ["python", "--disable-cuda-graph", "--chunked-prefill-size", "512"]
        control = graph.decode_arguments(worker, False, kv_pool_tokens=262144)
        candidate = graph.decode_arguments(worker, True, kv_pool_tokens=262144)
        self.assertEqual(control[control.index("--cuda-graph-backend-decode") + 1], "disabled")
        self.assertEqual(candidate[candidate.index("--cuda-graph-backend-decode") + 1], "full")
        for argv in (control, candidate):
            self.assertEqual(argv[argv.index("--cuda-graph-backend-prefill") + 1], "disabled")
            self.assertEqual(argv[argv.index("--max-total-tokens") + 1], "262144")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            graph.check_arguments([*candidate, "--cuda-graph-config={}"], True, kv_pool_tokens=262144)
        with self.assertRaisesRegex(ValueError, "differ from the sealed --max-total-tokens"):
            graph.check_arguments(candidate, True, kv_pool_tokens=524288)

    def test_fifo_snapshots_subtract_warmup_for_actual_mode(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            fifo = directory / "decode.fifo"
            os.mkfifo(fifo)
            mode = SimpleNamespace(prefill=SimpleNamespace(backend="disabled"), decode=SimpleNamespace(backend="full"))
            with patch.object(graph, "_counters", None), patch.dict(os.environ, {
                    graph.FIFO_ENV: str(fifo), graph.OUTPUT_ENV: temp}):
                graph.record(True)  # Startup profiling is outside the observer's lifetime.
                graph.arm(mode)
                graph.record(True)
                before = directory / graph.BEFORE
                flush_readiness(fifo, before, (), receipt=before)
                graph.record(False)
                graph.record(True)
                graph.record(True)
                after = directory / graph.AFTER
                flush_readiness(fifo, after, (), receipt=after)
                self.assertEqual(graph.observed_delta(directory, True), {"NONE": 1, "FULL": 2})
                with self.assertRaisesRegex(ValueError, "invalid SGLang decode counter snapshot"):
                    graph.observed_delta(directory, False)
