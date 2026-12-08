"""Check the compact observer against the pinned ModelRunner startup order."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments import sglang_decode_graph
from experiments.prepare_sglang_compact_serving import patch_observer, patch_runner
from experiments.sglang_compact_serving import CAPTURE_SIZES


# Only the ModelRunner methods and source anchors involved in the startup regression.
RUNNER_SOURCE = b'''class ModelRunner:
    def __init__(self):
        self.device = "cuda"
        self.is_draft_worker = False
        self.ps = SimpleNamespace(tp_size=1, pp_size=1)
        self.spec_algorithm = SimpleNamespace(is_none=lambda: True)
        events.append("constructor")
        if _dyno_graph.enabled and not self.is_draft_worker:
            if (self.device != 'cuda' or self.ps.tp_size != 1 or self.ps.pp_size != 1
                    or not self.spec_algorithm.is_none()):
                raise RuntimeError('SGLang decode graph counters require a single-rank CUDA target')
            _dyno_graph.arm(get_exec().graph.cuda_graph_config)

    def init_cuda_graphs(self):
        capture = capture_cuda_graphs(model_runner=self)
        self.decode_cuda_graph_runner = capture.decode.runner
        self.graph_time_usage = capture.time_usage

    def init_routed_experts_capturer(self):
        pass

    def forward(self, forward_batch, output):
        if _dyno_graph.enabled and forward_batch.forward_mode.is_decode():
            _dyno_graph.record(output.can_run_graph)
        return output
'''


class CompactServingLifecycleTests(unittest.TestCase):
    def test_attestation_waits_for_native_capture_and_measures_eager_and_graph(self):
        for full in (False, True):
            with self.subTest(full=full), TemporaryDirectory() as temp, patch.dict(
                    os.environ, {sglang_decode_graph.FIFO_ENV: str(Path(temp) / "observe"),
                                 sglang_decode_graph.OUTPUT_ENV: temp}):
                observed = {"__name__": "experiments.compact_lifecycle_fixture", "__package__": "experiments"}
                exec(compile(patch_observer(Path(sglang_decode_graph.__file__).read_bytes()), "<observer>", "exec"),
                     observed)
                observed["Thread"] = lambda **kwargs: SimpleNamespace(start=lambda: None)
                events = []

                def arm(config, runner):
                    events.append("native attestation")
                    observed["arm"](config, runner)

                mode = "full" if full else "disabled"
                config = SimpleNamespace(prefill=SimpleNamespace(backend="disabled"),
                                         decode=SimpleNamespace(backend=mode))
                native_runner = (SimpleNamespace(capture_bs=list(CAPTURE_SIZES), raw_bs=9, bs=9,
                                                 _replay_graph_key=SimpleNamespace(size=9))
                                 if full else None)

                def capture_cuda_graphs(model_runner):
                    self.assertEqual(events, ["constructor", "KV", "attention"])
                    events.append("graph capture")
                    return SimpleNamespace(decode=SimpleNamespace(runner=native_runner), time_usage={})

                runtime = {
                    "events": events,
                    "SimpleNamespace": SimpleNamespace,
                    "get_exec": lambda: SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=config)),
                    "capture_cuda_graphs": capture_cuda_graphs,
                    "_dyno_graph": SimpleNamespace(enabled=True, arm=arm, record=observed["record"]),
                }
                exec(compile(patch_runner(RUNNER_SOURCE), "<pinned ModelRunner anchors>", "exec"), runtime)
                runner = runtime["ModelRunner"]()
                self.assertIsNone(observed["_counters"])
                events.extend(("KV", "attention"))
                runner.init_cuda_graphs()
                self.assertEqual(events, ["constructor", "KV", "attention", "graph capture", "native attestation"])
                self.assertIs(runner.decode_cuda_graph_runner, native_runner)
                self.assertEqual(observed["_counters"].capture_sizes, CAPTURE_SIZES if full else ())

                forward = SimpleNamespace(batch_size=9, forward_mode=SimpleNamespace(is_decode=lambda: True))
                runner.forward(forward, SimpleNamespace(can_run_graph=full))
                self.assertEqual(observed["_counters"].shapes, {(9, 9 if full else 0): 1})
