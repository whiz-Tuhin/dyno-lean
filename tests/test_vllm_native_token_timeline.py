import __future__
import ast
from contextlib import nullcontext
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments import vllm_decode_graph, vllm_early_receive, vllm_native_token_timeline as native
from experiments.vllm_token_production import TokenProduction


SOURCE = os.environ.get("DYNO_LEAN_PINNED_VLLM_SOURCE_DIR")


class Gpu:
    def __init__(self):
        self.records = 0
        self.completed = 0
        self.waits = 0
        self.reads = 0

    def event(self, **flags):
        gpu = self

        class Event:
            timing = flags["enable_timing"]

            def record(self, stream):
                gpu.records += 1
                self.position = gpu.records

            def synchronize(self):
                gpu.waits += 1
                gpu.completed = gpu.records

            def elapsed_time(self, other):
                if not self.timing or not other.timing or other.position > gpu.completed:
                    raise RuntimeError("event timestamp queried before its native wait")
                gpu.reads += 1
                return (other.position - self.position) / 1_000

        return Event()


def run_node(node, namespace):
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, "<pinned-vllm-overlay-test>", "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace[node.name]


@unittest.skipUnless(SOURCE, "set DYNO_LEAN_PINNED_VLLM_SOURCE_DIR to run source composition smoke tests")
class NativeTimelineOverlayTests(unittest.TestCase):
    def setUp(self):
        source = Path(SOURCE)
        sources = {name: source / name for name in ("core.py", "model_runner.py", "async_utils.py")}
        core, runner, output = sources.values()
        self.patched = {
            "core.py": native.instrument_core(core, vllm_early_receive.compose_core(core, capture_capacity=True)),
            "model_runner.py": native.instrument_runner(runner, vllm_decode_graph.instrument_runner(runner)),
            "async_utils.py": native.instrument_async_output(output),
        }
        for name, patched in self.patched.items():
            compile(patched, name, "exec")
            self.assertEqual(patched.count(b".synchronize("), sources[name].read_bytes().count(b".synchronize("))
            self.assertNotIn(b"record_function", patched)

    def test_profile_intercept_only_applies_to_native_workers(self):
        core = next(node for node in ast.parse(self.patched["core.py"]).body
                    if isinstance(node, ast.ClassDef) and node.name == "EngineCore")
        profile = next(node for node in core.body if isinstance(node, ast.FunctionDef) and node.name == "profile")
        calls = []
        timing = SimpleNamespace(path=None, profile=lambda start, drained: calls.append(("native", start, drained)))
        engine = SimpleNamespace(scheduler=SimpleNamespace(has_unfinished_requests=lambda: False), batch_queue=None,
                                 model_executor=SimpleNamespace(profile=lambda start, *_, **__: calls.append(("torch", start))))
        profile = run_node(profile, {"_native_timing": timing, "_token_production": TokenProduction(None)})
        profile(engine, True)
        profile(engine, False)
        timing.path = Path("native.json")
        profile(engine, True)
        profile(engine, False)
        self.assertEqual(calls, [("torch", True), ("torch", False), ("native", True, True), ("native", False, True)])

    def test_native_copy_wait_proves_completion_before_reading_timing_events(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        production = TokenProduction(directory / "production.json")
        timing = native.NativeTimingProbe(directory / "native.json")
        self.enterContext(patch.object(native.token_production, "trace", production))
        self.enterContext(patch.object(native, "MAX_BATCHES", 1))
        gpu = Gpu()
        main, copy = SimpleNamespace(device=0, index=0), SimpleNamespace(device=0, index=1)
        copy.wait_stream = lambda _: None
        timing.prime(main, gpu.event)
        timing.profile(True, drained=True)
        production.remember(SimpleNamespace(request_id="attempt", external_req_id="offer"))
        schedule = SimpleNamespace(total_num_scheduled_tokens=1, num_scheduled_tokens={"attempt": 1})

        def execute(scheduled, *, non_block):
            batch = production.current.get()
            with timing.timeline.forward(batch, "FULL", main):
                pass
            self.assertTrue(timing.timeline.sampled(batch, main))
            return batch

        producing = timing.execute(SimpleNamespace(execute_model=execute), schedule)
        output = next(node for node in ast.parse(self.patched["async_utils.py"]).body
                      if isinstance(node, ast.ClassDef) and node.name == "AsyncOutput")
        output.bases = []
        native_output = run_node(output, {"torch": SimpleNamespace(cuda=SimpleNamespace(Event=gpu.event)),
                                          "stream": lambda *_: nullcontext(), "async_copy_to_np": lambda value: value,
                                          "_native_timing": timing, "_token_production": production})
        result = SimpleNamespace(req_ids=["attempt"], prompt_logprobs_dict={}, prompt_token_id_logprobs_dict={})
        samples = SimpleNamespace(sampled_token_ids=SimpleNamespace(tolist=lambda: [[17, 99]]), logprobs_tensors=None,
                                  sampling_mask_tensors=None, num_nans=None)
        native_output = native_output(result, samples, SimpleNamespace(tolist=lambda: [1]), main, copy, False, None,
                                      dynolean_native_timing_batch=producing)
        native_output._dynolean_token_production_batch = producing
        self.assertIs(native_output.get_output(), result)
        self.assertEqual(result.sampled_token_ids, [[17]])
        timing.timeline.output_retrieved(result)
        timing.timeline.output_applied(result)
        production.consume(schedule, result, {0: SimpleNamespace(outputs=[SimpleNamespace(request_id="attempt",
                                                                                         new_token_ids=[17])])})
        self.assertEqual((gpu.waits, gpu.reads), (1, 0))
        timing.profile(False, drained=True)
        self.assertEqual((gpu.waits, gpu.reads), (1, 4))
        receipt = json.loads(timing.path.read_bytes())
        self.assertFalse(receipt["invalid"])
        self.assertEqual(receipt["produced"], [{"attemptId": "attempt", "ordinal": 1, "batch": 1, "tokenId": 17}])
