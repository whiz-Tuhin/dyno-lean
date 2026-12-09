"""Build a trace-only Python overlay for Kimi K3.1 Pro vLLM int-96c."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from textwrap import indent

from .vllm_nixl_receive_probe import patch_source


REVISION = "2b096412faa28485e8c1c2b9dac8e0ba803927c6"
PROBE = "vllm/v1/dyno_lean_first_decode.py"
REQUEST = "vllm/v1/request.py"
SCHEDULER = "vllm/v1/core/sched/scheduler.py"
SCHEDULER_OUTPUT = "vllm/v1/core/sched/output.py"
MODEL_RUNNER = "vllm/v1/worker/gpu/model_runner.py"
SOURCE = {
    REQUEST: "8f98093de8e61138a444ab3dfdb1a1cc77bced2d11363cf144a054fdae89c204",
    SCHEDULER: "f88ea608b49dd8ca651812e36446e64b61b3e4684d228df766781067a61e09b8",
    SCHEDULER_OUTPUT: "d0a47e0db274185d08fb2de9d348bba29170bbf91705d2be219eb5c2fbb16e6e",
    MODEL_RUNNER: "d771633e46a5ada43dd2e02878ef5d5f0e6d302e2a4bfcba1bf7d0671c014df6",
}


def wrap(line, mode):
    indentation = " " * (len(line) - len(line.lstrip()))
    marker = f"forward_marker(scheduler_output, input_batch, self, {mode!r})"
    return indentation + f"with {marker}:\n" + indent(line, "    ")


def stage(source, output):
    originals = {name: (source / name).read_bytes() for name in SOURCE}
    for name, raw in originals.items():
        if sha256(raw).hexdigest() != SOURCE[name]:
            raise ValueError(f"{name} does not match the pinned Kimi engine {REVISION}")
    probe = Path(__file__).with_name("vllm_ranked_first_decode.py").read_bytes()
    req_method = "        return cls(\n            request_id=request.request_id,"
    req_return = "            block_hashes=block_hashes,\n        )\n\n    def append_output_token_ids("
    schedule_return = "        return scheduler_output\n\n    def _build_kv_connector_meta("
    receive = "                self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)"
    logger = "from vllm.logger import init_logger\n"
    full = "            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)"
    ubatch = ("                    model_output = self.ubatch_runner.run(\n"
              "                        self.model, model_inputs, ubatch_state\n                    )")
    piecewise = ("                    model_output = self.cudagraph_manager.run_pw_graph(\n"
                 "                        self.model, model_inputs\n                    )")
    eager = "                    model_output = self.model(**model_inputs)"
    replacements = {
        REQUEST: (
            ("from vllm.v1.engine import (", "from vllm.v1.dyno_lean_first_decode import (\n"
             "    ENABLED as DYNO_LEAN_TRACE,\n    remember_request,\n)\n"
             "from vllm.v1.engine import ("),
            (req_method, req_method.replace("return cls(", "native = cls(")),
            (req_return, req_return.replace("\n\n    def", "\n        if DYNO_LEAN_TRACE:\n"
                                            "            remember_request(native, request)\n        return native\n\n    def")),
        ),
        SCHEDULER: (
            (logger, logger + "from vllm.v1.dyno_lean_first_decode import (\n"
             "    ENABLED as DYNO_LEAN_TRACE,\n    attach_batch,\n    reported_ready,\n)\n"),
            (schedule_return, "        if DYNO_LEAN_TRACE:\n            attach_batch(self, scheduler_output)\n" + schedule_return),
            (receive, receive + "\n                if DYNO_LEAN_TRACE:\n                    reported_ready(req, kv_connector_output)"),
        ),
        SCHEDULER_OUTPUT: (
            ("    @classmethod\n    def make_empty(cls) -> \"SchedulerOutput\":",
             "    dyno_lean_first_decode: dict | None = None\n\n"
             "    @classmethod\n    def make_empty(cls) -> \"SchedulerOutput\":"),
        ),
        MODEL_RUNNER: (
            (logger, logger + "from vllm.v1.dyno_lean_first_decode import forward_marker\n"),
            (full, wrap(full, "full")),
            (ubatch, wrap(ubatch, "ubatch")),
            (piecewise, wrap(piecewise, "piecewise")),
            (eager, wrap(eager, "eager")),
        ),
    }
    files = {PROBE: probe}
    for name, edits in replacements.items():
        files[name] = patch_source(originals[name].decode(), edits, name)
    for name, raw in files.items():
        compile(raw, name, "exec")
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    manifest = {"engineRevision": REVISION, "sourceSha256": SOURCE,
                "overlaySha256": {name: sha256(raw).hexdigest() for name, raw in files.items()}}
    (output / "ranked-first-decode-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.source, args.output)


if __name__ == "__main__":
    main()
