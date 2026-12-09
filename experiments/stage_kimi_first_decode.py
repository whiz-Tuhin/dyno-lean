"""Build a trace-only Python overlay for Kimi K3.1 Pro vLLM int-96c."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from textwrap import indent

from .vllm_nixl_receive_probe import patch_source


REVISION = "2b096412faa28485e8c1c2b9dac8e0ba803927c6"
PROBE = "vllm/v1/dyno_lean_first_decode.py"
NATIVE_EVENTS = "vllm/v1/vllm_ranked_forward_events.py"
REQUEST = "vllm/v1/request.py"
SCHEDULER = "vllm/v1/core/sched/scheduler.py"
SCHEDULER_OUTPUT = "vllm/v1/core/sched/output.py"
MODEL_RUNNER = "vllm/v1/worker/gpu/model_runner.py"
ENGINE_CORE = "vllm/v1/engine/core.py"
GPU_WORKER = "vllm/v1/worker/gpu_worker.py"
NIXL_BASE = "vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py"
NIXL_PUSH = "vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_worker.py"
SOURCE = {
    REQUEST: "8f98093de8e61138a444ab3dfdb1a1cc77bced2d11363cf144a054fdae89c204",
    SCHEDULER: "f88ea608b49dd8ca651812e36446e64b61b3e4684d228df766781067a61e09b8",
    SCHEDULER_OUTPUT: "d0a47e0db274185d08fb2de9d348bba29170bbf91705d2be219eb5c2fbb16e6e",
    MODEL_RUNNER: "d771633e46a5ada43dd2e02878ef5d5f0e6d302e2a4bfcba1bf7d0671c014df6",
    ENGINE_CORE: "c282ec9bd45035645485307f8a46a196e13221a5fcb7453e3d773b4c6bf07178",
    GPU_WORKER: "9e95351d6cd7a7a836996ad326a418789c5b2caa4646017c2e64d615546ad118",
    NIXL_BASE: "933d6b6bead21b41d4803a5ffdcfdf676278b321d654af1c7497a20f47e31934",
    NIXL_PUSH: "cc8e777d07b3f16a994cc20654d97acc4664f0e2f4680e2343f0865a80b42d34",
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
    nixl_trace_import = logger + (
        "from vllm.v1.dyno_lean_first_decode import (\n"
        "    ENABLED as DYNO_LEAN_TRACE,\n    record_receive_boundary,\n)\n"
    )
    push_notifications = "            self._recving_transfers.setdefault(req_id, [])\n"
    begin_receive_processing = "        direct_device_recving = set[str]()\n"
    connector_ready = "        self._sync_device_after_direct_recv(direct_device_recving)\n"
    rpc_profile = "        self.model_executor.profile(\n            is_start,"
    profile_check = "        # Check if profiling is enabled\n"
    core_logger = "from vllm.logger import configure_logging, init_logger\n"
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
        ENGINE_CORE: (
            (core_logger, core_logger + "from vllm.v1.dyno_lean_first_decode import NATIVE_EVENTS_DIR\n"),
            (rpc_profile, "        if NATIVE_EVENTS_DIR and (self.scheduler.has_unfinished_requests() or self.batch_queue):\n"
             "            if is_start:\n                raise RuntimeError('native events require a drained decode engine')\n"
             "            profiler_kwargs = {'dyno_lean_discard': True}\n" + rpc_profile),
        ),
        GPU_WORKER: (
            (logger, logger + "from vllm.v1.dyno_lean_first_decode import NATIVE_EVENTS_DIR, native_profile_control\n"),
            (profile_check, "        if NATIVE_EVENTS_DIR:\n"
             "            native_profile_control(self, is_start, profile_prefix, max_iterations, profiler_kwargs)\n"
             "            return\n" + profile_check),
        ),
        NIXL_PUSH: (
            (logger, nixl_trace_import),
            (push_notifications, push_notifications + "            if DYNO_LEAN_TRACE:\n"
             "                record_receive_boundary((req_id,), 'push-notifications')\n"),
        ),
        NIXL_BASE: (
            (logger, nixl_trace_import),
            (begin_receive_processing, begin_receive_processing + "        if DYNO_LEAN_TRACE:\n"
             "            traced_retries = done_recving & self._k31_attempts.keys() if _K31_PEER_RETRY else set()\n"),
            (connector_ready, connector_ready + "        if DYNO_LEAN_TRACE and direct_device_recving:\n"
             "            record_receive_boundary(direct_device_recving - traced_retries, 'connector-ready')\n"),
        ),
    }
    files = {PROBE: probe, NATIVE_EVENTS: Path(__file__).with_name("vllm_ranked_forward_events.py").read_bytes()}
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
