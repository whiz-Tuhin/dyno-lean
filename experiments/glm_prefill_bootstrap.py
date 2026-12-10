"""Prefill-only import hook installed as sitecustomize in a sealed capture packet."""

from hashlib import sha256
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
import json
import os
from pathlib import Path
import socket
import sys


PACKET = Path(__file__).resolve().parents[1]
MANIFEST_HASH = "__DYNO_LEAN_MANIFEST_SHA256__"
TRACE_MODULES = {
    "tensorrt_llm._torch.pyexecutor.py_executor": "tensorrt_llm/_torch/pyexecutor/py_executor.py",
    "tensorrt_llm._torch.pyexecutor.kv_pool_adapter": "tensorrt_llm/_torch/pyexecutor/kv_pool_adapter.py",
    "tensorrt_llm._torch.pyexecutor.connectors.kv_pool": "tensorrt_llm/_torch/pyexecutor/connectors/kv_pool/__init__.py",
    "tensorrt_llm.grpc.openengine.servicer": "tensorrt_llm/grpc/openengine/servicer.py",
}
MARKERS = "tensorrt_llm.dyno_lean_glm_prefill"
FIRST_TOKEN = os.environ.get("DYNO_LEAN_GLM_FIRST_TOKEN") == "1"
PROBE = "tensorrt_llm/dyno_lean_glm_prefill.py"
HELPERS = {MARKERS: PROBE}
if os.environ.get("DYNO_LEAN_GLM_GRAPH_LAUNCH_STREAMS") == "1":
    HELPERS["tensorrt_llm.dyno_lean_glm_graph_launch_marker"] = "tensorrt_llm/dyno_lean_glm_graph_launch_marker.py"
OVERLAP_MODULES = {
    "kv_pool.mover.nixl": "kv_pool/mover/nixl.py",
    "tensorrt_llm._torch.pyexecutor.kv_pool_adapter": "tensorrt_llm/_torch/pyexecutor/kv_pool_adapter.py",
}
OVERLAP_MODE = os.environ.get("DYNO_LEAN_GLM_PEER_OVERLAP")
DEP16_OBSERVER = os.environ.get("DYNO_LEAN_GLM_DEP16_OBSERVER") == "1"
if os.environ.get("DYNO_LEAN_GLM_NATIVE_TRANSFERS") == "1":
    TRACE_MODULES["kv_pool.mover.nixl"] = "kv_pool/mover/nixl.py"
PATCHED = OVERLAP_MODULES if OVERLAP_MODE is not None else TRACE_MODULES
if DEP16_OBSERVER:
    PATCHED = {"tensorrt_llm._torch.pyexecutor.py_executor": TRACE_MODULES["tensorrt_llm._torch.pyexecutor.py_executor"]}
    PATCHED["tensorrt_llm._torch.disaggregation.orchestration.coordinator"] = (
        "tensorrt_llm/_torch/disaggregation/orchestration/coordinator.py")
    HELPERS = {"tensorrt_llm.dyno_lean_glm_dep16": "tensorrt_llm/dyno_lean_glm_dep16.py"}


class SealedSource(SourceFileLoader):
    def __init__(self, name, original, replacement):
        super().__init__(name, original)
        self.replacement = replacement

    def get_code(self, fullname):
        # Keep the wheel's module location for package imports and resource discovery.
        # Compile the verified replacement in memory without touching its bytecode cache.
        return compile(self.replacement, self.path, "exec")


class Overlay(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        markers = fullname in HELPERS and OVERLAP_MODE is None
        if fullname not in PATCHED and not markers:
            return None
        try:
            if OVERLAP_MODE not in (None, "0", "1"):
                raise ValueError("the overlap mode must be 0 or 1")
            raw_manifest = (PACKET / "overlay/manifest.json").read_bytes()
            if sha256(raw_manifest).hexdigest() != MANIFEST_HASH:
                raise ValueError("the overlay manifest differs from the capture packet")
            manifest = json.loads(raw_manifest)
            relative = HELPERS[fullname] if markers else PATCHED[fullname]
            replacement_file = PACKET / "overlay" / relative
            replacement = replacement_file.read_bytes()
            digest = sha256(replacement).hexdigest()
            if digest != manifest["overlaySha256"][relative]:
                raise ValueError("the overlay file differs from its manifest")
            if markers:
                loader = SealedSource(fullname, str(replacement_file), replacement)
                from importlib.util import spec_from_file_location

                spec = spec_from_file_location(fullname, str(replacement_file), loader=loader)
            else:
                spec = PathFinder.find_spec(fullname, path)
                if (spec is None or not spec.origin
                        or sha256(Path(spec.origin).read_bytes()).hexdigest() != manifest["sourceSha256"][relative]):
                    raise ValueError("the installed worker file differs from the pinned TensorRT-LLM source")
                if FIRST_TOKEN and fullname == "tensorrt_llm.grpc.openengine.servicer":
                    expected = manifest["firstTokenDependencySha256"]
                    if set(expected) != {"streaming.py", "formatting.py", "disagg.py"} or any(
                            sha256(Path(spec.origin).with_name(name).read_bytes()).hexdigest() != digest
                            for name, digest in expected.items()):
                        raise ValueError("OpenEngine first-token source dependencies differ from the sealed packet")
                spec.loader = SealedSource(fullname, spec.origin, replacement)
        except (KeyError, OSError, ValueError) as error:
            # Raising from a targeted import fails the worker. An exception from sitecustomize itself can be ignored.
            raise ImportError(f"GLM capture rejected {fullname}: {error}") from error
        receipt = {"module": fullname, "sha256": digest, "pid": os.getpid(),
                   "scope": os.environ["DYNO_LEAN_GLM_TRACE_SCOPE"]}
        if OVERLAP_MODE is not None:
            receipt["overlapMode"] = int(OVERLAP_MODE)
        print("DYNO_LEAN_GLM_IMPORT " + json.dumps(receipt), file=sys.stderr, flush=True)
        return spec


if FIRST_TOKEN:
    TRACE_MODULES["tensorrt_llm.executor.result"] = "tensorrt_llm/executor/result.py"
    if os.environ.get("DYNO_LEAN_GLM_RECEIVE_STAGES") == "1":
        TRACE_MODULES["tensorrt_llm._torch.disaggregation.transceiver"] = "tensorrt_llm/_torch/disaggregation/transceiver.py"
    if os.environ.get("DYNO_LEAN_GLM_HANDOFF_PHASES") == "1":
        coordinator = "tensorrt_llm._torch.disaggregation.orchestration.coordinator"
        TRACE_MODULES[coordinator] = "tensorrt_llm/_torch/disaggregation/orchestration/coordinator.py"
    if os.environ.get("DYNO_LEAN_GLM_IDLE_BATCH_MODE"):
        TRACE_MODULES["tensorrt_llm._torch.pyexecutor.executor_request_queue"] = "tensorrt_llm/_torch/pyexecutor/executor_request_queue.py"


if os.environ.get("DYNO_LEAN_GLM_PREFILL_TRACE") == "1" or FIRST_TOKEN or OVERLAP_MODE is not None or DEP16_OBSERVER:
    # The TRT-LLM MPI launcher can forward role environment as literals. Compute the scope inside the worker.
    # A spawned worker can inherit its parent's already qualified scope.
    prefix = os.environ.setdefault("DYNO_LEAN_GLM_TRACE_BASE_SCOPE",
                                   os.environ.get("DYNO_LEAN_GLM_TRACE_SCOPE", "glm-c640"))
    job = os.environ.get("SLURM_JOB_ID", "local")
    os.environ["DYNO_LEAN_GLM_TRACE_SCOPE"] = f"{prefix}/{job}/{socket.gethostname()}"
    sys.meta_path.insert(0, Overlay())
