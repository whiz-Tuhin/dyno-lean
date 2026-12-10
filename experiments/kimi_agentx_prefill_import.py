"""Load the staged prefill instrumentation without modifying the installed vLLM package."""

from hashlib import sha256
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
from importlib.util import spec_from_file_location
import json
from pathlib import Path
import sys


ENGINE_REVISION = "dbbc9e310d9b1bf6f9499bc27136686245acc7c7"
OBSERVER = "vllm/v1/dyno_lean_prefill_reuse_shadow.py"
MODEL_RUNNER = "vllm/v1/worker/gpu/model_runner.py"
FORWARD_EVENTS = "vllm/v1/vllm_ranked_forward_events.py"
BLOCK_POOL = "vllm/v1/core/block_pool.py"
KV_CACHE_MANAGER = "vllm/v1/core/kv_cache_manager.py"
CONNECTOR_OUTPUT = "vllm/distributed/kv_transfer/kv_connector/utils.py"
STORE_DATA = "vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/data.py"
STORE_SCHEDULER = "vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/scheduler.py"
DECODE_PROBE = "vllm/v1/dyno_lean_kimi_decode_handoff.py"
DECODE_ORIGINALS = frozenset(("vllm/v1/request.py", "vllm/v1/core/sched/scheduler.py",
                             "vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py"))
ORIGINALS = frozenset((
    "vllm/v1/request.py",
    "vllm/v1/core/sched/scheduler.py",
    "vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/worker.py",
))


class OverlayLoader(SourceFileLoader):
    def __init__(self, fullname, path, overlay):
        super().__init__(fullname, str(path))
        self.overlay = overlay

    def get_code(self, fullname):
        return compile(self.overlay.read_bytes(), str(self.overlay), "exec", dont_inherit=True)


class OverlayFinder(MetaPathFinder):
    def __init__(self, modules):
        self.modules = modules

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.modules:
            return None
        original, overlay = self.modules[fullname]
        if original is None:
            return spec_from_file_location(fullname, overlay)
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.origin is None or Path(spec.origin).resolve() != original:
            raise ImportError(f"{fullname} no longer resolves to the pinned vLLM installation")
        spec.loader = OverlayLoader(fullname, original, overlay)
        return spec


def install(overlay):
    overlay = Path(overlay)
    metadata = json.loads((overlay / "prefill-reuse-manifest.json").read_bytes())
    originals, staged = metadata["sourceSha256"], metadata["overlaySha256"]
    expected_originals = ORIGINALS | {MODEL_RUNNER, BLOCK_POOL, KV_CACHE_MANAGER} if metadata.get("prefixDestination") else (
        ORIGINALS | {MODEL_RUNNER} if metadata.get("prefixForward") else ORIGINALS)
    if metadata.get("prefixCausalReports"):
        expected_originals = expected_originals | {CONNECTOR_OUTPUT, STORE_DATA}
    expected_modules = {OBSERVER, FORWARD_EVENTS} if metadata.get("prefixForward") else {OBSERVER}
    expected_staged = (expected_originals - {KV_CACHE_MANAGER}) | expected_modules
    if metadata.get("storePressure"):
        expected_originals |= {KV_CACHE_MANAGER, STORE_SCHEDULER}
        expected_staged |= {KV_CACHE_MANAGER, STORE_SCHEDULER}
    if metadata.get("lookupService"):
        expected_originals |= {STORE_SCHEDULER}
        expected_staged |= {STORE_SCHEDULER}
    if (metadata["engineRevision"] != ENGINE_REVISION or originals.keys() != expected_originals
            or staged.keys() != expected_staged):
        raise ValueError("expected the pinned AgentX prefill overlay")
    install_modules(overlay, originals, staged)


def install_decode(overlay):
    overlay = Path(overlay)
    metadata = json.loads((overlay / "decode-handoff-manifest.json").read_bytes())
    originals, staged = metadata["sourceSha256"], metadata["overlaySha256"]
    expected = DECODE_ORIGINALS | {MODEL_RUNNER} if metadata.get("deviceForward") is True else DECODE_ORIGINALS
    helpers = {DECODE_PROBE, FORWARD_EVENTS} if MODEL_RUNNER in expected else {DECODE_PROBE}
    if (metadata["kind"] != "kimi-agentx-decode-handoff" or metadata["engineRevision"] != ENGINE_REVISION
            or originals.keys() != expected or staged.keys() != expected | helpers):
        raise ValueError("expected the pinned AgentX decode handoff overlay")
    install_modules(overlay, originals, staged)


def install_modules(overlay, originals, staged):
    vllm = PathFinder.find_spec("vllm")
    if vllm is None or not vllm.submodule_search_locations or len(vllm.submodule_search_locations) != 1:
        raise ValueError("expected one vLLM package in the prefill process")
    root = Path(vllm.submodule_search_locations[0]).resolve().parent
    for name, digest in originals.items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"installed vLLM file differs from the pinned image: {name}")
    modules = {}
    for name, expected in staged.items():
        candidate = overlay / name
        if sha256(candidate.read_bytes()).hexdigest() != expected:
            raise ValueError(f"staged vLLM file differs from its manifest: {name}")
        original = (root / name).resolve() if name in originals else None
        module = ".".join(Path(name).with_suffix("").parts)
        if module in sys.modules:
            raise ValueError(f"instrumentation must start before importing {module}")
        modules[module] = (original, candidate.resolve())
    sys.meta_path.insert(0, OverlayFinder(modules))
