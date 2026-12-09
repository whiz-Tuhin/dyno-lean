"""Apply a G3-only lookup policy to the pinned vLLM adapter in the experiment."""

import ast
import hashlib
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
import json
import os
from pathlib import Path
import sys

MODULE = "vllm.v1.kv_offload.tiering.kvcr.manager"


def configure(module, source, skip, audit_gate=None):
    # Retain the installed adapter's validation and request-scoped lookup.
    parsed = ast.parse(source)
    adapter = next(node for node in parsed.body if getattr(node, "name", None) == "KVCRSecondaryTierManager")
    lookup = next(node for node in adapter.body if getattr(node, "name", None) == "lookup")
    [binding] = [node for node in lookup.body if isinstance(node, ast.Assign) and
                 any(isinstance(target, ast.Tuple) and [getattr(term, "id", None) for term in target.elts] == ["status", "_"]
                     for target in node.targets)]
    if not any(isinstance(node, ast.Attribute) and node.attr == "query" for node in ast.walk(binding.value)):
        raise ImportError("The installed KVCR adapter no longer uses its pinned lookup")
    binding.targets[0].elts[1].id = "tier"
    lookup.decorator_list = []
    lookup.body.insert(lookup.body.index(binding) + 1, ast.parse(
        "if _skip_disk and status is QueryStatus.FETCHABLE and tier is CacheTier.G3:\n"
        "    return LookupResult.MISS\n"
    ).body[0])
    scope = {**vars(module), "_skip_disk": skip}
    if audit_gate is not None:
        gate = Path(audit_gate)
        frozen = False

        def freeze(adapter):
            nonlocal frozen
            if frozen or not gate.is_file():
                return
            core = adapter._kvcr._core
            if not core._key_history_enabled:
                raise RuntimeError("The timed G3 arm requires a native priming history")
            core._key_history_enabled = False
            ack = gate.with_suffix(".ack")
            temporary = gate.with_suffix(".partial")
            witness = {"agent": core.nixl_agent_name, "pid": os.getpid(), "through": core._key_history_sequence}
            if "VLLM_BATCH_INVARIANT" in os.environ:
                from vllm import envs

                witness["batchInvariant"] = envs.VLLM_BATCH_INVARIANT is True
            temporary.write_text(json.dumps(witness) + "\n")
            temporary.replace(ack)
            frozen = True

        scope["_freeze_seed_history"] = freeze
        lookup.body.insert(0, ast.parse("_freeze_seed_history(self)").body[0])
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, lookup], type_ignores=[]))
    exec(compile(tree, module.__file__, "exec"), scope)
    module.KVCRSecondaryTierManager.lookup = scope["lookup"]


class AdmissionLoader(SourceFileLoader):
    def __init__(self, name, path, mode):
        super().__init__(name, path)
        self.mode = mode

    def exec_module(self, module):
        super().exec_module(module)
        source = Path(self.path).read_bytes()
        configure(module, source, self.mode == "skip", os.environ.get("DYNO_LEAN_KVCR_G3_AUDIT_GATE"))
        print("DYNO_LEAN_KVCR_G3_ADMISSION " + json.dumps({
            "mode": self.mode, "adapterSha256": hashlib.sha256(source).hexdigest(),
        }), file=sys.stderr, flush=True)


class AdmissionFinder(MetaPathFinder):
    def __init__(self, mode):
        self.mode = mode

    def find_spec(self, fullname, path=None, target=None):
        if fullname != MODULE:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(spec.loader, SourceFileLoader) or not spec.origin:
            raise ImportError("Expected the KVCR adapter's installed source")
        spec.loader = AdmissionLoader(fullname, spec.origin, self.mode)
        return spec


def install(mode):
    if mode not in ("restore", "skip"):
        raise ValueError("Invalid disk tier admission experiment")
    sys.meta_path.insert(0, AdmissionFinder(mode))
