"""Instrument the priming boundary in stock and native G3 admission trials."""

import ast
import hashlib
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
from importlib.util import spec_from_file_location
import json
import os
from pathlib import Path
import sys

MODULE = "vllm.v1.kv_offload.tiering.kvcr.manager"


def freeze_history(audit_gate, expected_g3=None):
    gate = Path(audit_gate)
    frozen = False

    def freeze(adapter):
        nonlocal frozen
        if frozen or not gate.is_file():
            return
        core = adapter._kvcr._core
        if not core._key_history_enabled:
            raise RuntimeError("The timed G3 arm requires a native priming history")
        witness = {"agent": core.nixl_agent_name, "pid": os.getpid(), "through": core._key_history_sequence}
        if "VLLM_BATCH_INVARIANT" in os.environ:
            from vllm import envs

            witness["batchInvariant"] = envs.VLLM_BATCH_INVARIANT is True
        if expected_g3 is not None:
            observed = adapter._kvcr_read_options.get("allow_g3", True)
            if observed is not expected_g3:
                raise RuntimeError("The serving adapter did not apply its assigned native G3 policy")
            witness["allowG3Reads"] = observed
        core._key_history_enabled = False
        temporary = gate.with_suffix(".partial")
        temporary.write_text(json.dumps(witness) + "\n")
        temporary.replace(gate.with_suffix(".ack"))
        frozen = True

    return freeze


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
        scope["_freeze_seed_history"] = freeze_history(audit_gate)
        lookup.body.insert(0, ast.parse("_freeze_seed_history(self)").body[0])
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, lookup], type_ignores=[]))
    exec(compile(tree, module.__file__, "exec"), scope)
    module.KVCRSecondaryTierManager.lookup = scope["lookup"]


class AdmissionLoader(SourceFileLoader):
    def __init__(self, name, path, mode, native=False):
        super().__init__(name, path)
        self.mode = mode
        self.native = native

    def exec_module(self, module):
        super().exec_module(module)
        source = Path(self.path).read_bytes()
        audit_gate = os.environ.get("DYNO_LEAN_KVCR_G3_AUDIT_GATE")
        skip = self.mode == "skip"
        sha256 = hashlib.sha256(source).hexdigest()
        witness = {"mode": self.mode, "adapterSha256": sha256}
        if self.native:
            if audit_gate is None:
                raise ImportError("The native G3 trial requires a priming history boundary")
            sources = {"vllmAdapter": sha256}
            for key, name in (("kvcrApi", "kvcr.api"), ("kvcrCore", "kvcr.runtime.core")):
                loaded = Path(sys.modules[name].__file__)
                sources[key] = hashlib.sha256(loaded.read_bytes()).hexdigest()
            adapter = module.KVCRSecondaryTierManager
            lookup = adapter.lookup
            freeze = freeze_history(audit_gate, expected_g3=not skip)

            def audited_lookup(instance, block_key, req_context):
                freeze(instance)
                return lookup(instance, block_key, req_context)

            adapter.lookup = audited_lookup
            witness["nativeSources"] = sources
        else:
            configure(module, source, skip, audit_gate)
        print("DYNO_LEAN_KVCR_G3_ADMISSION " + json.dumps(witness), file=sys.stderr, flush=True)


class AdmissionFinder(MetaPathFinder):
    def __init__(self, mode):
        self.mode = mode

    def find_spec(self, fullname, path=None, target=None):
        if fullname != MODULE:
            return None
        if native_path := os.environ.get("DYNO_LEAN_KVCR_NATIVE_ADAPTER"):
            return spec_from_file_location(fullname, native_path, loader=AdmissionLoader(fullname, native_path, self.mode, native=True))
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(spec.loader, SourceFileLoader) or not spec.origin:
            raise ImportError("Expected the KVCR adapter's installed source")
        spec.loader = AdmissionLoader(fullname, spec.origin, self.mode)
        return spec


def install(mode):
    if mode not in ("restore", "skip"):
        raise ValueError("Invalid disk tier admission experiment")
    sys.meta_path.insert(0, AdmissionFinder(mode))
