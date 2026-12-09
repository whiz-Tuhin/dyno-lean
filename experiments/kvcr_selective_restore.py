"""Opt-in vLLM scheduler policy for the private single-secondary KVCR experiment."""

import hashlib
import json
import sys
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path

MODULE = "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler"
MAX_PROMPT_TOKENS = 800


def qualify(module, mode):
    create = module._create_req_context
    if module.KV_LOAD_TIERS_KEY != "kv_load_tiers":
        raise ImportError("Unexpected request tier filter in the vLLM offloading scheduler")
    disabled = module.TierFilter(matchers=())

    def create_context(req, scheduler):
        context = create(req, scheduler)
        if mode == "bypass" or (mode == "selective" and 0 < req.num_prompt_tokens <= MAX_PROMPT_TOKENS):
            tiers = getattr(scheduler.manager, "secondary_tiers", ())
            params = context.kv_transfer_params or {}
            if (len(tiers) == 1 and tiers[0].tier_type == "kvcr" and module.KV_LOAD_TIERS_KEY not in params
                    and context.load_tier_filter is module.TierFilter.ALL):
                # The manager consults its primary tier before applying this filter.
                context.load_tier_filter = disabled
        return context

    module._create_req_context = create_context


class PolicyLoader(SourceFileLoader):
    def __init__(self, name, path, mode):
        super().__init__(name, path)
        self.mode = mode

    def exec_module(self, module):
        super().exec_module(module)
        qualify(module, self.mode)
        print("DYNO_LEAN_KVCR_POLICY " + json.dumps({
            "mode": self.mode, "maxPromptTokens": MAX_PROMPT_TOKENS,
            "schedulerSha256": hashlib.sha256(Path(self.path).read_bytes()).hexdigest(),
        }), file=sys.stderr, flush=True)


class PolicyFinder(MetaPathFinder):
    def __init__(self, mode):
        self.mode = mode

    def find_spec(self, fullname, path=None, target=None):
        if fullname != MODULE:
            return None
        spec = PathFinder.find_spec(fullname, path)
        if spec is None or not isinstance(spec.loader, SourceFileLoader) or not spec.origin:
            raise ImportError("Expected the installed vLLM offloading scheduler source module")
        spec.loader = PolicyLoader(fullname, spec.origin, self.mode)
        return spec


def install(mode):
    if mode not in ("control", "selective", "bypass"):
        raise ValueError("Invalid KVCR policy experiment mode")
    sys.meta_path.insert(0, PolicyFinder(mode))
