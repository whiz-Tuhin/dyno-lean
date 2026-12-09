"""Limit successful KVCR reservations for each request and key in the bounded arm."""

import hashlib
import json
import sys
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path

MANAGER = "vllm.v1.kv_offload.tiering.manager"
LIMIT = 2


class Reservations(dict):
    """Counts stored on the vLLM request context for its lifetime."""


def bound_promotions(cls):
    original = cls._initiate_promotion

    def reserve(manager, tier_idx, key, req_context):
        tiers = manager.secondary_tiers
        if len(tiers) != 1 or tiers[tier_idx].tier_type != "kvcr":
            return original(manager, tier_idx, key, req_context)
        attempts = req_context.get_state(Reservations)
        if attempts is None:
            attempts = Reservations()
            req_context.set_state(attempts)
        count = attempts.get(key, 0)
        if count >= LIMIT:
            # Lookup has already consulted the primary tier. Use its normal miss path.
            return False
        reserved = original(manager, tier_idx, key, req_context)
        if reserved:
            attempts[key] = count + 1
        return reserved

    cls._initiate_promotion = reserve


class BudgetLoader(SourceFileLoader):
    def __init__(self, name, path, mode):
        super().__init__(name, path)
        self.mode = mode

    def exec_module(self, module):
        super().exec_module(module)
        if self.mode == "bounded":
            bound_promotions(module.TieringOffloadingManager)
        print("DYNO_LEAN_KVCR_BUDGET " + json.dumps({
            "mode": self.mode, "reservationLimit": LIMIT if self.mode == "bounded" else None,
            "managerSha256": hashlib.sha256(Path(self.path).read_bytes()).hexdigest(),
        }), file=sys.stderr, flush=True)


class BudgetFinder(MetaPathFinder):
    def __init__(self, mode):
        self.mode = mode

    def find_spec(self, fullname, path=None, target=None):
        if fullname != MANAGER:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(spec.loader, SourceFileLoader) or not spec.origin:
            raise ImportError("Expected the installed vLLM tier-manager source")
        spec.loader = BudgetLoader(fullname, spec.origin, self.mode)
        return spec


def install(mode):
    if mode not in ("control", "bounded"):
        raise ValueError("Unexpected KVCR budget mode")
    sys.meta_path.insert(0, BudgetFinder(mode))
