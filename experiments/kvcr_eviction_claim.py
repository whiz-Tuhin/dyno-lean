"""Replay public KVCR fetches from eviction policy decisions and removal hooks."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace

from .kvcr_g2_single_slot import CHECKER, PREFIX, ROOT, SOURCE, STOCK_REVISION, identity

SLOT_BYTES = 4096
CASES = {
    "selectedOnlyVictim": (1, 1, 0, False),
    "selectedWithAlternate": (2, 1, 0, False),
    "earlierVictimClaimedDuringLaterDecision": (2, 2, 1, False),
    "laterVictimFetchedDuringRemovalHook": (2, 2, 0, True),
}


def await_op(client, handle):
    limit = monotonic() + 5
    while monotonic() < limit:
        completions = dict(client.poll_completed())
        if handle in completions:
            return completions[handle]
        sleep(.0001)
    raise TimeoutError("KVCR operation did not finish")


def replay(capacity, width, trigger_index, fetch_during_removal):
    from kvcr import KVCR, KVCRBindings
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions
    from kvcr.policy import FIFOPolicy
    from kvcr.types import BlockKey, MemoryRef, RegionDescriptor

    keys = [BlockKey(bytes([index + 1])) for index in range(capacity + 1)]
    claimed_key = keys[1 if fetch_during_removal else 0]
    trigger, incoming = keys[trigger_index], keys[-1]
    agent = "kvcr-reentrant-eviction"

    class ClaimOnDecision(FIFOPolicy):
        def __init__(self):
            self.claim = None
            self.visited = []
            self.removals = []

        def fetch_victim(self, meta):
            if meta.block_key == trigger and self.claim is None:
                self.claim = await_op(client, client.fetch([claimed_key]))[claimed_key]

        def decide_eviction(self, meta, source):
            self.visited.append(int.from_bytes(meta.block_key, "big"))
            if not fetch_during_removal:
                self.fetch_victim(meta)
            return super().decide_eviction(meta, source)

        def on_remove(self, meta):
            self.removals.append(int.from_bytes(meta.block_key, "big"))
            if fetch_during_removal:
                self.fetch_victim(meta)

    policy = ClaimOnDecision()
    payloads = [bytes([index + 17]) * SLOT_BYTES for index in range(capacity + width)]
    host = ctypes.create_string_buffer(b"".join(payloads), SLOT_BYTES * len(payloads))
    local = ctypes.create_string_buffer(SLOT_BYTES * capacity)
    address = ctypes.addressof(local)
    config = KVCRConfig(pool_layouts=[("", SLOT_BYTES)], nixl_agent_name=agent, nixl_listen_port=0)
    bindings = KVCRBindings(key_adapter=SimpleNamespace(encode_to_router=lambda key: int.from_bytes(key, "big")),
                            policy=policy)
    backends = KVCRBackendConfigs(
        framework_regions=[RegionDescriptor(addr=ctypes.addressof(host), size=SLOT_BYTES, count=len(payloads))],
        local_dram=LocalDramOptions([("", address, ctypes.sizeof(local))], backend="UCX"),
    )
    with closing(KVCR(config, bindings, backends)) as client:
        def deposit(key, slots):
            blocks = {key: [MemoryRef(end_point_name=agent, element_index=slot) for slot in slots]}
            return await_op(client, client.deposit(blocks))[key].success

        for slot, key in enumerate(keys[:-1]):
            if not deposit(key, [slot]):
                raise ValueError("Could not seed KVCR before the eviction decision")
        incoming_slots = list(range(capacity, capacity + width))
        admitted = deposit(incoming, incoming_slots)
        if admitted:
            actual = [ctypes.string_at(address + i * SLOT_BYTES, SLOT_BYTES) for i in range(capacity)]
            if any(expected not in actual for expected in payloads[capacity:]):
                raise ValueError("Admitted KVCR deposit returned incorrect bytes")
        claim = policy.claim
        if claim is None:
            raise ValueError("Public callback did not attempt its intended fetch")
        hits = [status.name == "HIT" for status, _ in client.query(keys)]
        visited = policy.visited.copy()
        removals = policy.removals.copy()
        released = None
        slot = observed = None
        error = None
        if claim.success:
            if len(claim.descriptors or []) != 1 or claim.release_handle is None:
                raise ValueError("Successful public fetch did not supply its claimed slot")
            slot = claim.descriptors[0].element_index
            data = ctypes.string_at(address + slot * SLOT_BYTES, SLOT_BYTES)
            observed = next((index for index, pattern in enumerate(payloads, start=1) if data == pattern), 0)
            try:
                released = client.release([claim.release_handle]) == [(claim.release_handle, True)]
            except RuntimeError as failure:
                released = False
                error = str(failure)
        retry = None
        if not admitted and released:
            retry = deposit(incoming, incoming_slots)
            if retry:
                for expected in payloads[capacity:]:
                    if expected not in [ctypes.string_at(address + i * SLOT_BYTES, SLOT_BYTES) for i in range(capacity)]:
                        raise ValueError("Re-admitted KVCR deposit returned incorrect bytes")
        return {"victimsConsidered": visited, "removalCallbacks": removals, "fetchSucceeded": claim.success,
                "claimedSlot": slot, "observedPayload": observed, "incomingAdmitted": admitted, "hits": hits,
                "released": released, "releaseError": error, "retryAdmitted": retry}


def worker(checkout):
    sys.path.insert(0, str(checkout / "src"))
    from kvcr.backends import local_dram_pools

    if Path(local_dram_pools.__file__).resolve() != checkout / SOURCE:
        raise ValueError("Loaded KVCR from a different checkout")
    logging.basicConfig(level=logging.ERROR)
    print(PREFIX + json.dumps({name: replay(*args) for name, args in CASES.items()}))


def compare(stock, candidate):
    sources = {"stock": identity(stock), "candidate": identity(candidate)}
    if sources["stock"]["revision"] != STOCK_REVISION:
        raise ValueError("Expected the pinned KVCR stock source")
    observations = {}
    verdicts = {}
    with TemporaryDirectory(prefix="dyno-lean-kvcr-eviction-claim-") as directory:
        capture = Path(directory) / "capture.json"
        for arm, checkout in (("stock", stock), ("candidate", candidate)):
            result = subprocess.run([sys.executable, "-B", "-m", "experiments.kvcr_eviction_claim", str(checkout), "--worker"],
                                    cwd=ROOT, timeout=40, text=True, capture_output=True, check=False,
                                    env=dict(os.environ, UCX_TLS="self,tcp", UCX_NET_DEVICES="lo", PYTHONHASHSEED="0"))
            if result.returncode:
                raise RuntimeError(result.stdout[-1500:] + result.stderr[-3500:])
            [line] = [line for line in result.stdout.splitlines() if line.startswith(PREFIX)]
            observations[arm] = json.loads(line.removeprefix(PREFIX))
            capture.write_text(json.dumps(observations[arm]))
            checked = subprocess.run([CHECKER, "check-kvcr-eviction-claim", capture],
                                     capture_output=True, check=False, timeout=10)
            verdicts[arm] = json.loads(checked.stdout)
            if checked.returncode != (1 if arm == "stock" else 0):
                raise ValueError(f"Unexpected {arm} verdict: {verdicts[arm]}")
    if sources != {"stock": identity(stock), "candidate": identity(candidate)}:
        raise ValueError("KVCR source changed during the comparison")
    return {"schemaVersion": 1, "kind": "kvcr-eviction-claim", "slotBytes": SLOT_BYTES,
            "sources": sources, "observations": observations, "leanVerdicts": verdicts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.stock.resolve())
    else:
        if args.candidate is None or args.output is None:
            parser.error("Pass a candidate checkout and output path")
        receipt = compare(args.stock.resolve(), args.candidate.resolve())
        with args.output.open("x") as output:
            json.dump(receipt, output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
