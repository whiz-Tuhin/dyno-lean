"""Check the eight owner-side residency combinations against native BlockMeta."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from .kvcr_g2_single_slot import CHECKER, ROOT
from .kvcr_vllm_deposit_pressure import CORE, core_identity


def sample(checkout):
    sys.path.insert(0, str(checkout / "src"))
    from kvcr.runtime import core
    from kvcr.types import BlockKey

    if Path(core.__file__).resolve() != checkout / CORE:
        raise ValueError("Loaded KVCR's policy metadata from a different checkout")
    record = core._BlockRecord()
    # This control-plane method reads only which tiers contain a residency.
    resident = object()
    rows = []
    for index, (framework, local, disk) in enumerate(product((False, True), repeat=3)):
        record.fw_mem = resident if framework else None
        record.local_dram = resident if local else None
        record.g3 = resident if disk else None
        record.access_count = index * 2
        record.last_access = float(index)
        record.position = index - 4
        metadata = core._KVCRCore._block_meta(None, BlockKey(b"\xab"), record, 4096 * (index + 1))
        if not isinstance(metadata.resident_tiers, frozenset) or metadata.last_access != index:
            raise ValueError("Metadata changed its immutable tiers or access timestamp")
        rows.append({"residentTiers": sorted(tier.value for tier in metadata.resident_tiers),
                     "keyHex": metadata.block_key.hex(), "sizeBytes": metadata.size_bytes,
                     "accessCount": metadata.access_count, "lastAccess": int(metadata.last_access),
                     "position": metadata.position})
    return rows


def compare(stock, candidate):
    arms = {}
    with TemporaryDirectory(prefix="dyno-lean-kvcr-tier-metadata-") as directory:
        witness = Path(directory) / "metadata.json"
        for name, checkout in (("stock", stock), ("candidate", candidate)):
            before = core_identity(checkout)
            rows = json.loads(subprocess.check_output(
                [sys.executable, "-B", "-m", "experiments.kvcr_tier_metadata", str(checkout), "--worker"],
                cwd=ROOT, timeout=15,
            ))
            if core_identity(checkout) != before:
                raise ValueError("KVCR source changed while reading policy metadata")
            witness.write_text(json.dumps(rows))
            verdict = json.loads(subprocess.check_output([CHECKER, "check-kvcr-tier-metadata", witness], timeout=10))
            if verdict["status"] != "accepted":
                raise ValueError(f"KVCR {name} did not match the policy metadata model")
            arms[name] = {"source": before, "states": rows, "leanVerdict": verdict}
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(sample(args.stock.resolve())))
    else:
        if args.candidate is None or args.output is None:
            parser.error("Pass a candidate checkout and output path")
        arms = compare(args.stock.resolve(), args.candidate.resolve())
        with args.output.open("x") as output:
            json.dump(arms, output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
