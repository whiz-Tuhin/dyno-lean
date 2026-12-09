"""Capture stock and candidate KVCR peer claim behaviors for the Lean checker."""

import argparse
import ctypes
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkout", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--candidate", type=Path, help="capture a comparison instead of one checkout")
args = parser.parse_args()
checkout = args.checkout.resolve()

if args.candidate:
    variants = {"stock": checkout, "peer": args.candidate.resolve()}
    with TemporaryDirectory(prefix="kvcr-peer-partial-") as directory:
        report = {"schemaVersion": 1, "kind": "kvcr-peer-partial-claims-native-comparison"}
        for arm, source in variants.items():
            sample = Path(directory) / f"{arm}.json"
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(source), str(sample)],
                           check=True, timeout=30)
            report[arm] = json.loads(sample.read_bytes())
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    raise SystemExit(0)

sys.path.insert(0, str(checkout / "src"))
sys.path.insert(0, str(checkout / "tests" / "unit"))

from _kvcr_test_utils import FakeNixlAgent, _new_local_kvcr
from kvcr.backends.local_dram_pools import _LocalDramResidency, _LocalDramState
from kvcr.runtime.progress import _TransferRef


def git(*parts):
    return subprocess.check_output(["git", "-C", str(checkout), *parts], text=True).strip()


source_file = checkout / "src/kvcr/backends/local_dram_pools.py"
helper_file = checkout / "tests/unit/_kvcr_test_utils.py"
assert Path(sys.modules[_LocalDramResidency.__module__].__file__).resolve() == source_file
assert Path(sys.modules[_new_local_kvcr.__module__].__file__).resolve() == helper_file
assert not git("status", "--porcelain", "--", "src", "tests/unit")
source_hash = hashlib.sha256(source_file.read_bytes()).hexdigest()
memory = ctypes.create_string_buffer(64)
kvcr = _new_local_kvcr(FakeNixlAgent(), memory, slot_count=4)
try:
    pools = kvcr._core._local_dram._pools
    state = pools._source_state
    hit_key = b"native-hit"
    pending_key = b"native-pending"
    missing_key = b"native-missing"
    source_refs = (
        _TransferRef("source", 17, ":a"),
        _TransferRef("source", 23, ":b"),
    )
    residency = _LocalDramResidency(
        ((":a", 0), (":b", 1)), _LocalDramState.READY
    )
    residency.refs = source_refs
    residency.prepare_label_index()
    state.index[hit_key] = residency
    state.index[pending_key] = None
    destination_b = (_TransferRef("target", 0, ":b"),)
    before = (residency.source_readers, state.operations)

    partial_unserved = {}
    partial = pools.acquire_readers(
        (hit_key, missing_key),
        (destination_b, destination_b),
        (),
        allow_missing=True,
        unserved=partial_unserved,
    )
    assert partial is not False and partial is not None and len(partial) == 1
    selected = partial[0][2]
    assert len(selected) == 1 and selected[0] is source_refs[1]
    assert partial[0][0] == 0 and partial_unserved == {"not_resident": [1]}
    assert (residency.source_readers, state.operations) == (1, 1)
    partial_observation = {
        "return": "partial_claims",
        "claimRequestIndex": partial[0][0],
        "selectedSourceSlot": next(i for i, ref in enumerate(source_refs) if ref is selected[0]),
        "unserved": partial_unserved,
        "readerAdds": residency.source_readers - before[0],
        "operationAdds": state.operations - before[1],
    }

    pools.release_readers((hit_key,), (residency,), success=False)
    pools._drain_source_completions()
    assert residency.source_readers == 0 and state.operations == 0
    assert hit_key not in state.active
    release_observation = {
        "readerCountAfterRelease": residency.source_readers,
        "operationsAfterRelease": state.operations,
        "activeAfterRelease": hit_key in state.active,
    }

    pending_unserved = {}
    pending_before = (residency.source_readers, state.operations)
    pending_result = pools.acquire_readers(
        (pending_key,), (destination_b,), (), allow_missing=True, unserved=pending_unserved
    )
    assert pending_result is False
    assert pending_unserved == {}
    assert (residency.source_readers, state.operations) == pending_before
    pending_observation = {
        "return": "caller_fallback",
        "unserved": pending_unserved,
        "countersUnchanged": True,
    }

    absent_unserved = {}
    absent_before = (residency.source_readers, state.operations)
    absent_result = pools.acquire_readers(
        (missing_key,), (destination_b,), (), allow_missing=True, unserved=absent_unserved
    )
    assert absent_result == ()
    assert absent_unserved == {"not_resident": [0]}
    assert (residency.source_readers, state.operations) == absent_before
    absent_observation = {
        "return": "empty_claim_tuple",
        "unserved": absent_unserved,
        "countersUnchanged": True,
    }

    strict_unserved = {}
    strict_before = (residency.source_readers, state.operations)
    strict_result = pools.acquire_readers(
        (hit_key, missing_key),
        (destination_b, destination_b),
        (),
        allow_missing=False,
        unserved=strict_unserved,
    )
    assert strict_result is False
    assert strict_unserved == {}
    assert (residency.source_readers, state.operations) == strict_before
    assert hit_key not in state.active
    strict_observation = {
        "return": "caller_fallback",
        "unserved": strict_unserved,
        "readerAdds": residency.source_readers - strict_before[0],
        "operationAdds": state.operations - strict_before[1],
        "activeAfterFallback": hit_key in state.active,
    }

    report = {
        "kind": "kvcr-peer-partial-claims-native-replay",
        "schemaVersion": 1,
        "commit": git("rev-parse", "HEAD"),
        "sourceSha256": source_hash,
        "helper": "tests/unit/_kvcr_test_utils.py::_new_local_kvcr",
        "helperSha256": hashlib.sha256(helper_file.read_bytes()).hexdigest(),
        "cases": {
            "mixedHitMissingSelectedSourceSlot": partial_observation,
            "releasedClaim": release_observation,
            "presentPending": pending_observation,
            "absent": absent_observation,
            "strictLaterMiss": strict_observation,
        },
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
finally:
    kvcr.close()
