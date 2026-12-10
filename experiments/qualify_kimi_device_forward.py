"""Qualify the pinned CUDA marker hooks with scripted stream progress."""

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .qualify_kimi_store_destination import exercise, join_fixture, pool_methods
from .qualify_kimi_store_load_timing import LEAN_COMMAND
from .stage_kimi_prefill_reuse import BLOCK_POOL, stage
from . import vllm_prefill_reuse_shadow as shadow


KIND = "kimi-device-forward-fixture"
CASES = ("retained", "one_reference_released", "reallocated_same_id", "runner_remapped",
         "device_unobserved", "foreign_stream", "pool_exhausted", "forward_missing", "pcp_unqualified")


def qualify(source, checker):
    captures, worker_logs = [], []
    with TemporaryDirectory(prefix="kimi-device-forward-") as temp:
        observed = Path(temp) / "overlay"
        manifest = stage(source, observed, device_forward=True)
        stock, instrumented = (pool_methods(root / BLOCK_POOL) for root in (source, observed))
        for case in CASES:
            stock_logs, baseline = exercise(stock, source, case, False)
            lines, native = exercise(instrumented, observed, case, True, device=True)
            if stock_logs or native != baseline:
                raise ValueError(f"the CUDA observer changed the stock allocation or host call for {case}")
            captures.extend(line for line in lines if line.startswith(shadow.MARKER))
            worker_logs.extend(line for line in lines if line.startswith(shadow.STORE_LOAD_MARKER))
    rows = join_fixture(CASES, captures, worker_logs)
    evidence = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "requireStageTiming": True, "offers": rows}
    verdict = check(checker, evidence, "accepted", command=LEAN_COMMAND)
    checked = verdict["details"]["deviceStreamBounds"]
    accepted = {"retained", "one_reference_released"}
    if {row["offerId"] for row in checked} != accepted or len(checked) != len(accepted):
        raise ValueError("the checker credited the wrong destination and device pairs")
    for item in checked:
        rank, = item["ranks"]
        if (rank["hostIssueNs"], rank["streamStartEnqueuedNs"], rank["streamStartSeenNs"],
                rank["streamEndSeenNs"]) != (130, 130, 180, 220):
            raise ValueError(f"event queries did not produce the expected host bracket: {rank}")
    case_outcomes = {}
    for row in rows:
        load, = row["native"]["storeTransfers"]["loads"]
        forward = load.get("firstForward") or {}
        case_outcomes[row["offerId"]] = {"hostForwardObserved": bool(forward),
                                       "streamCompletionObserved": "device" in forward,
                                       "checkedDevicePair": row["offerId"] in accepted}
    controls = {}
    for name, field, invalid in (
        ("before_host_enqueue", "streamStartEnqueuedNs", 129),
        ("end_before_start", "streamEndSeenNs", 179),
    ):
        changed = deepcopy(evidence)
        changed["offers"][0]["native"]["storeTransfers"]["loads"][0]["firstForward"]["device"][field] = invalid
        controls[name] = check(checker, changed, "rejected", command=LEAN_COMMAND)["reason"]
    return {"schemaVersion": 1, "kind": KIND, "manifest": manifest, "matchedNativeOutcomes": True,
            "scope": "Pinned model runner forward excerpts with scripted CUDA event completion and host clocks",
            "caseOutcomes": case_outcomes, "negativeControls": controls, "leanVerdict": verdict, "fixture": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))


if __name__ == "__main__":
    main()
