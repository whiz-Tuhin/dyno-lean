"""Exercise the observer's arrival-timing check at the size of the c640 archive."""

import argparse
import json
from pathlib import Path

from dynosim.capture import json_bytes
from .audit_glm_c640 import check, sha256
from .check_glm_pair_witness import LEAN
from .check_glm_prefill_observer_envelope import COMMAND
from .glm_fixed_offers import profile_metadata
from .prepare_glm_c640_capture import PHASES


REFERENCE = Path(__file__).with_name("results") / "glm-c640-prefill-attribution-qualification.json"
MS = 1_000_000


def archived_offsets(client):
    phases = {"warmup": [], "profiling": []}
    for row in profile_metadata(client):
        if row["was_cancelled"] or row["context_overflow_skip"]:
            continue
        phases[row["benchmark_phase"]].append((row["x_correlation_id"], row["turn_index"], row["request_start_ns"]))
    offsets = {}
    for phase, rows in phases.items():
        if len(rows) != len({(execution, turn) for execution, turn, _ in rows}):
            raise ValueError(f"the archive repeats a native execution and turn in {phase}")
        origin = min(start for _, _, start in rows)
        offsets[phase] = [start - origin for _, _, start in sorted(rows)]
    return offsets


def qualify(client, lean):
    reference = json.loads(REFERENCE.read_bytes())
    client_sha = sha256(client)
    if client_sha != reference["archivedInputSha256"]["client"]:
        raise ValueError("use the pinned GLM c640 client export")
    offsets = archived_offsets(client)
    counts = {phase: len(rows) for phase, rows in offsets.items()}
    if counts != {"warmup": 7_085, "profiling": reference["archivedProfiledRequests"]}:
        raise ValueError("the archived offer ledger has changed")
    arms = []
    for index, (phase, delay_ms) in enumerate(zip(PHASES, (0, 10, 15, 20), strict=True), 1):
        beginning = index * 7_200_000 * MS
        arms.append({"phase": phase, "jobId": str(index), "begunNs": beginning,
                     "finishedNs": beginning + 3_600_000 * MS, "offers": counts["profiling"],
                     "ttftP90Ns": reference["archiveFirstTokenP90Ns"], "itlP90Ns": 4_920_000,
                     "stackSha256": "a" * 64, "turnBodyMultisetSha256": "b" * 64,
                     "turnOutputsSha256": "c" * 64, "workloadSourceSha256": "d" * 64,
                     "arrivalOffsets": {key: [value + delay_ms * MS for value in values]
                                        for key, values in offsets.items()}})
    payload = {"schemaVersion": 1, "kind": "prefill-observer-envelope", "arms": arms, "requireOfferTiming": True}
    stable = check(lean, payload, "accepted", command=COMMAND)
    changed = arms[2]["arrivalOffsets"]["profiling"]
    for index in range(0, len(changed), 5):
        changed[index] += 40 * MS
    shifted = check(lean, payload, "inconclusive", command=COMMAND)
    if shifted["details"]["classification"] != "offer_timing_outside_stock_repeat":
        raise ValueError("the profiler phase should fail the arrival timing gate")
    return {"schemaVersion": 1, "kind": "glm-c640-offer-timing-qualification", "status": "checked",
            "scope": "Native archived request-start offsets with deliberate synthetic observer and stock timing shifts",
            "archivedJobId": reference["archivedJobId"], "clientExportSha256": client_sha, "offersByPhase": counts,
            "additionalGpuShiftNs": 40 * MS, "additionalGpuShiftedOffers": len(range(0, len(changed), 5)),
            "withinStock": stable, "outsideStock": shifted}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.client, args.lean)))
