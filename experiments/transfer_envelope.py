"""Compare handoff sensitivity in native CPU DynoSim and a separate Lean model."""

import argparse
import copy
import json
import subprocess
import tempfile
from pathlib import Path

from dynosim.capture import _source_provenance, load_spec, reconcile_rows, rows_bytes, run_native, sha256


ROOT = Path(__file__).resolve().parents[1]
HORIZON = 5
TTFT_LIMIT_MS = 2.5
ITL_LIMIT_MS = 1.0
ROWS = 4


def check_profile(checker, horizon, handoff, workers, arrivals):
    profile = {
        "schemaVersion": 1, "kind": "pipeline-envelope-workload",
        "workloadId": f"four-arrivals-h{horizon}-link{handoff}-d{workers}", "horizon": horizon,
        "handoffSlots": handoff, "decodeSlots": 2, "decodeWorkers": workers, "minCompletions": 0,
        "arrivals": [{"request": request, "arrival": arrival} for request, arrival in enumerate(arrivals)],
    }
    # Try an earliest-ready schedule. Lean evaluates the witness and reports whether it attains the bound.
    prefill_ready = handoff_ready = 0
    decode_ready = [0] * workers
    jobs = []
    for request, arrival in enumerate(arrivals):
        prefill = max(prefill_ready, arrival)
        prefill_ready = prefill + 1
        transfer = max(prefill_ready, handoff_ready)
        handoff_ready = transfer + handoff
        worker = min(range(workers), key=decode_ready.__getitem__)
        decode = max(handoff_ready, decode_ready[worker])
        decode_ready[worker] = decode + 2
        if decode_ready[worker] <= horizon:
            jobs.append({"request": request, "arrival": arrival, "prefill": prefill, "transfer": transfer,
                         "decode": decode, "decodeWorker": worker})
    candidate = {"schemaVersion": 1, "kind": "pipeline-schedule", "jobs": jobs}
    with tempfile.TemporaryDirectory(prefix="dyno-lean-envelope-") as directory:
        workload = Path(directory) / "workload.json"
        schedule = Path(directory) / "schedule.json"
        workload.write_text(json.dumps(profile))
        schedule.write_text(json.dumps(candidate))
        result = subprocess.run([checker, "check-schedule", workload, schedule],
                                check=True, capture_output=True, text=True, timeout=10)
    verdict = json.loads(result.stdout)
    if verdict["status"] != "accepted":
        raise ValueError(f"Lean did not accept the constructed schedule: {verdict}")
    return {"profile": profile, "witness": candidate, "checked": verdict["details"]}


def native_case(base, bandwidth):
    spec = copy.deepcopy(base)
    if bandwidth is not None:
        for role in ("prefill", "decode"):
            args = spec["backend_deployment"][f"{role}_engine_args"]
            args["kv_transfer_bandwidth"] = bandwidth
            args["kv_transfer_bytes_per_token"] = 1000
    rows = run_native(spec)["per_request"]
    if not reconcile_rows(base, rows)["captureComplete"] or len(rows) != ROWS:
        raise ValueError("native rows do not cover the frozen offered workload")
    return rows


def summarize(rows):
    completed = [row for row in rows if row["terminal_status"] == "completed" and row["terminal_time_ms"] <= HORIZON]
    meets_slo = [row for row in completed if row["ttft_ms"] is not None and row["itl_ms"] is not None
                 and row["ttft_ms"] <= TTFT_LIMIT_MS and row["itl_ms"] <= ITL_LIMIT_MS]

    def gaps(end, start):
        return [None if row[end] is None or row[start] is None else row[end] - row[start] for row in rows]

    return {
        "completedByHorizon": len(completed), "qualifyingByHorizon": len(meets_slo),
        "terminalMs": [row["terminal_time_ms"] for row in rows],
        "reservationToActivationMs": gaps("destination_activated_ms", "destination_reserved_ms"),
        "activationToReleaseMs": gaps("source_released_ms", "destination_activated_ms"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checker", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    base = load_spec()
    cases = []
    for bandwidth in (None, 0.032, 0.016, 0.008):
        rows = native_case(base, bandwidth)
        repeat = native_case(base, bandwidth)
        content = rows_bytes(rows)
        if content != rows_bytes(repeat):
            raise ValueError(f"native repeat drift for bandwidth {bandwidth}")
        cases.append({"bandwidthGBPerSecond": bandwidth, "bytesPerToken": 1000 if bandwidth is not None else None,
                      "nativeRowsSha256": sha256(content), "repeats": 2, "summary": summarize(rows), "rows": rows})
    profiles = [check_profile(options.checker.resolve(strict=True), horizon, handoff, workers, [0, 1, 2, 3])
                for horizon in (5, 7) for handoff in (0, 1, 2) for workers in (1, 2, 4)]
    evidence = {"schemaVersion": 1, "nativeSpec": base, "producer": _source_provenance(),
                "nativeHorizonMs": HORIZON, "ttftLimitMs": TTFT_LIMIT_MS, "itlLimitMs": ITL_LIMIT_MS,
                "nativeCases": cases, "leanProfiles": profiles}
    with options.output.open("x") as output:
        json.dump(evidence, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
