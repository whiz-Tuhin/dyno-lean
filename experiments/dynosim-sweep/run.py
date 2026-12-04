"""Reproduce a controlled, native DynoSim CPU replay sweep.

Run with the pinned Dynamo virtual environment shown in README.md. Results are
offline virtual-time predictions from the native Dynamo replay runner.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
BASELINE_SPEC = CAMPAIGN / "dynosim" / "spec.json"
BASELINE_CAPTURE = CAMPAIGN / "dynosim" / "capture.py"
REQUEST_COUNT = 64
OUTPUT_TOKENS = 8
GPU_BLOCKS_PER_WORKER = 256  # Modeled KV blocks, never allocated on a GPU.
TTFT_SLA_MS = 20.0
ITL_SLA_MS = 2.0
ARRIVAL_INTERVALS_MS = (1, 2)
DECODE_WORKERS = (1, 2, 4)
DECODE_MAX_NUM_SEQS = (1, 4)
REPEATS = 3


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def percentile_nearest_rank(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def finite_number(row: dict[str, Any], name: str) -> float:
    value = row.get(name)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"native row lacks finite {name}: {value!r}")
    return float(value)


def case_spec(baseline: dict[str, Any], interval: int, workers: int, seqs: int) -> dict[str, Any]:
    spec = copy.deepcopy(baseline)
    spec["workload"].update(
        request_count=REQUEST_COUNT,
        arrival_interval_ms=interval,
        osl=OUTPUT_TOKENS,
    )
    deployment = spec["backend_deployment"]
    deployment["num_decode_workers"] = workers
    deployment["prefill_engine_args"]["num_gpu_blocks"] = GPU_BLOCKS_PER_WORKER
    deployment["decode_engine_args"].update(
        num_gpu_blocks=GPU_BLOCKS_PER_WORKER,
        max_num_seqs=seqs,
    )
    spec["goal"]["sla"] = {"ttft_ms": TTFT_SLA_MS, "itl_ms": ITL_SLA_MS}
    return spec


def summarize(native: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    rows = native.get("per_request")
    if not isinstance(rows, list):
        raise ValueError("native report has no per-request list")

    # Use the independently constructed offered ledger from the frozen capture.
    from dynosim.capture import reconcile_rows

    ledger = reconcile_rows(spec, rows)
    if not ledger["captureComplete"]:
        raise ValueError(f"native row reconciliation failed: {ledger['anomalies']!r}")
    summary = native["summary"]
    statuses = Counter(row["terminal_status"] for row in rows)
    completed = [row for row in rows if row["terminal_status"] == "completed"]
    sla_ok = [
        row for row in completed
        if finite_number(row, "ttft_ms") <= TTFT_SLA_MS
        and finite_number(row, "itl_ms") <= ITL_SLA_MS
    ]
    if len(completed) != int(summary["completed_requests"]):
        raise ValueError("native completed count disagrees with per-request rows")
    if len(sla_ok) != int(summary["goodput_completed_requests"]):
        raise ValueError("native goodput count disagrees with per-request SLA check")

    phases = {
        "prefill_wait_ms": [
            finite_number(row, "prefill_admit_ms") - finite_number(row, "arrival_time_ms")
            for row in completed
        ],
        "source_hold_ms": [
            finite_number(row, "source_released_ms") - finite_number(row, "prefill_admit_ms")
            for row in completed
        ],
        "handoff_timestamp_gap_ms": [
            finite_number(row, "destination_activated_ms") - finite_number(row, "source_released_ms")
            for row in completed
        ],
        "decode_admission_wait_ms": [
            finite_number(row, "decode_admit_ms") - finite_number(row, "destination_activated_ms")
            for row in completed
        ],
        "decode_residence_ms": [
            finite_number(row, "terminal_time_ms") - finite_number(row, "decode_admit_ms")
            for row in completed
        ],
        "ttft_ms": [finite_number(row, "ttft_ms") for row in completed],
        "itl_ms": [finite_number(row, "itl_ms") for row in completed],
        "e2e_ms": [finite_number(row, "e2e_latency_ms") for row in completed],
    }
    if any(value < 0 for values in phases.values() for value in values):
        raise ValueError("native report has a negative observed phase duration")
    duration_ms = float(summary["duration_ms"])
    if duration_ms <= 0:
        raise ValueError("native report has a nonpositive duration")
    expected_goodput_rps = len(sla_ok) / (duration_ms / 1000.0)
    if not math.isclose(expected_goodput_rps, summary["goodput_request_throughput_rps"]):
        raise ValueError("native goodput rate disagrees with count/duration")

    return {
        "offered_requests": REQUEST_COUNT,
        "native_rows": len(rows),
        "terminal_status_counts": dict(sorted(statuses.items())),
        "completed_requests": len(completed),
        "sla_qualified_requests": len(sla_ok),
        "sla_qualified_fraction": len(sla_ok) / REQUEST_COUNT,
        "simulated_duration_ms": duration_ms,
        "completed_rps_over_simulated_duration": len(completed) / (duration_ms / 1000.0),
        "sla_goodput_rps_over_simulated_duration": expected_goodput_rps,
        "p95_nearest_rank": {
            name: percentile_nearest_rank(values, 0.95) for name, values in phases.items()
        },
        "max": {name: max(values) if values else None for name, values in phases.items()},
        "native_summary_selected": {
            name: summary[name]
            for name in (
                "duration_ms", "request_throughput_rps", "goodput_request_throughput_rps",
                "goodput_completed_requests", "p95_ttft_ms", "p95_itl_ms",
                "p95_e2e_latency_ms", "decode_worker_seconds", "prefill_worker_seconds",
            )
        },
    }


def run(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory must be fresh: {output_dir}")

    spec_bytes = BASELINE_SPEC.read_bytes()
    capture_bytes = BASELINE_CAPTURE.read_bytes()
    sys.path.insert(0, str(CAMPAIGN))
    from dynosim.capture import _source_provenance, run_native

    provenance = _source_provenance()

    baseline = json.loads(spec_bytes)
    output_dir.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    for interval in ARRIVAL_INTERVALS_MS:
        for workers in DECODE_WORKERS:
            for seqs in DECODE_MAX_NUM_SEQS:
                case_id = f"interval-{interval}ms_workers-{workers}_seqs-{seqs}"
                candidate = case_spec(baseline, interval, workers, seqs)
                case_dir = output_dir / case_id
                case_dir.mkdir()
                (case_dir / "spec.json").write_bytes(json_bytes(candidate))
                records: list[dict[str, Any]] = []
                for repeat in range(1, REPEATS + 1):
                    native = run_native(candidate)
                    metrics = summarize(native, candidate)
                    raw_bytes = json_bytes(native)
                    raw_name = f"repeat-{repeat:02d}.native-report.json.gz"
                    (case_dir / raw_name).write_bytes(gzip.compress(raw_bytes, mtime=0))
                    rows_sha = sha256(json_bytes(native["per_request"]))
                    records.append({
                        "repeat": repeat,
                        "native_report_file": f"{case_id}/{raw_name}",
                        "native_report_json_sha256": sha256(raw_bytes),
                        "per_request_rows_sha256": rows_sha,
                        "metrics": metrics,
                    })
                cases.append({
                    "case_id": case_id,
                    "arrival_interval_ms": interval,
                    "offered_rate_rps": 1000.0 / interval,
                    "num_decode_workers": workers,
                    "decode_max_num_seqs": seqs,
                    "case_spec_file": f"{case_id}/spec.json",
                    "repeats": records,
                    "virtual_metrics_identical_across_repeats": all(
                        record["metrics"] == records[0]["metrics"] for record in records
                    ),
                    "per_request_rows_identical_across_repeats": all(
                        record["per_request_rows_sha256"] == records[0]["per_request_rows_sha256"]
                        for record in records
                    ),
                })
                print(f"{case_id}: qualified {records[0]['metrics']['sla_qualified_requests']}/{REQUEST_COUNT}; "
                      f"p95 TTFT {records[0]['metrics']['p95_nearest_rank']['ttft_ms']} ms", flush=True)

    results = {
        "schemaVersion": 1,
        "kind": "dynosim-native-cpu-sweep",
        "design": {
            "request_count": REQUEST_COUNT,
            "input_tokens": baseline["workload"]["isl"],
            "output_tokens": OUTPUT_TOKENS,
            "arrival_intervals_ms": ARRIVAL_INTERVALS_MS,
            "decode_workers": DECODE_WORKERS,
            "decode_max_num_seqs": DECODE_MAX_NUM_SEQS,
            "repeats_per_case": REPEATS,
            "prefill_workers": baseline["backend_deployment"]["num_prefill_workers"],
            "prefill_max_num_seqs": baseline["backend_deployment"]["prefill_engine_args"]["max_num_seqs"],
            "num_gpu_blocks_per_worker": GPU_BLOCKS_PER_WORKER,
            "fixed_prefill_ms": baseline["backend_deployment"]["prefill_engine_args"]["timing_model"]["prefill_ms"],
            "fixed_decode_ms": baseline["backend_deployment"]["decode_engine_args"]["timing_model"]["decode_ms"],
            "sla_ttft_ms": TTFT_SLA_MS,
            "sla_itl_ms": ITL_SLA_MS,
            "arrival_seed": baseline["workload"]["arrival_seed"],
        },
        "cases": cases,
    }
    (output_dir / "results.json").write_bytes(json_bytes(results))
    files = sorted(path for path in output_dir.rglob("*") if path.is_file())
    manifest = {
        "schemaVersion": 1,
        "kind": "dynosim-native-cpu-sweep-manifest",
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "provenance": provenance,
        "baselineSpecSha256": sha256(spec_bytes),
        "baselineCaptureSha256": sha256(capture_bytes),
        "sweepScriptSha256": sha256(Path(__file__).read_bytes()),
        "fileSha256": {
            str(path.relative_to(output_dir)): sha256(path.read_bytes()) for path in files
        },
    }
    (output_dir / "manifest.json").write_bytes(json_bytes(manifest))
    print(f"Wrote {len(cases)} cases x {REPEATS} repeats to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
