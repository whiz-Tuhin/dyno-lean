"""Capture a native DynoSim replay and its separate Dyno-Lean toy projection.

Run with the pinned Dynamo environment, for example::

    /path/to/dynamo/.venv/bin/python -m dynosim.capture --output-dir /tmp/dynosim-cpu-capture

The offered ledger is derived from spec.json before inspecting native records.
Every expected arrival remains in the ledger, including failures and losses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import uuid
from importlib.metadata import version
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
SPEC_PATH = HERE / "spec.json"
NATIVE_ROWS_NAME = "native-per-request.jsonl"
GENERATED_NAMES = (
    NATIVE_ROWS_NAME, "native-report.json", "offered-ledger.json", "pipeline-workload.json",
    "pipeline-schedule.json", "pipeline-reward-manifest.json", "manifest.json",
)
TERMINAL_STATUSES = {"completed", "rejected", "canceled", "failed"}


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def rows_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        for row in rows
    ).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_spec_bytes(data: bytes) -> dict[str, Any]:
    spec = json.loads(data)
    if (not isinstance(spec, dict) or type(spec.get("schemaVersion")) is not int
            or spec["schemaVersion"] != 1 or spec.get("kind") != "dynosim-cpu-replay-spec"):
        raise ValueError("unsupported frozen DynoSim spec")
    return spec


def load_spec(path: Path = SPEC_PATH) -> dict[str, Any]:
    return load_spec_bytes(path.read_bytes())


def offered_requests(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Construct the arrival ledger independently from native report rows."""
    workload = spec["workload"]
    if (workload["load_type"] != "constant_rate"
            or workload["turns_per_session"] != 1
            or workload["shared_prefix_ratio"] != 0):
        raise ValueError("unsupported offered-load shape")
    count = workload["request_count"]
    interval = workload["arrival_interval_ms"]
    if type(count) is not int or count <= 0 or type(interval) not in (int, float) or interval <= 0:
        raise ValueError("invalid request count or arrival interval")
    return [
        {
            "request": index,
            "uuid": str(uuid.UUID(int=index + 1)),
            "arrivalMs": index * interval,
            "inputTokens": workload["isl"],
            "requestedOutputTokens": workload["osl"],
        }
        for index in range(count)
    ]


def reconcile_rows(spec: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Flag missing, duplicate, unexpected, or drifted rows as incomplete."""
    expected = offered_requests(spec)
    by_uuid: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    anomalies: list[dict[str, Any]] = []
    expected_uuids = {item["uuid"] for item in expected}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            anomalies.append({"kind": "invalid_row", "rowIndex": index})
            continue
        identifier = row.get("uuid")
        if not isinstance(identifier, str) or identifier not in expected_uuids:
            anomalies.append({"kind": "unexpected_uuid", "rowIndex": index, "uuid": identifier})
            continue
        by_uuid.setdefault(identifier, []).append((index, row))

    records: list[dict[str, Any]] = []
    fields = {
        "arrival_time_ms": "arrivalMs",
        "input_length": "inputTokens",
        "requested_output_length": "requestedOutputTokens",
    }
    for offered in expected:
        matches = by_uuid.get(offered["uuid"], [])
        record = dict(offered)
        if not matches:
            record["observation"] = {"kind": "missing"}
            anomalies.append({"kind": "missing_record", "request": offered["request"]})
        elif len(matches) > 1:
            record["observation"] = {"kind": "duplicate", "rowIndices": [index for index, _ in matches]}
            anomalies.append({"kind": "duplicate_record", "request": offered["request"],
                              "rowIndices": [index for index, _ in matches]})
        else:
            index, row = matches[0]
            record["observation"] = {
                "kind": "observed",
                "rowIndex": index,
                "arrivalMs": row.get("arrival_time_ms"),
                "inputTokens": row.get("input_length"),
                "requestedOutputTokens": row.get("requested_output_length"),
                "terminalStatus": row.get("terminal_status"),
                "terminalTimeMs": row.get("terminal_time_ms"),
            }
            for native_field, ledger_field in fields.items():
                observed = row.get(native_field)
                valid_type = (
                    type(observed) in (int, float) and math.isfinite(observed)
                    if native_field == "arrival_time_ms" else type(observed) is int
                )
                if not valid_type or observed != offered[ledger_field]:
                    anomalies.append({"kind": "field_mismatch", "request": offered["request"],
                                      "field": native_field, "expected": offered[ledger_field],
                                      "observed": observed})
            status = row.get("terminal_status")
            if not isinstance(status, str) or status not in TERMINAL_STATUSES:
                anomalies.append({"kind": "invalid_terminal_status", "request": offered["request"],
                                  "observed": status})
            terminal_time = row.get("terminal_time_ms")
            if (type(terminal_time) not in (int, float)
                    or not math.isfinite(terminal_time) or terminal_time < offered["arrivalMs"]):
                anomalies.append({"kind": "invalid_terminal_time", "request": offered["request"],
                                  "observed": terminal_time})
        records.append(record)
    return {
        "schemaVersion": 1,
        "kind": "dynosim-offered-ledger",
        "captureComplete": not anomalies,
        "expectedRequests": len(expected),
        "nativeRows": len(rows),
        "records": records,
        "anomalies": anomalies,
    }


def pipeline_artifacts(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct a toy schedule for the frozen arrivals, not a native trace."""
    projection = spec["lean_projection"]
    if (projection["horizon"], projection["minCompletions"], projection["prefillSlots"],
            projection["transferSlots"], projection["decodeSlots"]) != (5, 2, 1, 1, 2):
        raise ValueError("unsupported Dyno-Lean pipeline projection")
    offered = offered_requests(spec)
    if len(offered) != 4 or [item["arrivalMs"] for item in offered] != [0, 1, 2, 3]:
        raise ValueError("projection requires four arrivals at slots 0, 1, 2, 3")
    workload = {
        "schemaVersion": 1,
        "kind": "pipeline-workload",
        "workloadId": projection["workloadId"],
        "horizon": projection["horizon"],
        "minCompletions": projection["minCompletions"],
        "arrivals": [{"request": item["request"], "arrival": item["arrivalMs"]} for item in offered],
    }
    schedule = {
        "schemaVersion": 1,
        "kind": "pipeline-schedule",
        "jobs": [
            {"request": 0, "arrival": 0, "prefill": 0, "transfer": 1,
             "decode": 2, "decodeWorker": 0},
            {"request": 1, "arrival": 1, "prefill": 1, "transfer": 2,
             "decode": 3, "decodeWorker": 1},
        ],
    }
    return workload, schedule


def _source_provenance() -> dict[str, Any]:
    from aisim import _runtime
    from dynamo import _core
    from dynamo.replay import simulation

    source_dir = Path(simulation.__file__).resolve().parent
    git = subprocess.run(["git", "rev-parse", "--show-toplevel", "HEAD"], cwd=source_dir, capture_output=True,
                         text=True, check=False, timeout=10)
    revision = None
    dirty = None
    if git.returncode == 0:
        root, commit = git.stdout.strip().splitlines()
        checkout = Path(root)
        if Path(simulation.__file__).resolve() == checkout / "components/src/dynamo/replay/simulation.py":
            revision = commit
            dirty = bool(subprocess.run(["git", "status", "--porcelain=v1"], cwd=checkout, capture_output=True,
                                       text=True, check=True, timeout=10).stdout.strip())
    return {
        "dynamoRevision": revision,
        "dynamoTrackedOrUntrackedChanges": dirty,
        "packages": {name: version(name) for name in ("ai-dynamo", "ai-dynamo-runtime", "aisim")},
        "pythonVersion": sys.version.split()[0],
        "implementationSha256": {
            "dynamo/replay/simulation.py": sha256(Path(simulation.__file__).read_bytes()),
            "dynamo/_core": sha256(Path(_core.__file__).read_bytes()),
            "aisim/_runtime": sha256(Path(_runtime.__file__).read_bytes()),
        },
        "runner": "dynamo.replay.simulation.DynamoReplayRunnerFactory",
        "outputRequirements": {"capture_per_request": True},
    }


def _prepare_output_dir(output_dir: Path, replace: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()) and not replace:
        raise FileExistsError(f"output directory is not empty: {output_dir}; use --replace explicitly")
    output_dir.mkdir(parents=True, exist_ok=True)
    if replace:
        for name in GENERATED_NAMES:
            (output_dir / name).unlink(missing_ok=True)


def write_capture(
    output_dir: Path, spec_bytes: bytes, native_report: dict[str, Any],
    provenance: dict[str, Any], *, replace: bool = False,
) -> dict[str, Any]:
    """Write evidence; only complete captures get challenge and reward files."""
    spec = load_spec_bytes(spec_bytes)
    rows = native_report.get("per_request")
    if not isinstance(rows, list):
        rows = []
    ledger = reconcile_rows(spec, rows)
    payloads = {
        "spec.json": spec_bytes,
        NATIVE_ROWS_NAME: rows_bytes(rows),
        "native-report.json": json_bytes(native_report),
        "offered-ledger.json": json_bytes(ledger),
    }
    if ledger["captureComplete"]:
        workload, schedule = pipeline_artifacts(spec)
        payloads["pipeline-workload.json"] = json_bytes(workload)
        payloads["pipeline-schedule.json"] = json_bytes(schedule)
        reward_manifest = {
            "schemaVersion": 1,
            "kind": "dyno-lean-fixed-schedule",
            "challengeId": "dynosim-four-arrivals-toy-transfer-v1",
            "workload": {"path": "pipeline-workload.json", "sha256": sha256(payloads["pipeline-workload.json"])},
            "witness": {"path": "pipeline-schedule.json", "sha256": sha256(payloads["pipeline-schedule.json"])},
        }
        payloads["pipeline-reward-manifest.json"] = json_bytes(reward_manifest)
    horizon = spec["lean_projection"]["horizon"]
    observed_completions = sum(
        row.get("terminal_status") == "completed"
        and isinstance(row.get("terminal_time_ms"), (int, float))
        and row["terminal_time_ms"] <= horizon
        for row in rows if isinstance(row, dict)
    )
    handoff_timestamp_gaps = [
        row["source_released_ms"] - row["destination_activated_ms"]
        for row in rows if isinstance(row, dict)
        and isinstance(row.get("source_released_ms"), (int, float))
        and isinstance(row.get("destination_activated_ms"), (int, float))
    ]
    manifest = {
        "schemaVersion": 1,
        "kind": "dynosim-cpu-capture-manifest",
        "provenance": provenance,
        "fileSha256": {name: sha256(content) for name, content in payloads.items()},
        "captureComplete": ledger["captureComplete"],
        "expectedOfferedRequests": ledger["expectedRequests"],
        "nativePerRequestRows": len(rows),
        "nativeCompletedByHorizon": observed_completions if ledger["captureComplete"] else None,
        "horizonMs": horizon,
        "interpretation": {
            "nativeObservedSourceReleaseMinusDestinationActivationMs": (
                sorted(set(handoff_timestamp_gaps)) if ledger["captureComplete"] else None
            ),
            "nativeHandoffTimestampsAvailableForAllRows": len(handoff_timestamp_gaps) == len(rows),
            "leanTransferSlots": 1,
            "leanScheduleIsConstructedWitness": ledger["captureComplete"],
            "hardwareCeilingOrEmpiricalMeasurement": False,
        },
    }
    manifest_bytes = json_bytes(manifest)
    _prepare_output_dir(output_dir, replace)
    reward = payloads.pop("pipeline-reward-manifest.json", None)
    for name, content in payloads.items():
        (output_dir / name).write_bytes(content)
    (output_dir / "manifest.json").write_bytes(manifest_bytes)
    if reward is not None:
        (output_dir / "pipeline-reward-manifest.json").write_bytes(reward)
    return manifest


def run_native(spec: dict[str, Any]) -> dict[str, Any]:
    from aisim.sweeper.replay import BackendDeploymentSpec, ReplayOutputRequirements, ReplaySpec
    from dynamo.replay.simulation import DynamoReplayRunnerFactory

    replay_spec = ReplaySpec(
        backend_deployment=BackendDeploymentSpec(**spec["backend_deployment"]),
        workload=spec["workload"],
        goal=spec["goal"],
    )
    runner = DynamoReplayRunnerFactory().create(0)
    try:
        report = runner.run(replay_spec, output_requirements=ReplayOutputRequirements(capture_per_request=True))
        return report.metadata["native_report"]
    finally:
        runner.close()


def capture(output_dir: Path, spec_path: Path = SPEC_PATH, *, replace: bool = False) -> dict[str, Any]:
    spec_bytes = spec_path.read_bytes()
    spec = load_spec_bytes(spec_bytes)
    if output_dir.exists() and any(output_dir.iterdir()) and not replace:
        raise FileExistsError(f"output directory is not empty: {output_dir}; use --replace explicitly")
    provenance = _source_provenance()
    return write_capture(output_dir, spec_bytes, run_native(spec), provenance, replace=replace)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replace", action="store_true", help="replace known generated files in a populated directory")
    args = parser.parse_args()
    manifest = capture(args.output_dir, replace=args.replace)
    print(json.dumps({
        "captureComplete": manifest["captureComplete"],
        "nativeRowsSha256": manifest["fileSha256"][NATIVE_ROWS_NAME],
        "nativeCompletedByHorizon": manifest["nativeCompletedByHorizon"],
        "manifest": str(args.output_dir / "manifest.json"),
    }, sort_keys=True))
    return 0 if manifest["captureComplete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
