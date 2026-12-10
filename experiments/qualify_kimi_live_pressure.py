"""Run the staged C56 allocation observer and Lean window check against native CPU paths."""

import argparse
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
import logging
from pathlib import Path
from unittest.mock import patch

from dynosim.capture import json_bytes
from .check_kimi_live_pressure import capture, verify
from .check_glm_pair_witness import LEAN
from .check_kimi_agentx_stock_prefill import pressure_evidence
from .qualify_kimi_agentx_stock_capture import verify_loader
from .qualify_kimi_store_pressure import load_native, run_case
from .stage_kimi_prefill_reuse import PROBE


def qualify(source, packet, lean):
    manifest = json.loads((packet / "capture-manifest.json").read_bytes())
    if not manifest.get("storePressure") or manifest.get("decodeHandoff") or manifest.get("prefixForward"):
        raise ValueError("expected the isolated pressure packet")
    verify_loader(packet, source, False, False, False, True, bool(manifest.get("lookupService")))
    overlay = packet / "prefill-overlay"
    spec = spec_from_file_location("kimi_store_pressure_fixture_probe", overlay / PROBE)
    observer = module_from_spec(spec)
    spec.loader.exec_module(observer)
    clock = iter(range(1000, 2000))
    scope = "pressure-fixture"
    output = StringIO()
    logger = logging.Logger("pressure-fixture", logging.INFO)
    logger.addHandler(logging.StreamHandler(output))
    observer.SCOPE, observer.CAPTURE_STORE_PRESSURE, observer.LOGGER = scope, True, logger
    observer.CAPTURE_PREFILL_WINDOW = True
    observer.monotonic_ns = lambda: next(clock)
    native = load_native(source, overlay=overlay, observer=observer)
    run_case(native, "step-gate", observer=observer)
    run_case(native, "full-gate", observer=observer, full=True)
    run_case(native, "active-owner", observer=observer, keep_owner=True)
    run_case(native, "capacity-control", observer=observer, reserved=2)
    with patch.object(observer, "_STORE_PRESSURE_REFS", 0):
        run_case(native, "pin-limit", observer=observer)
    before = output.tell()
    with patch.object(observer, "CAPTURE_STORE_PRESSURE", False):
        run_case(native, "observer-off", observer=observer)
    if observer.STORE_PRESSURE_MARKER in output.getvalue()[before:]:
        raise ValueError("the disabled observer emitted events")

    logs = [output.getvalue().encode()]
    observations = capture(logs, scope)
    windows = verify(lean, observations, "accepted")["details"]["windows"]
    actual = [(row["gate"], row["coverage"], row["storePinsCouldCoverAtDenial"],
               row["releasedAtLeastTheOriginalDeficit"]) for row in windows]
    if actual != [
        ("step", "complete", True, True), ("full", "complete", True, True),
        ("step", "complete", False, False), ("step", "complete", False, False),
        ("step", "pin_limit", None, False),
    ]:
        raise ValueError(f"unexpected pressure-window verdicts: {actual}")
    mutations = {
        "wrongPool": lambda row: row["retired"][0].update(pool="another-pool"),
        "wrongClock": lambda row: row["retired"][0].update(clock="another-clock"),
        "wrongAttempt": lambda row: row["scheduled"].update(attemptId="another-attempt"),
        "impossibleDenial": lambda row: row["denied"].update(free=4),
    }
    negatives = {}
    for name, mutate in mutations.items():
        altered = deepcopy(observations)
        mutate(altered["windows"][0])
        negatives[name] = verify(lean, altered, "rejected")["status"]
    incomplete = deepcopy(observations)
    incomplete["windows"][0]["retired"].pop(0)
    summary = verify(lean, incomplete, "accepted")["details"]["windows"][0]
    if summary["releasedAtLeastTheOriginalDeficit"]:
        raise ValueError("missing retirement was credited as a release from all save jobs")
    frontend = {f"offer-{i}": {"request_id": row["requestId"], "worker": {"prefill_worker_id": 3, "prefill_dp_rank": 0}}
                for i, row in enumerate(windows[:-1])}
    layout = {(scope, 0): (3, 0)}
    profiled = pressure_evidence(logs, frontend, layout, lean)
    if profiled["joinedWindows"] != 4 or profiled["excludedWindows"] != {"no_joined_profiling_offer": 1}:
        raise ValueError("gate evidence did not respect the independent profiling ledger")
    frontend["offer-0"]["worker"]["prefill_worker_id"] = 4
    try:
        pressure_evidence(logs, frontend, layout, lean)
    except ValueError as error:
        if "different prefill worker" not in str(error):
            raise
    else:
        raise ValueError("pressure evidence accepted the wrong Dynamo prefill worker")
    return {"kind": "kimi-mooncake-pressure-observer-qualification", "schemaVersion": 1,
            "engineRevision": manifest["engineRevision"], "windowPlanSha256": manifest["windowPlanSha256"],
            "measurementScope": "C56 prefill observer loading and CPU replay with scripted acknowledgements",
            "observerOffSilent": True, "sourceDriftRejected": True, "missingRetirementUncredited": True,
            "wrongFrontendWorkerRejected": True, "joinedProfilingWindows": profiled["joinedWindows"],
            "negativeControls": negatives, "windows": windows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.packet, args.lean)))
