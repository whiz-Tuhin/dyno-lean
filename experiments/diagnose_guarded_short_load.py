"""Measure route cohorts in a checked guarded short-load allocation."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from dynosim.capture import json_bytes, sha256
from .check_handoff_isolation import frontend_trace
from .gb300_handoff_metrics import SHORT_LOAD_EXPERIMENT
from .live_engine_codesign import load_plan


def ttft_us(row: dict) -> int:
    return row["firstTokenUs"] - row["arrivalUs"]


def qualifies(row: dict, plan: dict) -> bool:
    return (ttft_us(row) <= plan["ttftUs"]
            and row["lastTokenUs"] - row["firstTokenUs"] <= plan["meanItlUs"] * (row["emittedTokens"] - 1)
            and row["terminalUs"] - row["arrivalUs"] <= plan["responseUs"])


def diagnose(captures: Path, receipt: Path) -> dict:
    raw = receipt.read_bytes()
    checked = json.loads(raw)
    plan, plan_sha = load_plan(captures / "plan.json")
    if (checked.get("experiment") != SHORT_LOAD_EXPERIMENT or plan.get("conditionalExperiment") != SHORT_LOAD_EXPERIMENT
            or checked["planSha256"] != plan_sha or not checked["qualityClear"] or checked["routeQualificationErrors"]):
        raise ValueError("expected the checked guarded allocation with intact token and route evidence")
    offers = {row["id"]: row for row in plan["requests"]}
    pairs = []
    for block, names in (("calibration", ("baseline", "engineOnly")),
                         ("comparison", ("baseline", "routerOnly")),
                         ("comparison", ("engineOnly", "joint"))):
        scope = captures / "arms"
        if block == "calibration":
            scope /= "calibration"
        result = checked["serving"][block]
        launch_bytes = (scope / "launch-receipt.json").read_bytes()
        if (sha256(launch_bytes) != result["gb300"]["launchSha256"] or result["leanVerdict"]["status"] != "accepted"
                or result["gb300"]["slurmJobId"] != checked["slurmJobId"]):
            raise ValueError("mismatched launch or Lean verdict")
        launch = json.loads(launch_bytes)
        outcomes, traces = {}, {}
        for arm in names:
            directory = scope / arm
            trace, trace_summary = frontend_trace(directory / "frontend-request", offers)
            capture = (directory / "capture.json").read_bytes()
            if (sha256(capture) != result["captureSha256"][arm]
                    or trace_summary.get("sha256") != launch["arms"][arm]["files"]["frontend-request"]
                    or trace.keys() != offers.keys()):
                raise ValueError(f"incomplete or unsealed capture for {block}/{arm}")
            rows = json.loads(capture)["outcomes"]
            by_id = {row["id"]: row for row in rows}
            if (len(rows) != len(offers) or by_id.keys() != offers.keys()
                    or any(row["status"] != "completed" or row["emittedTokens"] < 2
                           or row["tokenSha256"] != offers[row["id"]]["expectedTokenSha256"] for row in rows)
                    or sum(qualifies(row, plan) for row in rows) != result["arms"][arm]["qualityQualified"]):
                raise ValueError(f"failed to reproduce exact-output goodput for {block}/{arm}")
            outcomes[arm], traces[arm] = by_id, trace

        baseline, candidate = names
        cohorts = defaultdict(list)
        for identity, offer in offers.items():
            local_before, local_after = (traces[arm][identity]["worker"].get("prefill_worker_id") is None for arm in names)
            short = len(offer["prompt"]) < 128
            if local_before != short or (local_after and not short):
                raise ValueError("expected the calibrated static short rule and a long-prompt remote route")
            cohort = "shortStayedLocal" if short and local_after else "shortMovedRemote" if short else "longStayedRemote"
            cohorts[cohort].append(identity)

        diagnostics = {}
        for cohort, identities in cohorts.items():
            first, second = ([outcomes[arm][identity] for identity in identities] for arm in names)
            diagnostics[cohort] = {
                "offers": len(identities),
                "qualified": [sum(qualifies(row, plan) for row in rows) for rows in (first, second)],
                "pairedTtftMedianDeltaMs": round(median(ttft_us(after) - ttft_us(before)
                                                      for before, after in zip(first, second, strict=True)) / 1000, 3),
                "pairedDispatchMedianDeltaMs": round(median(after["dispatchDelayUs"] - before["dispatchDelayUs"]
                                                          for before, after in zip(first, second, strict=True)) / 1000, 3),
            }
        pairs.append({"block": block, "arms": list(names), "cohorts": diagnostics})
    observed_idle = [pair["cohorts"]["shortMovedRemote"]["offers"] for pair in pairs[1:]]
    if observed_idle != checked["shortLocalToObservedIdlePrefill"]:
        raise ValueError("some short moves have no verified idle-prefill observation")
    return {"schemaVersion": 1, "kind": "gb300-guarded-short-load-cohorts", "slurmJobId": checked["slurmJobId"],
            "sourceResultSha256": sha256(raw), "planSha256": plan_sha, "signedAa": checked["signedAa"],
            "measurement": "Matched offers grouped by observed route. Descriptive cohort comparisons on one allocation.",
            "phaseDiagnostics": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("captures", "receipt", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(diagnose(args.captures, args.receipt)))
