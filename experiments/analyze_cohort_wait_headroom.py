"""Bound the gain from removing opposite-cohort waits in the archived GB300 run."""

import argparse
from collections import Counter, defaultdict
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from dynosim.capture import json_bytes, sha256
from .analyze_cohort_readiness_steps import measured_steps
from .audit_glm_c640 import check
from .check_cohort_readiness import check_allocation, check_pair, check_trace, p95, read
from .check_glm_pair_witness import LEAN
from .check_handoff_isolation import frontend_trace


COMMAND = "check-cohort-wait-upper-bound"
CAPTURE_BOUND = 272
TAIL_INPUT_TOKENS = 1024


def arm_inputs(folder, plan):
    offers = {row["id"]: row for row in plan["requests"]}
    front, _ = frontend_trace(folder / "frontend-request", offers)
    before, after = [read(folder / f"early-receive-{point}.json")["lengthBatching"]["readinessObservation"]
                     for point in ("before", "after")]
    traced = check_trace(before, after, offers, front)["observations"]
    steps, _ = measured_steps(folder)
    rows, tail = [], []
    for row in read(folder / "capture.json")["outcomes"]:
        observation = traced[row["id"]]
        short = row["inputTokens"] + row["emittedTokens"] <= CAPTURE_BOUND
        eligible, issued = (observation[key] for key in ("eligibleStep", "issuedStep"))
        own_cohort = "short" if short else "long"
        if issued not in steps or steps[issued][0] != own_cohort or issued - eligible not in (0, 1):
            raise ValueError("the first positive issue differs from the archived cohort or single-step fence")
        wait, behind_eager = 0, False
        if issued != eligible:
            if eligible not in steps or steps[eligible][0] == own_cohort:
                raise ValueError("the delayed attempt lacks the opposite-cohort forward it waited behind")
            wait = ceil(observation["eligibilityToFirstIssueUs"])
            behind_eager = short and steps[eligible][1] == "NONE"
        ttft = row["firstTokenUs"] - row["arrivalUs"]
        rows.append({"inputTokens": row["inputTokens"], "outputTokens": row["emittedTokens"], "firstTokenUs": ttft,
                     "responseUs": row["terminalUs"] - row["arrivalUs"],
                     "tokenSpanUs": row["lastTokenUs"] - row["firstTokenUs"],
                     "opposingWaitUs": wait, "shortBehindEager": behind_eager})
        if row["inputTokens"] == TAIL_INPUT_TOKENS:
            timing = front[row["id"]]
            tail_timing = {"prefillWaitMs": timing["prefill_wait_time_ms"], "prefillMs": timing["prefill_time_ms"],
                           "prefillCompleteToFirstDecodeTokenMs": timing["kv_transfer_estimated_latency_ms"],
                           "decodeReceiptToIssueMs": observation["receiptToFirstIssueUs"] / 1000}
            if any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in tail_timing.values()):
                raise ValueError("the long-prompt cohort is missing finite frontend or decoder durations")
            tail.append((ttft - wait <= plan["ttftUs"], tail_timing))
    return rows, tail


def recompute(rows, limits, scenario):
    full, short, long = [], [], []
    failed = Counter()
    for row in rows:
        shift = row["opposingWaitUs"] if scenario == "everyOpposingWait" or (
            scenario == "shortBehindEager" and row["shortBehindEager"]) else 0
        first = row["firstTokenUs"] - shift
        full.append(first)
        (short if row["inputTokens"] + row["outputTokens"] <= CAPTURE_BOUND else long).append(first)
        if (first > limits["ttftUs"] or row["responseUs"] - shift > limits["responseUs"]
                or row["tokenSpanUs"] > limits["meanItlUs"] * (row["outputTokens"] - 1)):
            failed[row["inputTokens"]] += 1
    return {"goodput": len(rows) - failed.total(), "p95TtftUs": p95(full),
            "p95ShortTtftUs": p95(short), "p95LongTtftUs": p95(long),
            "remainingMissesByInputTokens": [{"inputTokens": n, "misses": count} for n, count in sorted(failed.items())]}


def analyze(stage, roots, lean):
    checked = [check_allocation(root, stage / order) for root, order in zip(roots, ("abba", "baab"), strict=True)]
    pair = check_pair(*checked)
    stock_variation = max(map(abs, pair["sameSettingDeltas"]["goodput"]))
    limits = {key: read(roots[0] / "plan.json")[key] for key in ("ttftUs", "responseUs", "meanItlUs")}
    inputs, sources = [], []
    long_tail = defaultdict(list)
    for root, allocation in zip(roots, checked, strict=True):
        plan = read(root / "plan.json")
        if any(plan[key] != value for key, value in limits.items()):
            raise ValueError("the two allocations used different serving limits")
        for arm, result in allocation["comparison"].items():
            if result["probeOn"]:
                folder = root / "arms" / arm
                rows, tail = arm_inputs(folder, plan)
                inputs.append(rows)
                for meets_target, timing in tail:
                    long_tail["withinTtftTarget" if meets_target else "overTtftTarget"].append(timing)
                sources.append({"jobId": allocation["allocation"]["slurmJobId"], "arm": arm,
                                "captureSha256": sha256((folder / "capture.json").read_bytes()),
                                "captureGoodput": result["goodput"], "captureP95TtftUs": result["p95TtftUs"]})
    payload = {"schemaVersion": 1, "kind": "cohort-wait-upper-bound", "limits": limits, "arms": inputs}
    verdict = check(lean, payload, "accepted", command=COMMAND)
    scenarios = ("observed", "shortBehindEager", "everyOpposingWait")
    for rows, source, result in zip(inputs, sources, verdict["details"]["arms"], strict=True):
        if (any(recompute(rows, limits, name) != result[name] for name in scenarios)
                or result["observed"]["goodput"] != source["captureGoodput"]
                or result["observed"]["p95TtftUs"] != source["captureP95TtftUs"]):
            raise ValueError("Lean, the re-score and the validated native benchmark disagree")
    same_shape_timings = {group: {"offers": len(rows), "medianMs": {
        name: median(row[name] for row in rows) for name in rows[0]}} for group, rows in sorted(long_tail.items())}
    return {"schemaVersion": 1, "kind": "gb300-cohort-wait-headroom", "limits": limits, "sources": sources,
            "scope": "Archived instrumented Qwen3-8B GB300 runs; optimistic shifts with inter-token gaps and other work fixed",
            "probeStatus": pair["status"], "stockGoodputVariation": stock_variation, "gainScored": False,
            "tailInputTokens": TAIL_INPUT_TOKENS, "sameShapeTimings": same_shape_timings,
            "independentRescoreMatched": True, "leanInputSha256": sha256(json_bytes(payload)), "leanVerdict": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("stage", "abba", "baab", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(analyze(args.stage, (args.abba, args.baab), args.lean)))


if __name__ == "__main__":
    main()
