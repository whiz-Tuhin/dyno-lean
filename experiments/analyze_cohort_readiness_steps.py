"""Explain observed first-issue gaps using the sealed scheduler and graph ledgers."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from .check_cohort_readiness import check_allocation, check_pair, p95, read
from .vllm_cohort_readiness_lite import FORMAT as LITE_FORMAT


def measured_steps(folder):
    before = read(folder / "early-receive-before.json")
    after = read(folder / "early-receive-after.json")
    old_steps = before["lengthBatching"]["rows"]
    new_steps = after["lengthBatching"]["rows"]
    old_graph = before["graphContext"]["batches"]
    new_graph = after["graphContext"]["batches"]
    if new_steps[:len(old_steps)] != old_steps or new_graph[:len(old_graph)] != old_graph:
        raise ValueError("scheduler or graph receipt does not preserve its warmup prefix")
    rows = {}
    for step, graph in zip(new_steps[len(old_steps):], new_graph[len(old_graph):], strict=True):
        short, long = step["shortScheduled"], step["longScheduled"]
        mode, _, input_tokens = graph
        if (step["step"] in rows or bool(short) == bool(long) or sum(input_tokens) != short + long
                or mode not in {"FULL", "NONE"} or set(input_tokens) != {1}):
            raise ValueError("graph forwards do not match the homogeneous one-token scheduler tape")
        rows[step["step"]] = ("short" if short else "long", mode, short + long)
    if list(rows) != sorted(rows):
        raise ValueError("scheduler receipt contains disordered step numbers")
    return rows, after["lengthBatching"]["readinessObservation"]["attempts"]


def analyze(allocations, roots):
    samples = defaultdict(list)
    arms = []
    minimum = defaultdict(int)
    for allocation, root in zip(allocations, roots, strict=True):
        for arm, result in allocation["comparison"].items():
            if not result["probeOn"]:
                continue
            steps, attempts = measured_steps(root / "arms" / arm)
            selected = result["issueTrace"]["observations"]
            delayed = defaultdict(int)
            for row in selected.values():
                cohort = "short" if row["promptTokens"] + 8 <= 272 else "long"
                eligible, issued = row["eligibleStep"], row["issuedStep"]
                if issued not in steps or steps[issued][0] != cohort or eligible > issued:
                    raise ValueError("first issued request does not match its realized scheduler cohort")
                group, mode, _ = steps.get(eligible, ("empty", "empty", 0))
                relationship = group if group == "empty" else "same" if group == cohort else "opposite"
                samples[(cohort, issued - eligible, relationship, mode)].append(row["eligibilityToFirstIssueUs"])
                if eligible != issued:
                    delayed[cohort] += 1
            arms.append({"jobId": allocation["allocation"]["slurmJobId"], "arm": arm,
                         "selectedOffers": len(selected), "shortWaitedBeyondEligibleStep": delayed["short"],
                         "longWaitedBeyondEligibleStep": delayed["long"]})
            minimum["registeredAttempts"] += len(attempts)
            if allocation.get("traceFormat") == LITE_FORMAT:
                minimum["observedFirstEligibleWaiting"] += sum(row["waitingEligible"] is not None for row in attempts.values())
                minimum["newlyAdmittedIssuesRecorded"] += sum(row["firstIssue"] is not None for row in attempts.values())
            else:
                minimum["observedFirstEligibleWaiting"] += sum(row.get("eligibleQueue") == "waiting" for row in attempts.values())
                minimum["scheduledItemsVisitedByFinalizer"] += sum(row[2] for row in steps.values())
                minimum["schedulerStepFinalizerCalls"] += max(steps) - min(steps) + 1
    groups = [{"cohort": cohort, "stepsUntilIssue": gap, "eligibleStepCohort": relationship,
               "eligibleStepGraphMode": mode, "offers": len(values), "medianUs": median(values), "p95Us": p95(values)}
              for (cohort, gap, relationship, mode), values in sorted(samples.items())]
    return {"arms": arms, "observedEligibilityToFirstIssue": groups, "recordingWorkLowerBounds": dict(minimum)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("abba", type=Path)
    parser.add_argument("baab", type=Path)
    args = parser.parse_args()
    roots = (args.abba, args.baab)
    allocations = [check_allocation(root, args.stage / sequence) for root, sequence in zip(roots, ("abba", "baab"), strict=True)]
    pair = check_pair(*allocations)
    result = {"schemaVersion": 1, "kind": "gb300-cohort-readiness-step-audit", "probeStatus": pair["status"],
              "gainScored": False, **analyze(allocations, roots),
              **({"traceFormat": pair["traceFormat"]} if "traceFormat" in pair else {})}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
