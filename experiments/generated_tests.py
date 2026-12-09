"""Run Lean-generated model tests against a real Dynamo adapter."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile

from dynosim.capture import json_bytes


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEAN = ROOT / ".lake/build/bin/dyno-lean"
DEFAULT_NATIVE = ROOT / "rust-adapter/target/debug/dyno-lean-slot-trace"
GENERATORS = {"slot-lifecycle": "generate-slot-tests", "slot-routing": "generate-slot-routing-tests"}
CAPTURE_KINDS = {"slot-lifecycle-test": "router-expiry", "slot-routing-test": "router-expiry-routed"}
BATCH_EXIT_CODES = {"accepted": 0, "rejected": 1, "invalid_input": 2, "inconclusive": 3}


def json_lines(rows):
    return "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)


def run_process(command, stdin=None):
    return subprocess.run([str(part) for part in command], input=stdin, text=True, capture_output=True, timeout=45)


def generated_plans(lean, depth, component="slot-lifecycle"):
    result = run_process([lean, GENERATORS[component], depth])
    if result.returncode:
        raise ValueError(f"Lean could not generate the plan: {result.stdout or result.stderr}")
    plans = [json.loads(line) for line in result.stdout.splitlines()]
    if not plans or any(plan["schemaVersion"] != 1 or plan["kind"] != f"{component}-test"
                        or len(plan["actions"]) != depth for plan in plans):
        raise ValueError("Lean did not generate the requested case family and depth")
    return plans


def check_actions(plan, capture):
    if capture.get("kind") == "slot-lifecycle-capture-error":
        if capture.get("caseId") != plan["caseId"]:
            raise ValueError("the native error belongs to a different case")
        return {"status": "adapter_error", "reason": capture["error"]}
    if capture.get("kind") != CAPTURE_KINDS[plan["kind"]]:
        return {"status": "adapter_error", "reason": "native_capture_kind_differs_from_generated_plan",
                "details": {"expectedKind": CAPTURE_KINDS[plan["kind"]], "observedKind": capture.get("kind")}}
    if capture["key"]["requestId"] != plan["caseId"]:
        raise ValueError("a native capture belongs to a different case")
    events = capture["events"]
    if len(events) != len(plan["actions"]):
        return {"status": "inconclusive", "reason": "native_event_count_differs_from_generated_plan"}
    for index, (planned, observed) in enumerate(zip(plan["actions"], events, strict=True)):
        if planned != {key: observed.get(key) for key in planned}:
            return {"status": "rejected", "reason": "native_event_differs_from_generated_plan",
                    "details": {"sequence": index, "predicted": planned, "observed": observed}}
    return None


def counterexample(plan, verdict):
    details = verdict.get("details", {})
    sequence = details.get("sequence")
    actions = plan["actions"]
    if type(sequence) is int and 0 <= sequence < len(actions):
        # The stateful checker stops at the first divergence. Later actions are unnecessary to replay it.
        actions = actions[:sequence + 1]
    return {"caseId": plan["caseId"], "status": verdict["status"], "reason": verdict["reason"],
            "details": details, "replay": {**plan, "actions": actions}}


def run_suite(lean, native, plans):
    identifiers = [plan["caseId"] for plan in plans]
    if not identifiers or len(identifiers) != len(set(identifiers)):
        raise ValueError("the generated suite must contain distinct case IDs")
    component = plans[0]["kind"].removesuffix("-test")
    if component not in GENERATORS or any(plan["kind"] != f"{component}-test" for plan in plans):
        raise ValueError("the generated suite must use a single supported case kind")
    native_run = run_process([native, "--generated-jsonl"], json_lines(plans))
    if native_run.returncode:
        raise ValueError(f"the native adapter failed to run: {native_run.stderr.strip()}")
    captures = [json.loads(line) for line in native_run.stdout.splitlines()]
    if len(captures) != len(plans):
        raise ValueError("the native adapter returned a different number of cases")
    provenance = {(capture["capture"]["revision"], capture["capture"].get("trackedChanges"))
                  for capture in captures if capture.get("kind") != "slot-lifecycle-capture-error"}
    if len(provenance) > 1:
        raise ValueError("the native captures have different source identities")
    checked_plans, checked_captures = [], []
    counts = Counter()
    failures = []

    def record(plan, verdict):
        counts[verdict["status"]] += 1
        if verdict["status"] != "accepted":
            failures.append(counterexample(plan, verdict))

    for plan, capture in zip(plans, captures, strict=True):
        if mismatch := check_actions(plan, capture):
            record(plan, mismatch)
        else:
            checked_plans.append(plan)
            checked_captures.append(capture)
    if checked_captures:
        with tempfile.TemporaryDirectory(prefix="dyno-generated-tests-") as temp:
            path = Path(temp) / "observations.jsonl"
            path.write_text(json_lines(checked_captures))
            replay = run_process([lean, "replay-batch", path])
        result = json.loads(replay.stdout)
        if result["reason"] != "batch_checked":
            raise ValueError(f"Lean could not replay the native captures: {result['reason']}")
        rows = result["details"]["results"]
        batch_counts = Counter(row["verdict"]["status"] for row in rows)
        batch_status = next((status for status in ("invalid_input", "rejected", "inconclusive")
                             if batch_counts[status]), "accepted")
        if (batch_counts.keys() - BATCH_EXIT_CODES.keys() or result["status"] != batch_status
                or replay.returncode != BATCH_EXIT_CODES[batch_status]):
            raise ValueError("Lean's batch status or exit code disagrees with its case verdicts")
        for index, (plan, row) in enumerate(zip(checked_plans, rows, strict=True), 1):
            if row["line"] != index:
                raise ValueError("Lean's result did not retain the trace order")
            record(plan, row["verdict"])
    failures.sort(key=lambda failure: len(failure["replay"]["actions"]))
    verdict = ("failed" if counts["rejected"] else "inconclusive" if failures else "passed")
    return {"schemaVersion": 1, "kind": "dyno-lean-test-report", "component": component,
            "status": verdict, "cases": len(plans), "maxActions": max(len(plan["actions"]) for plan in plans),
            "counts": {status: counts[status] for status in ("accepted", "rejected", "inconclusive",
                                                            "invalid_input", "adapter_error")},
            "dynamoBuild": dict(zip(("revision", "trackedChanges"), next(iter(provenance)))) if provenance else None,
            "counterexamples": failures[:5], "totalFailures": len(failures)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=GENERATORS, default="slot-lifecycle", help="model to generate from")
    parser.add_argument("--depth", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--replay", type=Path, help="run one case previously saved as JSON")
    parser.add_argument("--lean", type=Path, default=DEFAULT_LEAN)
    parser.add_argument("--native", type=Path, default=DEFAULT_NATIVE)
    parser.add_argument("--json", action="store_true", help="emit a machine-readable report")
    args = parser.parse_args()
    try:
        plans = ([json.loads(args.replay.read_bytes())] if args.replay else
                 generated_plans(args.lean, args.depth, args.component))
        report = run_suite(args.lean, args.native, plans)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError) as error:
        report = {"schemaVersion": 1, "kind": "dyno-lean-test-report", "component": args.component,
                  "status": "infrastructure_error", "error": str(error)}
    if args.json:
        print(json_bytes(report).decode(), end="")
    elif report["status"] == "infrastructure_error":
        print(f"Infrastructure error. {report['error']}")
    else:
        label = report["component"].replace("-", " ").capitalize()
        print(f"{label} {report['status']}. Lean checked {report['counts']['accepted']} of {report['cases']} cases.")
        for failure in report["counterexamples"]:
            print(f"{failure['caseId']}: {failure['reason']}")
            print(json.dumps(failure["details"]))
            print("Replay case", json.dumps(failure["replay"]))
    return {"passed": 0, "failed": 1, "infrastructure_error": 2, "inconclusive": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
