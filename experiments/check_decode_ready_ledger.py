"""Join sealed engine readiness events to scored HTTP offers and check them in Lean."""

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess
from types import SimpleNamespace

from dynosim.capture import json_bytes, sha256
from .check_handoff_isolation import frontend_trace
from .check_split_budget_pair import read_outcomes
from .live_engine_codesign import ARMS, compare, load_plan, percentile


def joined_samples(path: Path, traces: dict, setup_contexts: set) -> tuple[list[dict], int]:
    by_router = defaultdict(list)
    selected = {trace["request_id"] for trace in traces.values()}
    if len(selected) != len(traces) or not all(selected):
        raise ValueError("the scored HTTP offers lack distinct Dynamo request IDs")
    setup = set()
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        if row["event"] not in ("kv_ready", "first_scheduled_after_ready", "kv_failed"):
            raise ValueError(f"an unqualified readiness event occurred: {row['event']}")
        context = row["dynamoRequestId"]
        if context not in selected:
            if context not in setup_contexts:
                raise ValueError("an engine readiness event has no scored or setup frontend trace")
            setup.add(context)
        else:
            by_router[context].append(row)

    samples = []
    for offer, trace in traces.items():
        events = by_router[trace["request_id"]]
        if [row["event"] for row in events] != ["kv_ready", "first_scheduled_after_ready"]:
            raise ValueError(f"expected exactly one ready/first-scheduled pair for {offer}")
        ready, scheduled = events
        fields = ("enginePid", "engineRequestId")
        if (any(ready[key] != scheduled[key] for key in fields) or not ready["engineRequestId"]
                or type(ready["enginePid"]) is not int or ready["enginePid"] <= 0):
            raise ValueError(f"readiness and first schedule belong to different engine attempts for {offer}")
        samples.append({"offerId": offer, "engineAttemptId": f"{ready['enginePid']}:{ready['engineRequestId']}",
                        "readyNs": ready["timeNs"], "firstScheduledNs": scheduled["timeNs"]})
    if len({sample["engineAttemptId"].split(":", 1)[0] for sample in samples}) != 1:
        raise ValueError("the selected cohort must share one decode process and monotonic clock")
    return samples, len(setup)


def check_wire(plan_path: Path, captures: Path, reference: Path, output: Path, checker: Path) -> dict:
    plan, digest = load_plan(plan_path)
    source, source_digest = load_plan(reference.parent / "plan.json")
    if (not plan.get("captureDecodeReadiness") or plan["concurrency"] != 1
            or not plan.get("captureTokenIds") or plan["sourcePlanSha256"] != source_digest
            or plan["requests"] != source["requests"]):
        raise ValueError("expected the isolated replay of the sealed source offers")
    probe_receipt = (plan_path.parent / "probe" / "probe-receipt.json").read_bytes()
    expected_mounts = json.loads(probe_receipt)["instrumentedSha256"]
    recorded_inputs = {}
    for line in (captures.parent / "input-sha256.txt").read_text().splitlines():
        file_hash, name = line.split(maxsplit=1)
        recorded_inputs[Path(name).name] = file_hash
    if (sha256(probe_receipt) != plan["probeReceiptSha256"]
            or {name: recorded_inputs.get(name) for name in expected_mounts} != expected_mounts
            or sha256((plan_path.parent / "runner" / "experiments" / "vllm_kv_ready_probe.py").read_bytes())
            != json.loads(probe_receipt)["probeSha256"]):
        raise ValueError("the recorded probe mounts or module differ from the staged overlay")
    launch = captures / "launch-receipt.json"
    args = SimpleNamespace(captures=[captures / arm / "capture.json" for arm in ARMS],
                           output=output / "serving", checker=checker)
    comparison = compare(args, plan, digest, launch)
    launched = json.loads(launch.read_bytes())
    historical = json.loads((reference / "launch-receipt.json").read_bytes())
    offers = {row["id"]: row for row in plan["requests"]}
    arms = {}
    for arm in ARMS:
        directory = captures / arm
        old_capture = reference / arm / "capture.json"
        if sha256(old_capture.read_bytes()) != historical["arms"][arm]["files"]["capture.json"]:
            raise ValueError(f"the historical {arm} output capture has changed")
        before = {row["id"]: row["tokenSha256"] for row in read_outcomes(old_capture) if row["status"] == "completed"}
        current = {row["id"]: row["tokenSha256"] for row in read_outcomes(directory / "capture.json")
                   if row["status"] == "completed"}
        if before != current or current.keys() != offers.keys():
            raise ValueError(f"{arm} fails the isolated output parity check")
        arms[arm] = {"completed": len(current), "sameLayoutReferenceMatches": len(current),
                     "batchTokenBudget": comparison["gb300"]["arms"][arm]["advertisedBatchTokens"]}
        if arm in ("baseline", "engineOnly"):
            continue

        traces, _ = frontend_trace(directory / "frontend-request", offers)
        runtime = json.loads((directory / "runtime.json").read_bytes())
        routes = runtime["verifiedHandoffRoute"]
        if traces.keys() != offers.keys() or any(
                any((trace.get("worker") or {}).get(role) != routes[role]
                    for role in ("prefill_worker_id", "decode_worker_id")) for trace in traces.values()):
            raise ValueError(f"{arm} contains missing/frontend rows or a different worker route")
        traces = {offer: traces[offer] for offer in offers}
        setup_contexts = set()
        for line in (directory / "frontend-request").read_bytes().splitlines():
            envelope = json.loads(line)
            event = envelope.get("event", envelope)
            row = event.get("request") or {}
            if event.get("event_type") == "request_end" and row.get("request_id") and not row.get("x_request_id"):
                setup_contexts.add(row["request_id"])
        sidecar = directory / "decode-kv-ready.jsonl"
        raw_digest = sha256(sidecar.read_bytes())
        if launched["arms"][arm]["files"].get(sidecar.name) != raw_digest:
            raise ValueError(f"{arm} changed its sealed decode readiness sidecar")
        samples, setup = joined_samples(sidecar, traces, setup_contexts)
        workload = output / f"{arm}-readiness-workload.json"
        observed = output / f"{arm}-readiness-observations.json"
        workload.write_bytes(json_bytes({"schemaVersion": 1, "kind": "decode-readiness-workload", "offerIds": list(offers)}))
        observed.write_bytes(json_bytes({"schemaVersion": 1, "kind": "decode-readiness-observations", "samples": samples}))
        checked = subprocess.run([checker, "check-decode-readiness", workload, observed],
                                 capture_output=True, check=True, timeout=30)
        verdict = json.loads(checked.stdout)
        waits = verdict["details"]["waitsNs"]
        handoff = [trace.get("kv_transfer_estimated_latency_ms") for trace in traces.values()]
        if any(type(span) not in (int, float) or not isfinite(span) or span * 1e6 < wait
               for span, wait in zip(handoff, waits, strict=True)):
            raise ValueError(f"{arm} has a readiness wait outside the measured router handoff interval")
        arms[arm].update(joinedReadyToSchedule=len(waits), unscoredEngineContexts=setup,
                         readyToScheduleMedianMs=median(waits) / 1e6, readyToScheduleP95Ms=percentile(waits, .95),
                         routerHandoffMedianMs=median(handoff), rawReadinessSha256=raw_digest,
                         readinessSha256=sha256(observed.read_bytes()), readinessLeanVerdict=verdict["status"])
    hardware = comparison["gb300"]
    receipt = {"schemaVersion": 1, "kind": "gb300-decode-readiness-qualification", "slurmJobId": hardware["slurmJobId"],
               "planSha256": digest, "launchSha256": hardware["launchSha256"], "checkerSha256": comparison["checkerSha256"],
               "probeReceiptSha256": plan["probeReceiptSha256"], "mountedProbeSha256": expected_mounts,
               "servingLeanVerdict": comparison["leanVerdict"]["status"], "arms": arms}
    (output / "results.json").write_bytes(json_bytes(receipt))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "captures", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    result = check_wire(args.plan, args.captures, args.reference, args.output, args.checker.resolve(strict=True))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
