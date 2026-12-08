"""Audit two opposed, buffered decode-readiness phases on a single GB300 allocation."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess
from types import SimpleNamespace

from dynosim.capture import json_bytes, sha256
from .check_decode_ready_ledger import joined_samples
from .check_handoff_isolation import frontend_trace
from .check_split_budget_pair import fixed_arm_settings, read_outcomes, verify_reference
from .live_engine_codesign import ARMS, compare, load_plan, percentile


PHASES = ["forward", "reverse"]
ORDER = ["baseline", "engineOnly", "joint", "routerOnly"]
CORE = "b9e78ccd9e6879c408eb31c6f346671a496b88e4666cd55d9dfb97af40a1e38e"
REFERENCE = "9d6c6850e00f3df96a520240c4d980d917641988dd52f50ce166f5f4a06b97f1"


def digest(path: Path) -> str:
    return sha256(path.read_bytes())


def checked_setup(directory: Path, staging: Path, source: Path) -> tuple[dict, dict, dict]:
    phase_receipt = json.loads((directory / "phase-receipt.json").read_bytes())
    clock = phase_receipt["clockDomain"]
    if (phase_receipt["schemaVersion"] != 1 or phase_receipt["kind"] != "gb300-loaded-readiness-phases"
            or phase_receipt["sequence"] != PHASES or set(phase_receipt["phases"]) != set(PHASES)
            or not str(phase_receipt["slurmJobId"]).isdigit() or not phase_receipt["node"]
            or phase_receipt["gpuDevices"] != "0,1" or clock["clock"] != "CLOCK_MONOTONIC"
            or not all(clock.get(field) for field in ("bootId", "timeNamespace", "monotonicOffset"))):
        raise ValueError("expected two ordered phases on one named node and monotonic clock")
    manifest = staging / "inputs.sha256"
    if digest(manifest) != phase_receipt["inputsManifestSha256"]:
        raise ValueError("staged input manifest differs from the launch seal")
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = (staging / name.lstrip("*")).resolve()
        if not path.is_relative_to(staging.resolve()) or digest(path) != expected:
            raise ValueError(f"staged file differs from the manifest: {name}")

    probe_path = staging / "probe" / "probe-receipt.json"
    probe = json.loads(probe_path.read_bytes())
    mounted = probe["instrumentedSha256"]
    if (digest(probe_path) != phase_receipt["probeReceiptSha256"] or set(mounted) != {"async_llm.py", "scheduler.py"}
            or any(digest(probe_path.parent / name) != value for name, value in mounted.items())
            or digest(staging / "runner/experiments/vllm_kv_ready_probe.py") != probe["probeSha256"]):
        raise ValueError("staged probe or mounted modules differ from the probe receipt")
    expected_imports = {"receiptSha256": digest(probe_path), "moduleSha256": mounted, "probeSha256": probe["probeSha256"]}
    plans = {}
    settings = None
    last_end = 0
    for phase in PHASES:
        scope = directory / phase
        record = phase_receipt["phases"][phase]
        start, end = record["startMonotonicNs"], record["endMonotonicNs"]
        plan, plan_digest = load_plan(scope / "plan.json")
        plans[phase] = plan, plan_digest
        if (type(start) is not int or type(end) is not int or not last_end < start < end
                or plan_digest != record["planSha256"] or plan_digest != digest(staging / f"{phase}.json")
                or plan["armOrder"] != (ORDER if phase == "forward" else ORDER[::-1])
                or record["armOrder"] != plan["armOrder"] or plan["probeReceiptSha256"] != digest(probe_path)):
            raise ValueError(f"{phase} plan, chronology or probe differs from the launch seal")
        last_end = end

        arms = scope / "arms"
        allocation = json.loads((arms / "allocation.json").read_bytes())
        if (record["allocationSha256"] != digest(arms / "allocation.json")
                or record["launchSha256"] != digest(arms / "launch-receipt.json")
                or allocation["decodeReadinessProbe"] != expected_imports
                or allocation["slurmJobId"] != phase_receipt["slurmJobId"]
                or allocation["cudaVisibleDevices"] != phase_receipt["gpuDevices"]
                or allocation["usedGpuCount"] != 2 or allocation["allocatedGpuCount"] != 4):
            raise ValueError(f"{phase} allocation, runtime or probe identity changed")
        current = {key: value for key, value in allocation.items() if key not in ("order", "planSha256")}
        if settings is not None and current != settings:
            raise ValueError("allocation or runtime changed between phases")
        settings = current
        inventory = scope / "gpus.csv"
        inputs = scope / "input-sha256.txt"
        with inventory.open() as stream:
            gpus = list(csv.DictReader(stream, skipinitialspace=True))
        checksums = {Path(name).name: value for value, name in
                     (line.split(maxsplit=1) for line in inputs.read_text().splitlines())}
        uuids = [gpu["uuid"] for gpu in gpus]
        if (digest(inventory) != phase_receipt["gpuInventorySha256"] or digest(inputs) != phase_receipt["inputSha256"]
                or len(checksums) != 5 or any(checksums.get(name) != value for name, value in mounted.items())
                or len(set(uuids)) != 4 or len(uuids) != 4 or uuids != phase_receipt["gpuUuids"]
                or any("GB300" not in gpu["name"] or not gpu["driver_version"] for gpu in gpus)):
            raise ValueError(f"{phase} input hashes or physical GPU inventory changed")
    forward, reverse = (plans[name][0] for name in PHASES)
    if ({k: v for k, v in forward.items() if k != "armOrder"} !=
            {k: v for k, v in reverse.items() if k != "armOrder"} or any(forward.get(k) is not True for k in
            ("bufferDecodeReadiness", "captureDecodeReadiness", "captureTokenIds", "splitRoleBudgets"))
            or forward["nativeCoreSha256"] != CORE or forward["referenceCaptureSha256"] != REFERENCE
            or str(forward["sourceSlurmJobId"]) != "4082335" or len(forward["requests"]) != 720):
        raise ValueError("expected identical loaded role-budget plans with the native ITL runtime and verified split reference")
    verify_reference(forward, source)
    original, _ = load_plan(source / "plan.json")
    if any(forward[k] != original[k] for k in
           ("model", "windowUs", "concurrency", "gpuCount", "allocatedGpuCount", "ttftUs", "meanItlUs", "responseUs")):
        raise ValueError("loaded replay changed source load, model, GPU count or SLOs")
    if tuple(forward[k] for k in ("routerBaseline", "routerCandidate", "engineBaseline", "engineCandidate")) != (
            "vllm-prefill-token-budget:512", "vllm-prefill-token-budget:1024",
            "vllm-decode-token-budget:512", "vllm-decode-token-budget:1024"):
        raise ValueError("expected the four sealed 512/1024 role-budget combinations")
    return phase_receipt, plans, expected_imports


def check_arm(path: Path, files: dict, offers: dict, runtime: dict, rows: dict, warmup: int,
              bounds: tuple[int, int], output: Path, checker: Path, ttft_us: int) -> tuple[dict, int]:
    trace_path = path / "frontend-request"
    traces, trace_summary = frontend_trace(trace_path, offers)
    route = runtime["verifiedHandoffRoute"]
    if (files.get(trace_path.name) != trace_summary["sha256"] or traces.keys() != offers.keys()
            or any(any((trace.get("worker") or {}).get(role) != route[role]
                       for role in ("prefill_worker_id", "decode_worker_id")) for trace in traces.values())):
        raise ValueError("missing sealed frontend request or unexpected worker route")
    traces = {offer: traces[offer] for offer in offers}
    setup_ids = []
    for line in trace_path.read_bytes().splitlines():
        envelope = json.loads(line)
        event = envelope.get("event", envelope)
        request = event.get("request") or {}
        if event.get("event_type") == "request_end" and request.get("x_request_id") not in offers:
            if request.get("x_request_id") or not request.get("request_id"):
                raise ValueError("unexpected frontend context outside the scored cohort")
            setup_ids.append(request["request_id"])
    if (len(setup_ids) > warmup + 1 or len(setup_ids) != len(set(setup_ids))
            or set(setup_ids).intersection(trace["request_id"] for trace in traces.values())):
        raise ValueError("setup contexts are not uniquely attributable to the sentinel and warmups")

    sidecar = path / "decode-kv-ready.jsonl"
    manifest = path / "decode-kv-ready-receipt.json"
    raw = sidecar.read_bytes()
    raw_digest = sha256(raw)
    meta = json.loads(manifest.read_bytes())
    events = [json.loads(line) for line in raw.splitlines()]
    pid = meta["enginePid"]
    if (files.get(sidecar.name) != raw_digest or files.get(manifest.name) != digest(manifest)
            or meta["schemaVersion"] != 1 or meta["mode"] != "buffered" or type(pid) is not int or pid <= 0
            or type(meta["eventCount"]) is not int or meta["eventCount"] != len(events)
            or meta["traceSha256"] != raw_digest or not events):
        raise ValueError("buffer flush receipt does not match the sealed decode events")
    for event in events:
        if (event.get("event") not in ("kv_ready", "first_scheduled_after_ready", "kv_failed")
                or type(event.get("enginePid")) is not int or event["enginePid"] != pid
                or not isinstance(event.get("engineRequestId"), str) or not event["engineRequestId"]
                or not isinstance(event.get("dynamoRequestId"), str) or not event["dynamoRequestId"]
                or type(event.get("timeNs")) is not int or not bounds[0] < event["timeNs"] < bounds[1]):
            raise ValueError("unknown readiness event, overflow, wrong process, or out-of-phase event")
    samples, setup_count = joined_samples(sidecar, traces, set(setup_ids))
    setup_events = [event for event in events if event["dynamoRequestId"] in setup_ids]
    setup_attempts = {f"{pid}:{event['engineRequestId']}" for event in setup_events}
    if setup_attempts.intersection(row["engineAttemptId"] for row in samples):
        raise ValueError("the setup cohort reuses a scored engine attempt")

    workload = output / "readiness-workload.json"
    observed = output / "readiness-observations.json"
    output.mkdir(parents=True)
    workload.write_bytes(json_bytes({"schemaVersion": 1, "kind": "decode-readiness-workload", "offerIds": list(offers)}))
    observed.write_bytes(json_bytes({"schemaVersion": 1, "kind": "decode-readiness-observations", "samples": samples}))
    proc = subprocess.run([checker, "check-decode-readiness", workload, observed], capture_output=True, timeout=30)
    (output / "lean-verdict.json").write_bytes(proc.stdout)
    verdict = json.loads(proc.stdout)
    if proc.returncode or verdict.get("status") != "accepted" or verdict["details"]["offers"] != len(offers):
        raise ValueError(f"Lean rejected the loaded readiness ledger: {verdict.get('reason')}")
    waits = verdict["details"]["waitsNs"]
    handoffs, dispatch_ttft = [], []
    missed, irreducible = 0, 0
    for offer, wait in zip(offers, waits, strict=True):
        span = traces[offer].get("kv_transfer_estimated_latency_ms")
        row = rows[offer]
        ttft = row["firstTokenUs"] - row["arrivalUs"]
        dispatched = (ttft - row["dispatchDelayUs"]) * 1000
        if type(span) not in (int, float) or not isfinite(span) or span * 1e6 < wait or dispatched + 1000 < wait:
            raise ValueError(f"{offer} ready wait exceeds its router handoff or client interval")
        handoffs.append(span)
        dispatch_ttft.append(dispatched)
        missed += ttft > ttft_us
        irreducible += (ttft - ttft_us) * 1000 > wait
    end = max(event["timeNs"] for event in events)
    return {"readinessLeanVerdict": verdict["status"], "readinessSha256": digest(observed),
            "rawReadinessSha256": raw_digest, "flushReceiptSha256": digest(manifest), "enginePid": pid,
            "joinedReadyToSchedule": len(waits), "setupFrontendContexts": len(setup_ids),
            "setupContextsWithEvents": setup_count, "setupFailedEvents": sum(event["event"] == "kv_failed" for event in setup_events),
            "firstEventNs": min(event["timeNs"] for event in events), "lastEventNs": end,
            "readyToScheduleMedianMs": median(waits) / 1e6, "readyToScheduleP95Ms": percentile(waits, .95),
            "routerHandoffMedianMs": median(handoffs), "dispatchToFirstTokenP95Ms": percentile(dispatch_ttft, .95),
            "ttftMisses": missed, "ttftMissesExceedingObservedReadyWait": irreducible}, end


def check_loaded(directory: Path, staging: Path, source: Path, output: Path, checker: Path) -> dict:
    phase_receipt, plans, imports = checked_setup(directory, staging, source)
    receipt = {"schemaVersion": 1, "kind": "gb300-loaded-decode-readiness",
               "phaseReceiptSha256": digest(directory / "phase-receipt.json"),
               "slurmJobId": phase_receipt["slurmJobId"], "node": phase_receipt["node"],
               "checkerSha256": digest(checker), "probe": imports, "referenceCaptureSha256": REFERENCE,
               "nativeCoreSha256": CORE, "offersPerArm": 720, "readinessQualified": True, "phases": {}}
    fixed = None
    for phase in PHASES:
        plan, plan_digest = plans[phase]
        phase_seal = phase_receipt["phases"][phase]
        scope = directory / phase / "arms"
        launch_path = scope / "launch-receipt.json"
        launched = json.loads(launch_path.read_bytes())
        phase_out = output / phase
        args = SimpleNamespace(captures=[scope / arm / "capture.json" for arm in ARMS],
                               output=phase_out / "serving", checker=checker)
        compared = compare(args, plan, plan_digest, launch_path)
        (phase_out / "serving/results.json").write_bytes(json_bytes(compared))
        if not compared["qualityReferenceComplete"]:
            raise ValueError("all scored offers require historical split output references")
        offers = {row["id"]: row for row in plan["requests"]}
        previous_end = phase_seal["startMonotonicNs"]
        arms = {}
        first_token_ns = {}
        for arm in plan["armOrder"]:
            path = scope / arm
            score = compared["arms"][arm]
            realized = compared["gb300"]["arms"][arm]
            runtime = json.loads((path / "runtime.json").read_bytes())
            settings = fixed_arm_settings(path / "runtime.json")
            if fixed is not None and settings != fixed:
                raise ValueError("fixed frontend/worker settings, KV capacity, or warmup changed across eight launches")
            fixed = settings
            rows = {row["id"]: row for row in read_outcomes(path / "capture.json")}
            stats = {k: score[k] for k in ("completed", "qualified", "qualityMismatches", "ttftMs", "meanItlMs",
                                           "dispatchDelayMs", "qualityValidatedGoodputPerGpuSecond")}
            decode = next(worker for worker in realized["handoffCounters"] if worker["role"] == "decode")
            queue_count = decode.get("queueObservations", 0)
            stats.update(budgets=realized["roleBudgets"], captureSha256=compared["captureSha256"][arm],
                         nixlTransfers=decode["transfers"], nixlFailedTransfers=decode.get("failedTransfers"),
                         decodeQueueMeanMs=decode["queueSeconds"] * 1000 / queue_count if queue_count else None,
                         decodeIterations=decode.get("engineIterations"), decodeIterationsLe16=decode.get("iterationsLe16"))
            try:
                if rows.keys() != offers.keys() or score["completed"] != len(offers) or score["qualityMismatches"]:
                    raise ValueError("the full scored cohort did not complete with exact split-reference output")
                readiness, previous_end = check_arm(path, launched["arms"][arm]["files"], offers, runtime, rows,
                                                   settings["warmupRequests"], (previous_end, phase_seal["endMonotonicNs"]),
                                                   phase_out / arm, checker, plan["ttftUs"])
                stats.update(readinessQualified=True, **readiness)
                if arm in ("baseline", "routerOnly"):
                    first_token_ns[arm] = {name: (row["firstTokenUs"] - row["arrivalUs"]) * 1000
                                           for name, row in rows.items()}
            except (ValueError, KeyError, FileNotFoundError) as error:
                stats.update(readinessQualified=False, readinessFailure=str(error))
                receipt["readinessQualified"] = False
            arms[arm] = stats
        counts = {arm: stats["qualified"] for arm, stats in arms.items()}
        receipt["phases"][phase] = {
            "planSha256": plan_digest, "launchSha256": compared["gb300"]["launchSha256"],
            "servingLeanVerdict": compared["leanVerdict"]["status"], "order": plan["armOrder"], "arms": arms,
            "decodeQualifiedGainAtPrefill512": counts["engineOnly"] - counts["baseline"],
            "decodeQualifiedGainAtPrefill1024": counts["joint"] - counts["routerOnly"],
            "prefillQualifiedGainAtDecode512": counts["routerOnly"] - counts["baseline"],
            "prefillQualifiedGainAtDecode1024": counts["joint"] - counts["engineOnly"],
        }
        if first_token_ns.keys() == {"baseline", "routerOnly"}:
            threshold_ns = plan["ttftUs"] * 1000
            ready = json.loads((phase_out / "baseline" / "lean-verdict.json").read_bytes())["details"]["waitsNs"]
            rescued, exceeds_wait = 0, 0
            for offer, wait in zip(offers, ready, strict=True):
                before, after = (first_token_ns[arm][offer] for arm in ("baseline", "routerOnly"))
                if after <= threshold_ns < before:
                    rescued += 1
                    exceeds_wait += before > threshold_ns + wait
            receipt["phases"][phase]["prefillTtftCrossingsAtDecode512"] = {
                "baselineMissToCandidatePass": rescued,
                "baselineMissExceededObservedReadyWait": exceeds_wait,
            }
    receipt["fixedKvBlocksByRole"] = fixed["kvBlocksByRole"]
    (output / "results.json").write_bytes(json_bytes(receipt))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "staging", "source", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    receipt = check_loaded(args.directory, args.staging, args.source, args.output, args.checker.resolve(strict=True))
    print(json.dumps({"readinessQualified": receipt["readinessQualified"], "results": str(args.output / "results.json")}))
    if not receipt["readinessQualified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
