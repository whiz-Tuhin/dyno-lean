"""Check scored GB300 prefill crossover and per-attempt handoff measurements."""

import argparse
from collections import defaultdict
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess
from types import SimpleNamespace

from dynosim.capture import json_bytes, sha256
from .check_handoff_isolation import frontend_trace
from .check_split_budget_pair import fixed_arm_settings, read_outcomes, verify_reference
from .live_engine_codesign import ARMS, PROBE_ON_ARMS, compare, load_plan, percentile
from .prepare_prefill_probe_crossover import FORWARD_ORDER, RUNTIME_INPUTS


PHASES = ("forward", "reverse")
BLOCK_ORDER = ("forward/on", "forward/off", "reverse/off", "reverse/on")
STAGES = ("decode_enqueue", "async_kv_wait_started", "kv_ready", "first_scheduled_after_ready")
SEGMENTS = ("enqueueToAsyncWait", "asyncWaitToReady", "readyToFirstScheduled")


def seal(path: Path) -> str:
    return sha256(path.read_bytes())


def join_handoff(path: Path, paths: dict, files: dict, offers: dict, setup_ids: set,
                 bounds: tuple[int, int]) -> tuple[list[list[dict]], int, int, str, str]:
    raw = path.read_bytes()
    receipt_path = path.with_name(f"{path.stem}-receipt.json")
    raw_hash = sha256(raw)
    receipt_hash = seal(receipt_path)
    receipt = json.loads(receipt_path.read_bytes())
    events = [json.loads(line) for line in raw.splitlines()]
    pid = receipt.get("enginePid")
    if (files.get(path.name) != raw_hash or files.get(receipt_path.name) != receipt_hash
            or receipt.get("schemaVersion") != 1 or receipt.get("mode") != "buffered"
            or type(pid) is not int or pid <= 0 or receipt.get("traceSha256") != raw_hash
            or receipt.get("eventCount") != len(events) or not events
            or type(receipt.get("invalidAttemptTransitions")) is not int
            or receipt["invalidAttemptTransitions"] != 0):
        raise ValueError("the buffered handoff receipt is incomplete or has invalid transitions")
    if len(paths) != len(offers) or not all(paths) or set(paths).intersection(setup_ids):
        raise ValueError("scored offers and setup must have distinct Dynamo request IDs")
    chains = defaultdict(list)
    for event in events:
        context = event.get("dynamoRequestId")
        attempt = event.get("engineRequestId")
        time_ns = event.get("timeNs")
        if (not isinstance(context, str) or context not in paths and context not in setup_ids
                or not isinstance(attempt, str) or not attempt or event.get("enginePid") != pid
                or type(time_ns) is not int or not bounds[0] < time_ns < bounds[1]):
            raise ValueError("the sidecar has an unknown request, overflow, wrong process, or out-of-arm event")
        chains[attempt].append(event)
    scored = {}
    for attempt, chain in chains.items():
        context = chain[0]["dynamoRequestId"]
        times = [event["timeNs"] for event in chain]
        if any(event["dynamoRequestId"] != context for event in chain) or times != sorted(times):
            raise ValueError("the engine attempt changed request ID or its timestamps ran backward")
        pattern = tuple(event.get("event") for event in chain)
        if context in setup_ids:
            if pattern not in (STAGES, (*STAGES[:2], "kv_failed"),
                               (STAGES[0], "first_scheduled_without_async_kv")):
                raise ValueError("the setup attempt has an unrecognized handoff path")
            continue
        offer = paths[context]
        if offer in scored or pattern != STAGES:
            raise ValueError(f"{offer} has a retry, failed, direct, or incomplete decode handoff")
        scored[offer] = (f"{pid}:{attempt}", times)
    if scored.keys() != offers.keys():
        raise ValueError("a scored offer is missing its complete asynchronous handoff")

    observations = [
        [{"offerId": offer, "engineAttemptId": scored[offer][0], "readyNs": scored[offer][1][i],
          "firstScheduledNs": scored[offer][1][i + 1]} for offer in offers]
        for i in range(len(SEGMENTS))
    ]
    return observations, min(event["timeNs"] for event in events), max(event["timeNs"] for event in events), raw_hash, receipt_hash


def check_handoff(path: Path, files: dict, offers: dict, config: dict, rows: dict, bounds: tuple[int, int],
                  output: Path, checker: Path) -> dict:
    trace_path = path / "frontend-request"
    traces, trace_summary = frontend_trace(trace_path, offers)
    route = config["verifiedHandoffRoute"]
    if (trace_summary.get("sha256") != files.get(trace_path.name) or traces.keys() != offers.keys()
            or any(any((trace.get("worker") or {}).get(role) != route[role] for role in route)
                   for trace in traces.values())):
        raise ValueError("the scored frontend traces do not match the observed prefill and decode pair")
    setup_ids = set()
    for line in trace_path.read_bytes().splitlines():
        envelope = json.loads(line)
        event = envelope.get("event", envelope)
        row = event.get("request") or {}
        if event.get("event_type") == "request_end" and row.get("x_request_id") not in offers:
            context = row.get("request_id")
            if row.get("x_request_id") or not context or context in setup_ids:
                raise ValueError("unexpected frontend request outside the scored cohort")
            setup_ids.add(context)
    if len(setup_ids) > config["warmupRequests"] + 1:
        raise ValueError("the frontend traces contain more setup requests than the launch")
    contexts = {trace["request_id"]: offer for offer, trace in traces.items()}
    samples, first, last, raw_hash, receipt_hash = join_handoff(
        path / "decode-kv-ready.jsonl", contexts, files, offers, setup_ids, bounds,
    )
    output.mkdir(parents=True)
    workload = output / "workload.json"
    workload.write_bytes(json_bytes({"schemaVersion": 1, "kind": "decode-readiness-workload", "offerIds": list(offers)}))
    timing, ledgers = {}, []
    for name, observed in zip(SEGMENTS, samples, strict=True):
        observations = output / f"{name}.json"
        observations.write_bytes(json_bytes({
            "schemaVersion": 1, "kind": "decode-readiness-observations", "samples": observed,
        }))
        proc = subprocess.run([checker, "check-decode-readiness", workload, observations],
                              capture_output=True, timeout=30)
        (output / f"{name}-lean.json").write_bytes(proc.stdout)
        verdict = json.loads(proc.stdout)
        if proc.returncode or verdict.get("status") != "accepted" or verdict["details"]["offers"] != len(offers):
            raise ValueError(f"Lean did not accept {name} for every scored offer")
        waits = verdict["details"]["waitsNs"]
        ledgers.append(waits)
        timing[name] = {"medianMs": median(waits) / 1e6, "p95Ms": percentile(waits, .95),
                        "observationsSha256": seal(observations), "verdict": verdict["status"]}
    handoff_ms, residual_ms = [], []
    for name, phases in zip(offers, zip(*ledgers, strict=True), strict=True):
        row = rows[name]
        client_ns = (row["firstTokenUs"] - row["arrivalUs"] - row["dispatchDelayUs"]) * 1000
        router_ms = traces[name].get("kv_transfer_estimated_latency_ms")
        # Compare the durations without subtracting raw timestamps across process clocks.
        if (type(router_ms) not in (int, float) or not isfinite(router_ms)
                or router_ms * 1e6 < phases[-1] or client_ns + 1000 < sum(phases)):
            raise ValueError(f"{name} has an engine duration outside the observed handoff or client boundary")
        handoff_ms.append(router_ms)
        residual_ms.append((client_ns - sum(phases)) / 1e6)
    return {"joinedOffers": len(offers), "firstEventNs": first, "lastEventNs": last,
            "rawSha256": raw_hash, "drainReceiptSha256": receipt_hash, "segments": timing,
            "routerHandoffMedianMs": median(handoff_ms),
            "clientTtftOutsideRecordedEnginePhasesMedianMs": median(residual_ms)}


def verify_blocks(root: Path, staging: Path, source: Path) -> tuple[dict, dict]:
    outer_path = root / "crossover-receipt.json"
    outer = json.loads(outer_path.read_bytes())
    if (outer.get("schemaVersion") != 1 or outer.get("kind") != "gb300-prefill-probe-crossover"
            or not str(outer.get("slurmJobId", "")).isascii() or not str(outer["slurmJobId"]).isdigit()
            or not outer["node"] or outer["gpuDevices"] != "0,1"
            or tuple(outer["sequence"]) != BLOCK_ORDER or outer["blocks"].keys() != set(BLOCK_ORDER)
            or outer["clockDomain"].get("clock") != "CLOCK_MONOTONIC"
            or not all(outer["clockDomain"].get(key) for key in ("bootId", "timeNamespace", "monotonicOffset"))):
        raise ValueError("expected an ordered crossover on one named GB300 node and monotonic clock")
    for name, key in (("inputs.sha256", "inputsManifestSha256"), ("input-sha256.txt", "inputSha256"),
                      ("gpus.csv", "gpuInventorySha256"), ("probe-receipt.json", "probeReceiptSha256")):
        if seal(root / name) != outer[key]:
            raise ValueError(f"the crossover receipt does not match {name}")
    manifest = staging / "inputs.sha256"
    if seal(manifest) != outer["inputsManifestSha256"]:
        raise ValueError("the original staged input manifest differs from the Slurm receipt")
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        item = (staging / name.lstrip("*")).resolve()
        if not item.is_relative_to(staging.resolve()) or seal(item) != expected:
            raise ValueError(f"staged input failed verification: {name}")
    probe_path = staging / "probe" / "probe-receipt.json"
    probe = json.loads(probe_path.read_bytes())
    if (seal(probe_path) != outer["probeReceiptSha256"]
            or seal(staging / "runner/experiments/vllm_kv_ready_probe.py") != probe["probeSha256"]):
        raise ValueError("the staged probe source differs from the experiment seal")
    with (root / "gpus.csv").open() as inventory:
        devices = list(csv.DictReader(inventory, skipinitialspace=True))
    uuids = [row["uuid"] for row in devices]
    if (len(set(uuids)) != len(uuids) or len(uuids) != 4 or uuids != outer["gpuUuids"]
            or any("GB300" not in row["name"] or not row["driver_version"] for row in devices)):
        raise ValueError("the job did not report four unique GB300 GPUs")
    runtime = dict(zip(RUNTIME_INPUTS, (line.split()[0] for line in (root / "input-sha256.txt").read_text().splitlines()),
                       strict=True))
    plans, last_end, fixed_allocation = {}, 0, None
    for block in BLOCK_ORDER:
        phase, mode = block.split("/")
        enabled = mode == "on"
        scope = root / block
        record = outer["blocks"][block]
        plan, digest = load_plan(scope / "plan.json")
        plans[phase] = plan, digest
        order = FORWARD_ORDER if phase == "forward" else FORWARD_ORDER[::-1]
        subset = [arm for arm in order if (arm in PROBE_ON_ARMS) == enabled]
        imports_path = scope / "engine-imports.json"
        imports = json.loads(imports_path.read_bytes())
        launch = scope / "arms" / "launch-receipt.json"
        allocation_path = scope / "arms" / "allocation.json"
        allocation = json.loads(allocation_path.read_bytes())
        start, end = record["startMonotonicNs"], record["endMonotonicNs"]
        if (not plan.get("prefillReadinessCrossover") or digest != record["planSha256"]
                or digest != seal(staging / f"{phase}.json") or plan["armOrder"] != order
                or record["armOrder"] != subset or allocation["order"] != subset
                or not last_end < start < end or imports["startMonotonicNs"] != start or imports["endMonotonicNs"] != end
                or plan["probeReceiptSha256"] != outer["probeReceiptSha256"] or plan["runtimeInputSha256"] != runtime
                or seal(imports_path) != record["engineImportsSha256"] or seal(launch) != record["launchSha256"]
                or seal(allocation_path) != record["allocationSha256"]
                or seal(scope / "gpus.csv") != outer["gpuInventorySha256"]
                or imports["node"] != outer["node"] or imports["slurmJobId"] != outer["slurmJobId"]
                or imports["clockDomain"] != outer["clockDomain"]):
            raise ValueError(f"{block} changed its inputs, physical placement, chronology, or order")
        last_end = end
        modules = probe["instrumentedSha256" if enabled else "sourceSha256"]
        environment = ["DYNO_LEAN_GB300_PROBE_RECEIPT"] if enabled else []
        module_sha = probe["probeSha256"] if enabled else None
        if (imports.get("schemaVersion") != 1 or imports["mode"] != mode or imports["probeImported"] is not enabled
                or imports["moduleSha256"] != modules or imports["probeModuleSha256"] != module_sha
                or imports["probeEnvironment"] != environment
                or set(imports["modulePaths"]) != modules.keys()):
            raise ValueError(f"{block} did not import the verified stock or patched vLLM modules")
        expected_probe = {"receiptSha256": outer["probeReceiptSha256"], "moduleSha256": modules,
                          "probeSha256": module_sha} if enabled else None
        if (allocation["slurmJobId"] != outer["slurmJobId"] or allocation["cudaVisibleDevices"] != outer["gpuDevices"]
                or allocation["coreSha256"] != plan["nativeCoreSha256"] or allocation["planSha256"] != digest
                or allocation["modelConfigSha256"] != outer["modelConfigSha256"]
                or allocation["modelConfigSha256"] != plan["modelConfigSha256"] or allocation["vllm"] != "0.34.0"
                or allocation["usedGpuCount"] != 2 or allocation["allocatedGpuCount"] != 4
                or allocation.get("decodeReadinessProbe") != expected_probe):
            raise ValueError(f"{block} runtime readback differs from the sealed allocation")
        common = {key: value for key, value in allocation.items()
                  if key not in ("order", "planSha256", "decodeReadinessProbe")}
        if fixed_allocation and common != fixed_allocation:
            raise ValueError("physical runtime settings changed between blocks")
        fixed_allocation = common
    forward, reverse = (plans[phase][0] for phase in PHASES)
    original, _ = load_plan(source / "plan.json")
    if ({key: value for key, value in forward.items() if key != "armOrder"}
            != {key: value for key, value in reverse.items() if key != "armOrder"}
            or len(forward["requests"]) != 720
            or any(forward[key] != original[key] for key in (
                "windowUs", "ttftUs", "meanItlUs", "responseUs", "concurrency", "model", "gpuCount", "allocatedGpuCount",
            ))):
        raise ValueError("the replay changed the original model, SLOs, or offered load")
    verify_reference(forward, source)
    return outer, plans


def difference(before: dict, after: dict) -> dict:
    result = {"qualifiedDelta": after["qualified"] - before["qualified"]}
    for key, field in (("ttftP95DeltaMs", "ttftMs"), ("meanItlP95DeltaMs", "meanItlMs")):
        earlier, later = before[field]["p95"], after[field]["p95"]
        result[key] = later - earlier if earlier is not None and later is not None else None
    return result


def check_crossover(root: Path, staging: Path, source: Path, output: Path, checker: Path) -> dict:
    outer, plans = verify_blocks(root, staging, source)
    receipt = {"schemaVersion": 1, "kind": "gb300-prefill-probe-crossover",
               "slurmJobId": outer["slurmJobId"], "node": outer["node"], "offersPerArm": 720,
               "crossoverReceiptSha256": seal(root / "crossover-receipt.json"), "checkerSha256": seal(checker),
               "readinessQualified": True, "phases": {}}
    fixed = None
    for phase in PHASES:
        plan, digest = plans[phase]
        offers = {row["id"]: row for row in plan["requests"]}
        blocks = [name for name in BLOCK_ORDER if name.startswith(f"{phase}/")]
        launches = [(root / name / "arms/launch-receipt.json", outer["blocks"][name]["armOrder"]) for name in blocks]
        capture_paths = [path.parent / arm / "capture.json" for path, order in launches for arm in order]
        args = SimpleNamespace(captures=capture_paths, output=output / phase / "serving", checker=checker)
        served = compare(args, plan, digest, crossover_blocks=launches)
        (args.output / "results.json").write_bytes(json_bytes(served))
        if not served["qualityReferenceComplete"]:
            raise ValueError("the sealed workload must specify the exact output for every offer")
        arms = {}
        for block, (launch, order) in zip(blocks, launches, strict=True):
            record = outer["blocks"][block]
            lower = record["startMonotonicNs"]
            manifest = json.loads(launch.read_bytes())
            for arm in order:
                path = launch.parent / arm
                config = json.loads((path / "runtime.json").read_bytes())
                settings = fixed_arm_settings(path / "runtime.json")
                if fixed and settings != fixed:
                    raise ValueError("a crossover setting changed KV capacity, worker configuration, or warmup")
                fixed = settings
                score = served["arms"][arm]
                stats = {key: score[key] for key in ("completed", "qualified", "qualityMismatches", "ttftMs", "meanItlMs",
                                                       "dispatchDelayMs", "qualityValidatedGoodputPerGpuSecond")}
                runtime = served["gb300"]["arms"][arm]
                stats.update(budgets=runtime["roleBudgets"], probeEnabled=runtime["readinessProbeEnabled"])
                arms[arm] = stats
                rows = {row["id"]: row for row in read_outcomes(path / "capture.json")}
                if arm in PROBE_ON_ARMS:
                    try:
                        if stats["completed"] != len(offers) or stats["qualityMismatches"] or rows.keys() != offers.keys():
                            raise ValueError("the full scored cohort did not complete with exact outputs")
                        checked = check_handoff(path, manifest["arms"][arm]["files"], offers, config, rows,
                                                (lower, record["endMonotonicNs"]), output / phase / arm, checker)
                        lower = checked["lastEventNs"]
                        stats["handoff"] = checked
                    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                        stats["handoffFailure"] = str(error)
                        receipt["readinessQualified"] = False
                elif (path / "decode-kv-ready.jsonl").exists() or (path / "decode-kv-ready-receipt.json").exists():
                    raise ValueError("the stock control produced an instrumented sidecar")
        receipt["phases"][phase] = {
            "planSha256": digest, "blockLaunchSha256": served["gb300"]["blockLaunchSha256"],
            "servingLeanVerdict": served["leanVerdict"]["status"], "arms": arms, "order": plan["armOrder"],
            "prefillProbeOff": difference(arms["baseline"], arms["routerOnly"]),
            "prefillProbeOn": difference(arms["engineOnly"], arms["joint"]),
            "probeEffectAtPrefill512": difference(arms["baseline"], arms["engineOnly"]),
            "probeEffectAtPrefill1024": difference(arms["routerOnly"], arms["joint"]),
        }
    forward, reverse = (receipt["phases"][phase] for phase in PHASES)
    receipt["adjacentStockBaseline"] = difference(forward["arms"]["baseline"], reverse["arms"]["baseline"])
    receipt["fixedKvBlocksByRole"] = fixed["kvBlocksByRole"]
    (output / "results.json").write_bytes(json_bytes(receipt))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "staging", "source", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    receipt = check_crossover(args.directory, args.staging, args.source, args.output, args.checker.resolve(strict=True))
    print(json.dumps({key: receipt[key] for key in ("slurmJobId", "readinessQualified")}))
    if not receipt["readinessQualified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
