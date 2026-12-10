"""Runtime and evidence hooks for the matched SGLang decode graph experiment."""

import csv
import errno
import json
import os
from pathlib import Path
import re
from time import monotonic, sleep

from dynosim.capture import json_bytes, sha256
from . import sglang_decode_graph as graph


KV_TOKENS = 892_064
KV_BLOCKS = KV_TOKENS // 16
WINDOW_US = 10_500_000
FACTORS = ("routerBaseline", "routerCandidate", "engineBaseline", "engineCandidate")
CALIBRATION = ["baseline", "routerOnly"]
ORDERS = {"abba": ["baseline", "engineOnly", "joint", "routerOnly"],
          "baab": ["joint", "routerOnly", "baseline", "engineOnly"]}
PAIRS = (("baseline", "engineOnly"), ("routerOnly", "joint"))
SCHEDULER = re.compile(r"max_total_num_tokens=(\d+), chunked_prefill_size=(\d+), max_prefill_tokens=(\d+)")
CAPACITY = (KV_TOKENS, 512, 512)
TRIAL_FILES = {"plan.json", "inputs.sha256", "input-sha256.txt", "gpus.csv", "arms/allocation.json",
               "arms/launch-receipt.json", "arms/calibration/allocation.json", "arms/calibration/launch-receipt.json"}
TAILS = ("ttftMs", "meanItlMs", "responseMs", "dispatchDelayMs")


def candidate(arm: str) -> bool:
    return arm in ("engineOnly", "joint")


def engine_factor(arm: str) -> str:
    mode = "full" if candidate(arm) else "disabled"
    return f"sglang-prefill-chunk:512/max-prefill-tokens:512/decode-cuda-graph:{mode}/kv-tokens:{KV_TOKENS}"


def validate_plan(plan: dict) -> None:
    from .live_engine_codesign import SHA256

    if (plan.get("sglangDecodeGraph") is not True or plan.get("sglangKvPoolTokens") != KV_TOKENS
            or plan.get("referenceEngineVersion") != "0.5.19" or plan.get("referenceSlurmJobId") != "4081486"
            or plan.get("captureTokenIds") is not True or not SHA256.fullmatch(plan.get("sglangRunnerSha256", ""))
            or plan.get("armOrder") not in ORDERS.values() or plan.get("calibrationOrder") != CALIBRATION
            or (plan["gpuCount"], plan["allocatedGpuCount"], plan["windowUs"]) != (2, 4, WINDOW_US)
            or len(plan["requests"]) != 720 or any("expectedTokenSha256" not in row for row in plan["requests"])
            or tuple(plan[key] for key in FACTORS)
               != ("prefill-queue:off", "prefill-queue:off", engine_factor("baseline"), engine_factor("engineOnly"))):
        raise ValueError("expected the sealed 720-offer SGLang decode-only comparison")


def start_observer(arm_output: Path, rank: int, env: dict) -> tuple[Path, Path]:
    rank_output = arm_output / f"graph-rank-{rank}"
    rank_output.mkdir()
    fifo = rank_output / "observe.fifo"
    os.mkfifo(fifo, 0o600)
    env.update({graph.FIFO_ENV: str(fifo), graph.OUTPUT_ENV: str(rank_output)})
    return fifo, rank_output


def flush_observers(observers: list, name: str, children: tuple) -> list[str]:
    paths = []
    for fifo, output in observers:
        deadline = monotonic() + 10
        receipt = output / name
        while True:
            try:
                descriptor = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                break
            except OSError as error:
                if error.errno != errno.ENXIO or monotonic() >= deadline or any(child.poll() is not None for child in children):
                    raise RuntimeError(f"SGLang worker did not arm {fifo}") from error
                sleep(0.02)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(b"F")
        while not receipt.is_file():
            if monotonic() >= deadline or any(child.poll() is not None for child in children):
                raise RuntimeError(f"SGLang worker did not snapshot {receipt}")
            sleep(0.02)
        paths.append(f"{output.name}/{name}")
        if name == graph.AFTER:
            fifo.unlink()
    return paths


def worker_capacity(log: Path, kv_tokens: int = KV_TOKENS) -> None:
    observed = {tuple(map(int, match.groups())) for line in log.read_text(errors="replace").splitlines()
                if "scheduler.init_model_worker" in line and (match := SCHEDULER.search(line))}
    if observed != {(kv_tokens, *CAPACITY[1:])}:
        raise ValueError(f"SGLang worker logged different KV or chunk settings: {observed}")


def readback(captures: Path, staging: Path, output: Path, checker: Path, job_id: str, sequence: str, *,
             validate=validate_plan, check_worker=graph.check_arguments, read_counters=graph.observed_delta,
             require_holdout_inputs: bool = False) -> dict:
    """Recheck one order and its eager A/A, using the existing Lean codesign checker."""
    from .live_engine_codesign import gb300_receipt, metrics, offer_fields, require_factors

    plan_raw = (staging / "plan.json").read_bytes()
    plan = json.loads(plan_raw)
    validate(plan)
    kv_tokens = plan["sglangKvPoolTokens"]
    window_us = plan["windowUs"]
    plan_digest = sha256(plan_raw)
    if (sequence not in ORDERS or plan["armOrder"] != ORDERS[sequence]
            or (captures / "plan.json").read_bytes() != plan_raw
            or (captures / "inputs.sha256").read_bytes() != (staging / "inputs.sha256").read_bytes()):
        raise ValueError("SGLang capture was not launched from the sealed plan and packet")
    trial = [line.split(maxsplit=1) for line in (captures / "trial.sha256").read_text().splitlines()]
    trial_files = TRIAL_FILES | {"model-inputs.sha256"} if require_holdout_inputs else TRIAL_FILES
    if (len(trial) != len(trial_files) or {name for _, name in trial} != trial_files
            or any(sha256((captures / name).read_bytes()) != checksum for checksum, name in trial)):
        raise ValueError("SGLang capture failed the whole-job digest manifest")
    if require_holdout_inputs and ((captures / "model-inputs.sha256").read_bytes()
                                   != (staging / "model-inputs.sha256").read_bytes()):
        raise ValueError("SGLang changed checkpoint inputs relative to the qualified reference")
    expected_runtime = (staging / "runtime-inputs.sha256").read_bytes().splitlines()
    actual_runtime = (captures / "input-sha256.txt").read_bytes().splitlines()
    if (len(expected_runtime) != 3 or len(actual_runtime) != 4 or actual_runtime[:3] != expected_runtime
            or actual_runtime[3].split()[0].decode() != plan["sglangRunnerSha256"]):
        raise ValueError("SGLang image, Dynamo wheels or mounted graph observer differ")
    with (captures / "gpus.csv").open() as stream:
        cards = list(csv.DictReader(stream, skipinitialspace=True))
    if len(cards) != 4 or len({row["uuid"] for row in cards if "GB300" in row["name"]}) != 4:
        raise ValueError("SGLang smoke did not get one whole four-GPU GB300 node")

    def phase(scope: Path, order: list[str], calibration: bool) -> dict:
        from subprocess import run

        launch_path = scope / "launch-receipt.json"
        launch = json.loads(launch_path.read_bytes())
        allocation = json.loads((scope / "allocation.json").read_bytes())
        details = {}
        observations = {}
        digests = {}
        for arm in order:
            directory = scope / arm
            sealed = launch["arms"][arm]["files"]
            for rank in range(2):
                for name in (f"worker-{rank}.log", f"graph-rank-{rank}/{graph.BEFORE}", f"graph-rank-{rank}/{graph.AFTER}"):
                    if sha256((directory / name).read_bytes()) != sealed.get(name):
                        raise ValueError(f"SGLang {arm} did not seal {name}")
            runtime = json.loads((directory / "runtime.json").read_bytes())
            check_worker(runtime["workerArgv"], candidate(arm), kv_pool_tokens=kv_tokens)
            require_factors(plan, arm, runtime["router"], runtime["engine"])
            if (runtime["prefillQueueFraction"] is not None or runtime["reportedKvBlocks"] != [kv_tokens // 16] * 2
                    or runtime["advertisedBatchTokens"] != 512 or runtime["ranksPerWorker"] != 1
                    or runtime["warmupRequests"] != 8):
                raise ValueError(f"SGLang {arm} changed fixed engine geometry or queueing")
            for rank in range(2):
                worker_capacity(directory / f"worker-{rank}.log", kv_tokens)
            counters = [read_counters(directory / f"graph-rank-{rank}", candidate(arm)) for rank in range(2)]
            raw = (directory / "capture.json").read_bytes()
            capture = json.loads(raw)
            require_factors(plan, arm, capture["router"], capture["engine"])
            if (capture["planSha256"] != plan_digest or capture["arm"] != arm or capture["captureElapsedUs"] < window_us
                    or capture["kind"] != "codesign-http-capture" or capture["schemaVersion"] != 1):
                raise ValueError("SGLang arm did not collect the complete sealed window")
            strata = {}
            for offer, row in zip(plan["requests"], capture["outcomes"], strict=True):
                if any(row[key] != value for key, value in offer_fields(offer).items()):
                    raise ValueError("SGLang capture changed a scheduled offer")
                if row["status"] == "completed" and sha256(json_bytes(row["tokenIds"])) != row["tokenSha256"]:
                    raise ValueError("SGLang capture token digest disagrees with its token IDs")
                if require_holdout_inputs:
                    if row["requestBodySha256"] != offer["requestBodySha256"]:
                        raise ValueError("SGLang changed a sealed holdout request body")
                    label = (offer["stratum"], len(offer["prompt"]), offer["outputTokens"])
                    strata.setdefault(label, []).append((offer, row))
            details[arm] = {**metrics(capture["outcomes"]), "graphBatchesByWorker": counters}
            if require_holdout_inputs:
                details[arm]["strata"] = holdout_strata(plan, strata, metrics)
            observations[arm] = {key: capture[key] for key in ("router", "engine", "outcomes")}
            digests[arm] = sha256(raw)
        hardware = gb300_receipt(launch_path, plan_digest, digests, order)
        if (hardware["slurmJobId"] != job_id or hardware["backend"] != "sglang"
                or hardware["engineVersion"] != "0.5.19" or hardware["coreSha256"] != plan["nativeCoreSha256"]
                or allocation["modelConfigSha256"] != plan["modelConfigSha256"]
                or allocation["usedGpuCount"] != 2 or allocation["allocatedGpuCount"] != 4
                or allocation["cudaVisibleDevices"] != "0,1"
                or allocation.get("sglangRunnerSha256") != plan["sglangRunnerSha256"]):
            raise ValueError("actual SGLang allocation did not match immutable runtime and model")
        workload = {key: plan[key] for key in (*FACTORS, "windowUs", "ttftUs", "meanItlUs", "responseUs")}
        workload.update(schemaVersion=1, gpuCount=4, kind=f"engine-{'calibration' if calibration else 'replication'}-workload",
                        requests=[{**offer_fields(row), "expectedTokenSha256": row["expectedTokenSha256"]}
                                  for row in plan["requests"]])
        tag = "calibration" if calibration else "comparison"
        workload_path = output / f"{tag}-workload.json"
        observations_path = output / f"{tag}-observations.json"
        workload_path.write_bytes(json_bytes(workload))
        observations_path.write_bytes(json_bytes({"schemaVersion": 1, "kind": "codesign-observations", **observations}))
        result = run([checker, "check-codesign", workload_path, observations_path], capture_output=True, timeout=30)
        verdict = json.loads(result.stdout)
        if result.returncode or verdict["status"] != "accepted" or not verdict["details"]["qualityReferenceComplete"]:
            raise ValueError(f"Lean rejected SGLang {tag} ledger: {verdict.get('reason')}")
        return {"arms": {arm: {**row, **verdict["details"]["arms"][arm]} for arm, row in details.items()},
                "leanVerdict": verdict, "captureSha256": digests}

    output.mkdir(parents=True)
    arms = captures / "arms"
    control = phase(arms / "calibration", CALIBRATION, True)
    comparison = phase(arms, plan["armOrder"], False)
    allocation = json.loads((arms / "allocation.json").read_bytes())
    calibration_alloc = json.loads((arms / "calibration" / "allocation.json").read_bytes())
    launch = json.loads((arms / "launch-receipt.json").read_bytes())
    if (calibration_alloc != {**allocation, "order": CALIBRATION}
            or launch["calibrationLaunchSha256"] != sha256((arms / "calibration" / "launch-receipt.json").read_bytes())
            or not 0 < launch["calibrationStartNs"] < launch["calibrationEndNs"] <= launch["comparisonStartNs"]):
        raise ValueError("SGLang eager controls are not sealed to the same allocation before comparison")
    return {"schemaVersion": 1, "kind": "gb300-sglang-decode-graph-order", "slurmJobId": job_id, "sequence": sequence,
            "planSha256": plan_digest, "matchedPlanSha256": sha256(json_bytes({k: v for k, v in plan.items() if k != "armOrder"})),
            "runtimeSha256": sha256(b"\n".join(row.split()[0] for row in actual_runtime)),
            "gpuUuids": [row["uuid"] for row in cards],
            "calibration": control, "comparison": comparison}


def holdout_strata(plan: dict, strata: dict, metrics) -> list[dict]:
    reports = []
    for (stratum, input_tokens, output_tokens), samples in sorted(strata.items()):
        outcomes = [row for _, row in samples]
        qualified = sum(row["status"] == "completed" and row["tokenSha256"] == offer["expectedTokenSha256"]
                        and row["firstTokenUs"] - row["arrivalUs"] <= plan["ttftUs"]
                        and row["terminalUs"] - row["arrivalUs"] <= plan["responseUs"]
                        and row["lastTokenUs"] - row["firstTokenUs"] <= plan["meanItlUs"] * (row["emittedTokens"] - 1)
                        for offer, row in samples)
        reports.append({"stratum": stratum, "inputTokens": input_tokens, "outputTokens": output_tokens,
                        "offers": len(outcomes), "exactOutputQualified": qualified, **metrics(outcomes)})
    return reports


def combine(records: list[dict], *, extra_runtime_clear: bool = True) -> dict:
    """Qualify a gain only across opposite orders and independent GPU allocations."""
    from .collect_early_receive import check_latency_gate

    if ([row["sequence"] for row in records] != list(ORDERS)
            or any(len({row[key] for row in records}) != 1 for key in ("matchedPlanSha256", "runtimeSha256"))
            or len({row["slurmJobId"] for row in records}) != 2):
        raise ValueError("SGLang pair requires matched inputs and independent opposite orders")
    distinct = not set(records[0]["gpuUuids"]).intersection(records[1]["gpuUuids"])
    quality = all(arm["completed"] == arm["qualityCompared"] == 720 and arm["qualityMismatches"] == 0
                  for row in records for phase in ("calibration", "comparison") for arm in row[phase]["arms"].values())
    candidate_workers = [row["comparison"]["arms"][arm]["graphBatchesByWorker"] for row in records for _, arm in PAIRS]
    engaged = all(all(worker["FULL"] > 0 and worker["FULL"] >= worker["NONE"] for worker in workers)
                  for workers in candidate_workers)

    def changes(phase, pairs, score):
        result = []
        for row in records:
            for baseline, treatment in pairs:
                arms = row[phase]["arms"]
                old, new = score(arms[baseline]), score(arms[treatment])
                result.append(None if old is None or new is None else new - old)
        return result

    calibration_pairs = (tuple(CALIBRATION),)
    tails = {metric: {
        "calibration": changes("calibration", calibration_pairs, lambda arm: arm[metric]["p95"]),
        "comparison": changes("comparison", PAIRS, lambda arm: arm[metric]["p95"]),
    } for metric in TAILS}
    tails_clear = all(None not in row["comparison"] + row["calibration"]
                      and max(row["comparison"]) <= max(map(abs, row["calibration"])) for row in tails.values())
    itl = tails["meanItlMs"]
    controls = [] if None in itl["calibration"] else [round(value * 1_000_000) for value in itl["calibration"]]
    contrasts = [] if None in itl["comparison"] else [round(value * 1_000_000) for value in itl["comparison"]]
    goodput_controls = changes("calibration", calibration_pairs, lambda arm: arm["qualified"])
    goodput_deltas = changes("comparison", PAIRS, lambda arm: arm["qualified"])
    trial = {"schemaVersion": 1, "kind": "decode-graph-comparison",
             "runtimeClear": distinct and engaged and quality and extra_runtime_clear,
             "tailsClear": tails_clear, "meanItlControlsNs": controls, "goodputControls": goodput_controls,
             "contrasts": [{"fullGraphBatches": sum(worker["FULL"] for worker in workers),
                            "meanItlDeltaNs": delta, "goodputDelta": goodput}
                           for workers, delta, goodput in zip(candidate_workers, contrasts, goodput_deltas)]}
    verdict = check_latency_gate(trial, "check-decode-graph")
    return {"schemaVersion": 1, "kind": "gb300-sglang-decode-graph-pair", "slurmJobIds": [row["slurmJobId"] for row in records],
            "status": "qualified_gain" if verdict["status"] == "accepted" else "inconclusive",
            "qualityClear": quality, "distinctGpuSets": distinct, "graphEngaged": engaged,
            "controlGoodputCounts": goodput_controls, "comparisonGoodputCounts": goodput_deltas,
            "p95ChangeMs": tails, "leanInputs": trial, "leanVerdict": verdict}
