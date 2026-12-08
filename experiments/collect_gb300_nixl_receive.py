"""Collect and validate the sealed stock GB300 receive-to-schedule diagnostic."""

import argparse
from collections import Counter
import csv
import fcntl
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .campaign_loop import DEFAULT_STATE, ROOT, now, write_json
from .check_loaded_decode_readiness import check_arm
from .check_nixl_receive_join import QUEUE_INTERVALS, join
from .collect_conditional_length_holdout import RUNTIME, SSH, TERMINAL
from .live_engine_codesign import load_plan, offer_fields
from .prepare_nixl_receive_diagnostic import SOURCE_PLAN


KIND = "gb300-nixl-receive-diagnostic"
CORE_KIND = "gb300-nixl-core-receive-diagnostic"
QUEUE_KIND = "gb300-nixl-queue-receive-diagnostic"
TRIAL_FILES = {"plan.json", "inputs.sha256", "input-sha256.txt", "gpus.csv", "probe-receipt.json",
               "nixl-probe-receipt.json", "arms/allocation.json", "arms/launch-receipt.json"}


def digest(path: Path) -> str:
    return sha256(path.read_bytes())


def verify(captures: Path, stage: Path, output: Path, checker: Path, job_id: str) -> dict:
    plan, plan_sha = load_plan(captures / "plan.json")
    trial = [line.split(maxsplit=1) for line in (captures / "trial.sha256").read_text().splitlines()]
    if (plan.get("handoffDiagnosticSourcePlanSha256") != SOURCE_PLAN or plan_sha != digest(stage / "plan.json")
            or digest(captures / "inputs.sha256") != digest(stage / "inputs.sha256")
            or len(trial) != len(TRIAL_FILES) or {name for _, name in trial} != TRIAL_FILES
            or any(digest(captures / name) != expected for expected, name in trial)):
        raise ValueError("the diagnostic allocation differs from its sealed plan or trial")
    for name, column in (("probe-receipt.json", "probeReceiptSha256"), ("nixl-probe-receipt.json", "nixlReceiveProbeSha256")):
        if digest(captures / name) != plan[column] or digest(captures / name) != digest(stage / "probe" / name):
            raise ValueError("the loaded probes differ from the sealed plan")
    arms = captures / "arms"
    allocation = json.loads((arms / "allocation.json").read_bytes())
    launch = json.loads((arms / "launch-receipt.json").read_bytes())
    readiness_probe = json.loads((captures / "probe-receipt.json").read_bytes())
    nixl_probe = json.loads((captures / "nixl-probe-receipt.json").read_bytes())
    core_receive = plan.get("nixlCoreReceive", False)
    queue_phases = plan.get("nixlQueuePhases", False)
    imported = allocation["nixlReceiveProbe"]
    baseline = arms / "baseline"
    runtime = json.loads((baseline / "runtime.json").read_bytes())
    hashes = [line.split()[0] for line in (captures / "input-sha256.txt").read_text().splitlines()]
    expected_hashes = [plan["runtimeInputSha256"][key] for key in ("image", "frontendWheel", "runtimeWheel")]
    expected_hashes.extend(readiness_probe["instrumentedSha256"][key] for key in ("async_llm.py", "scheduler.py"))
    expected_hashes.append(nixl_probe["instrumentedSha256"])
    expected_imported = {"receiptSha256": plan["nixlReceiveProbeSha256"], "moduleSha256": nixl_probe["instrumentedSha256"],
                         "probeSha256": nixl_probe["probeSha256"]}
    if core_receive:
        core_hash = nixl_probe["instrumentedCoreSha256"]
        expected_hashes.append(core_hash)
        expected_imported["coreModuleSha256"] = core_hash
    with (captures / "gpus.csv").open() as stream:
        cards = list(csv.DictReader(stream, skipinitialspace=True))
    if (allocation["slurmJobId"] != job_id or allocation["planSha256"] != plan_sha
            or allocation["coreSha256"] != plan["nativeCoreSha256"] or allocation["order"] != ["baseline"]
            or allocation["cudaVisibleDevices"] != "0,1" or allocation["vllm"] != "0.34.0"
            or (allocation["usedGpuCount"], allocation["allocatedGpuCount"]) != (2, 4)
            or len(cards) != 4 or len({card["uuid"] for card in cards if "GB300" in card["name"]}) != 4
            or hashes != expected_hashes
            or allocation["modelConfigSha256"] != plan["modelConfigSha256"]
            or nixl_probe.get("queuePhases", False) is not queue_phases
            or allocation["decodeReadinessProbe"] != {"receiptSha256": plan["probeReceiptSha256"],
                                                       "moduleSha256": readiness_probe["instrumentedSha256"],
                                                       "probeSha256": readiness_probe["probeSha256"]}
            or imported != expected_imported
            or launch["planSha256"] != plan_sha or launch["allocationSha256"] != digest(arms / "allocation.json")
            or list(launch["arms"]) != ["baseline"] or runtime["roleBudgets"] != {"prefill": 512, "decode": 512}):
        raise ValueError("the diagnostic did not use the pinned stock split launch and receive probe")
    files = launch["arms"]["baseline"]["files"]
    if any(Path(name).name != name or digest(baseline / name) != value for name, value in files.items()):
        raise ValueError("the captured diagnostic inputs changed")
    for name in ("nixl-receive.jsonl", "nixl-receive.receipt.json", "capture.json", "runtime.json"):
        if name not in files:
            raise ValueError(f"missing sealed input {name}")
    captured = json.loads((baseline / "capture.json").read_bytes())
    rows = captured["outcomes"]
    offers = {offer["id"]: offer for offer in plan["requests"]}
    bounds = tuple(launch["diagnosticWindowNs"])
    if (len(bounds) != 2 or any(type(value) is not int for value in bounds) or not 0 < bounds[0] < bounds[1]
            or captured["planSha256"] != plan_sha or captured["arm"] != "baseline"
            or captured["captureElapsedUs"] < plan["windowUs"] or len(rows) != len(offers)
            or any(row["status"] != "completed" or row["tokenSha256"] != offer["expectedTokenSha256"]
            or len(row["tokenIds"]) != row["emittedTokens"] or sha256(json_bytes(row["tokenIds"])) != row["tokenSha256"]
            or any(row[key] != value for key, value in offer_fields(offer).items())
            for offer, row in zip(offers.values(), rows, strict=True))):
        raise ValueError("the instrumented stock arm did not preserve the offered requests and exact reference output")
    readiness, _ = check_arm(baseline, files, offers, runtime, {row["id"]: row for row in rows}, 8,
                             bounds, output, checker, plan["ttftUs"])
    received = join(output / "readiness-observations.json", baseline / "decode-kv-ready-receipt.json",
                    baseline / "nixl-receive.jsonl", baseline / "nixl-receive.receipt.json",
                    require_core=core_receive, require_queue=queue_phases)
    worker = json.loads((baseline / "nixl-receive.receipt.json").read_bytes())
    write_json(output / "receive-join.json", received)
    fields = ("pollIntervalNs", "doneObservedToWorkerPublishNs", "workerPublishToReadyNs", "readyToFirstScheduleNs",
              "transferCompletionToFirstScheduleLowerNs", "transferCompletionToFirstScheduleUpperNs")
    core_details = {}
    if core_receive:
        partition = ("workerPublishToModelOutputNs", "modelOutputToSchedulerUpdateNs",
                     "schedulerUpdateToConnectorConsumeNs", "connectorConsumeToReadyNs")
        check = subprocess.run([checker, "check-receive-boundaries", output / "readiness-workload.json", output / "receive-join.json"],
                               capture_output=True, timeout=30)
        (output / "receive-lean-verdict.json").write_bytes(check.stdout)
        verdict = json.loads(check.stdout)
        phases = [[row[field] for field in partition] for row in received["samples"]]
        if check.returncode or verdict.get("status") != "accepted" or verdict["details"]["partitionNs"] != phases:
            raise ValueError("Lean rejected the EngineCore boundary ledger or its durations")
        fields += (*partition, "workerPublishToOutputWaitStartNs", "outputWaitAfterPublicationNs")
        core_details = {"engineStepPaths": dict(Counter(row["engineStepPath"] for row in received["samples"])),
                        "receiveBoundaryLeanVerdict": verdict["status"],
                        "receiveBoundaryLeanVerdictSha256": digest(output / "receive-lean-verdict.json")}
        if queue_phases:
            if verdict["details"]["queuePartitionNs"] != [[row[field] for field in QUEUE_INTERVALS] for row in received["samples"]]:
                raise ValueError("Lean and Python disagree on queue interval accounting")
            fields += QUEUE_INTERVALS
            core_details["receivedInLaterStep"] = sum(row["queuePhases"]["submitStepNs"] != row["queuePhases"]["consumeStepNs"]
                                                     for row in received["samples"])
    medians = {}
    for field in fields:
        data = [sample[field] for sample in received["samples"] if sample[field] is not None]
        medians[field] = median(data) if data else None
    kind = QUEUE_KIND if queue_phases else CORE_KIND if core_receive else KIND
    return {"schemaVersion": 1, "kind": kind, "slurmJobId": job_id, "planSha256": plan_sha,
            "offers": received["offers"], "boundedOffers": received["boundedOffers"], "readiness": readiness,
            "workerAndSchedulerReportedSamePid": worker["workerPid"] == readiness["enginePid"],
            "medianNs": medians, "joinSha256": digest(output / "receive-join.json"),
            "scope": "stock instrumented P512/D512 from NIXL completion status through first engine scheduling", **core_details}


def collect_diagnostic(state: Path, kind: str) -> None:
    tracker = state / (kind + ".json")
    if not tracker.is_file():
        return
    job = json.loads(tracker.read_bytes())
    identifier = job["jobId"]
    if not re.fullmatch(r"[0-9]+", identifier):
        raise ValueError("invalid GB300 diagnostic job ID")
    target = state / kind / identifier
    target.mkdir(parents=True, exist_ok=True)
    with (target / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        job = json.loads(tracker.read_bytes())
        if job["jobId"] != identifier or job["collection"] in {"checked", "check_failed", "job_failed"}:
            return
        stage = Path(job["staging"])
        if digest(stage / "inputs.sha256") != job["inputsManifestSha256"] or digest(stage / "plan.json") != job["planSha256"]:
            raise ValueError("the tracked diagnostic packet changed")
        raw = subprocess.run([*SSH, f"sacct -X -j {identifier} -n -P -o JobIDRaw,State,ExitCode,NodeList"],
                             check=True, capture_output=True, text=True, timeout=90).stdout
        rows = [line.split("|") for line in raw.splitlines() if line.startswith(identifier + "|")]
        if len(rows) != 1:
            return
        _, status, exit_code, node = rows[0]
        status = status.split()[0].rstrip("+")
        job.update(state=status, exitCode=exit_code, node=node, updatedAt=now())
        if status in TERMINAL and (status, exit_code) != ("COMPLETED", "0:0"):
            job["collection"] = "job_failed"
        write_json(tracker, job)
        if (status, exit_code) != ("COMPLETED", "0:0"):
            return
        captures = target / "captures"
        with TemporaryDirectory(dir=target) as folder:
            temp = Path(folder)
            if not captures.exists():
                bundle = temp / "capture.tar.gz"
                with bundle.open("wb") as stream:
                    subprocess.run([*SSH, f"cd {RUNTIME}/codesign-{identifier} && "
                                    f"sha256sum --strict -c trial.sha256 >/dev/null && tar -czf - "
                                    f"trial.sha256 {' '.join(sorted(TRIAL_FILES))} arms/baseline"],
                                   stdout=stream, stderr=subprocess.PIPE, check=True, timeout=240)
                with tarfile.open(bundle) as archive:
                    archive.extractall(temp / "captures", filter="data")
                (temp / "captures").rename(captures)
            checked = temp / "checked"
            try:
                result = verify(captures, stage, checked, ROOT / ".lake/build/bin/dyno-lean", identifier)
                if result["kind"] != kind:
                    raise ValueError("the capture does not match the tracked diagnostic mode")
                write_json(checked / "results.json", result)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                write_json(target / "error.json", {"message": str(error)})
                job.update(collection="check_failed", updatedAt=now())
            else:
                checked.rename(target / "checked")
                receipt = target / "checked/results.json"
                job.update(collection="checked", result=str(receipt.resolve()), resultSha256=digest(receipt), updatedAt=now())
            write_json(tracker, job)


def collect(state: Path) -> None:
    for kind in (KIND, CORE_KIND, QUEUE_KIND):
        collect_diagnostic(state, kind)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    collect(parser.parse_args().state)
