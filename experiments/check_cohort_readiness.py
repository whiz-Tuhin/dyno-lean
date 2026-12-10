"""Check sealed first-issue fences and probe perturbation on the fixed mixed workload."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .check_handoff_isolation import frontend_trace
from .live_engine_codesign import request_body
from .vllm_cohort_readiness_lite import FORMAT as LITE_FORMAT, PATH_FORMAT, PATH_INPUT_TOKENS, check_lite_trace


ATTEMPT_STAMPS = ("kvReceived", "kvPromoted", "nativeEligible", "firstIssue")
ARMS = ("baseline", "engineOnly", "routerOnly", "joint")
CONTROL = ("baseline", "routerOnly")
LATENCY_KEYS = ("p95TtftUs", "p95MeanItlUs", "p95ResponseUs")
PATH_COMMAND = "check-cohort-first-token-path"


def read(path: Path):
    return json.loads(path.read_bytes())


def p95(values):
    values = sorted(values)
    return values[(95 * len(values) + 99) // 100 - 1]


def check_trace(before, after, offers, frontend):
    """Join one capture window to distinct native attempts for every selected offer."""
    for row, complete in ((before, False), (after, True)):
        if (row["schemaVersion"] != 1 or row["kind"] != "decode-cohort-readiness-observation"
                or row["captureComplete"] is not complete or row["captureDropped"] is not False
                or any(row["drops"].values()) or type(row["enginePid"]) is not int or row["enginePid"] <= 0):
            raise ValueError("the ready observation is incomplete or reports dropped data")
    if (before["startedNs"] != after["startedNs"] or before["enginePid"] != after["enginePid"]
            or before["endedNs"] is not None or before["visited"] is not after["visited"]
            or before["attempts"] or before["eligibleVisits"]
            or not 0 < after["startedNs"] < after["endedNs"]):
        raise ValueError("scheduler observation does not identify one bounded EngineCore window")
    attempts = {row["dynamoId"]: row for row in after["attempts"].values()}
    if len(attempts) != len(after["attempts"]):
        raise ValueError("multiple native decode attempts use the same Dynamo request identifier")
    dynamo_ids = {name: frontend[name]["request_id"] for name in offers}
    if (len(set(dynamo_ids.values())) != len(offers)
            or any(not isinstance(dynamo, str) or not dynamo or dynamo not in attempts for dynamo in dynamo_ids.values())):
        raise ValueError("the selected sealed offers do not join one-to-one to native decode attempts")

    observations = {}
    for name, spec in offers.items():
        row = attempts[dynamo_ids[name]]
        if ("failedFence" in row or any(key not in row for key in ATTEMPT_STAMPS)
                or row["promptTokens"] != len(spec["prompt"]) or row["maxTokens"] != spec["outputTokens"]
                or row["eligibleQueue"] != "waiting" or row["firstIssueTokens"] != 1
                or row["preemptionsAtFirstIssue"] != 0):
            raise ValueError(f"{name} lacks a complete unpreempted remote-KV-to-first-issue fence")
        steps, times = zip(*(row[key] for key in ATTEMPT_STAMPS), strict=True)
        if (any(type(value) is not int or value < 0 for value in (*steps, *times))
                or not steps[0] < steps[1] <= steps[2] <= steps[3]
                or sorted(times) != list(times)
                or not after["startedNs"] <= row["registeredNs"] <= times[0] <= times[-1] <= after["endedNs"]):
            raise ValueError(f"{name} contains out-of-order or cross-window event timestamps")
        receipt, promotion, eligible, issue = times
        observations[name] = {"promptTokens": row["promptTokens"], "receiptToPromotionUs": (promotion - receipt) / 1000,
                              "promotionToEligibilityUs": (eligible - promotion) / 1000,
                              "eligibilityToFirstIssueUs": (issue - eligible) / 1000,
                              "receiptToFirstIssueUs": (issue - receipt) / 1000, "eligibleStep": steps[2],
                              "issuedStep": steps[3]}
    visits = after["eligibleVisits"]
    if (bool(visits) is not after["visited"] or any(len(row) != 7 or type(row[0]) is not int
            or any(type(count) is not int or count < 0 for count in row[1:5])
            or any(type(flag) is not bool for flag in row[5:]) for row in visits)
            or any(right[0] != left[0] + 1 for left, right in zip(visits, visits[1:]))):
        raise ValueError("malformed or discontinuous native eligibility visit counts")
    return {"coveredOffers": len(observations), "observations": observations,
            "visitSteps": len(visits), "budgetStopSteps": sum(row[5] for row in visits),
            "waitingAllocationBlockedSteps": sum(row[6] for row in visits)}


def seal_check(directory, plan_hash, launch, files):
    if launch.get("planSha256") != plan_hash or any(
            sha256((directory / name).read_bytes()) != expected for name, expected in files.items()):
        raise ValueError("capture files differ from the sealed launch receipt")


def check_first_token_path(before, after, offers, frontend, capture, ttft_us, *, lean=LEAN):
    clock, origin = capture.get("clockDomain"), capture.get("originMonotonicNs")
    if not clock or clock != before.get("clockDomain") or clock != after.get("clockDomain") or type(origin) is not int or origin <= 0:
        raise ValueError("the first-token path requires one matching monotonic clock domain")
    target = {name: offer for name, offer in offers.items() if len(offer["prompt"]) == PATH_INPUT_TOKENS}
    check_lite_trace(before, after, target, frontend)
    attempts = {row["dynamoId"]: (name, row) for name, row in after["attempts"].items()}
    outcomes = {row["id"]: row for row in capture["outcomes"]}
    rows = []
    for name in target:
        attempt, observation = attempts[frontend[name]["request_id"]]
        row = outcomes[name]
        path = observation.get("firstTokenPath", {})
        if (set(path) != {"publishedNs", "receiptNs", "resultNs", "queuedNs", "socketNs", "tokenId"}
                or observation["failedFence"] is not None or not row["tokenIds"]
                or not after["startedNs"] <= path["publishedNs"] <= path["receiptNs"] <= observation["waitingEligible"][1]
                or not path["socketNs"] <= after["endedNs"]):
            raise ValueError(f"{name} lacks a complete native first-token path")
        rows.append({"offerId": name, "attemptId": attempt, "arrivalNs": origin + row["arrivalUs"] * 1000,
                     "issueNs": observation["firstIssue"][1], "clientNs": origin + row["firstTokenUs"] * 1000,
                     "expectedTokenId": row["tokenIds"][0], **path})
    verdict = check(lean, {"schemaVersion": 1, "kind": "cohort-first-token-path", "samples": rows}, "accepted",
                    command=PATH_COMMAND)
    bounds = ("arrivalNs", "publishedNs", "receiptNs", "issueNs", "resultNs", "queuedNs", "socketNs", "clientNs")
    edges = ("offerToPublication", "publicationToReceipt", "receiptToIssue", "issueToResult", "resultToQueue",
             "queueToSocket", "socketToClient")
    groups = {"all": rows,
              "overTtftTarget": [row for row in rows if row["clientNs"] - row["arrivalNs"] > ttft_us * 1000],
              "withinTtftTarget": [row for row in rows if row["clientNs"] - row["arrivalNs"] <= ttft_us * 1000]}
    intervals = {name: {"offers": len(group), "p95Us": {
        edge: p95([(row[end] - row[start]) / 1000 for row in group])
        for edge, start, end in zip(edges, bounds[:-1], bounds[1:], strict=True)} if group else {}}
        for name, group in groups.items()}
    return {"offers": len(rows), "leanVerdict": verdict, "intervals": intervals, "samples": rows}


def check_arm(directory, arm, plan, plan_hash, launch, enabled):
    folder = directory / arm
    names = ("capture.json", "runtime.json", "frontend-request", "early-receive-before.json",
             "early-receive-after.json", "worker-1.log")
    seal_check(folder, plan_hash, launch, {name: launch["arms"][arm]["files"][name] for name in names})
    runtime = read(folder / "runtime.json")
    if (runtime["decodeGraphBatchPolicy"] != "ready" or runtime["earlyReceiveEnabled"] is not False
            or runtime["decodeGraphCaptureBound"] != 272 or runtime["topology"] != "topology:disaggregated"
            or runtime["roleBudgets"] != {"prefill": 512, "decode": 512}):
        raise ValueError(f"{arm} did not serve the same sealed ready scheduler and role budgets")
    capture = read(folder / "capture.json")
    if (capture["planSha256"] != plan_hash or capture["arm"] != arm or capture["engine"] != plan["engineBaseline"]
            or capture["router"] != plan["routerBaseline"] or capture["captureElapsedUs"] < plan["windowUs"]):
        raise ValueError(f"{arm} is outside the fixed workload and observation window")
    offers = {row["id"]: row for row in plan["requests"]}
    outcomes = {row["id"]: row for row in capture["outcomes"]}
    if len(capture["outcomes"]) != len(offers) or outcomes.keys() != offers.keys():
        raise ValueError(f"{arm} did not observe each of the sealed offers exactly once")
    for name, row in outcomes.items():
        offer = offers[name]
        if (row["status"] != "completed" or row["arrivalUs"] != offer["arrivalUs"]
                or row["inputTokens"] != len(offer["prompt"]) or row["emittedTokens"] != offer["outputTokens"]
                or row["requestBodySha256"] != sha256(request_body(plan["model"], offer))
                or row["tokenSha256"] != offer["expectedTokenSha256"]
                or sha256(json_bytes(row["tokenIds"])) != row["tokenSha256"]
                or not row["arrivalUs"] <= row["firstTokenUs"] <= row["lastTokenUs"] <= row["terminalUs"]):
            raise ValueError(f"{arm}/{name} does not match the fixed exact request and response")

    snapshots = [read(folder / f"early-receive-{point}.json") for point in ("before", "after")]
    nested = [snapshot["lengthBatching"].get("readinessObservation") for snapshot in snapshots]
    if any((row is not None) is not enabled for row in nested) or (snapshots[0]["enginePid"] != snapshots[1]["enginePid"]):
        raise ValueError(f"{arm} uses either the wrong observation setting or multiple engines")
    trace_format = plan["cohortReadinessDiagnostic"].get("traceFormat")
    lite = trace_format in (LITE_FORMAT, PATH_FORMAT)
    detail = None
    if enabled:
        pid = snapshots[0]["enginePid"]
        if (any(row["enginePid"] != pid for row in nested)
                or f"(EngineCore pid={pid})" not in (folder / "worker-1.log").read_text()):
            raise ValueError(f"{arm} observation does not identify the same decoder process")
        selected = {name: offers[name] for name in plan["cohortReadinessDiagnostic"]["selectedOffers"]}
        joined, _ = frontend_trace(folder / "frontend-request", offers)
        dynamo_ids = {row["request_id"] for row in joined.values()}
        attempts = nested[1]["attempts"]
        if (len(joined) != len(offers) or len(dynamo_ids) != len(offers) or len(attempts) != len(offers)
                or {row["dynamoId"] for row in attempts.values()} != dynamo_ids
                or any(row["worker"] != runtime["verifiedHandoffRoute"] for row in joined.values())
                or nested[1]["visited"] is not plan["cohortReadinessDiagnostic"]["eligibleVisits"]):
            raise ValueError(f"{arm} lacks one native attempt on the verified physical decode route for every offer")
        detail = (check_lite_trace if lite else check_trace)(*nested, selected, joined)
        if trace_format == PATH_FORMAT:
            detail["firstTokenPath"] = check_first_token_path(*nested, offers, joined, capture, plan["ttftUs"])

    def metrics(rows):
        values = [(row["firstTokenUs"] - row["arrivalUs"],
                   (row["lastTokenUs"] - row["firstTokenUs"]) / (row["emittedTokens"] - 1),
                   row["terminalUs"] - row["arrivalUs"]) for row in rows]
        goodput = sum(ttft <= plan["ttftUs"] and itl <= plan["meanItlUs"] and response <= plan["responseUs"]
                      for ttft, itl, response in values)
        return {"exactOffers": len(values), "goodput": goodput,
                **dict(zip(LATENCY_KEYS, map(p95, zip(*values)), strict=True))}

    result = {"probeOn": enabled, **metrics(outcomes.values()), "issueTrace": detail}
    if lite:
        result["clientCohorts"] = {
            label: metrics([row for row in outcomes.values()
                            if (row["inputTokens"] + row["emittedTokens"] <= 272) == (label == "short")])
            for label in ("short", "long")}
        if trace_format == PATH_FORMAT:
            result["clientCohorts"]["1024"] = metrics([row for row in outcomes.values() if row["inputTokens"] == PATH_INPUT_TOKENS])
    return result


def check_allocation(root, stage):
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", "inputs.sha256"], cwd=stage, check=True)
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", "trial.sha256"], cwd=root, check=True)
    plan_path = root / "plan.json"
    plan = read(plan_path)
    plan_hash = sha256(plan_path.read_bytes())
    if (root.joinpath("inputs.sha256").read_bytes() != stage.joinpath("inputs.sha256").read_bytes()
            or plan_path.read_bytes() != stage.joinpath("plan.json").read_bytes()):
        raise ValueError("captured allocation differs from the staged diagnostic packet")
    directory = root / "arms"
    launch = read(directory / "launch-receipt.json")
    allocation = read(directory / "allocation.json")
    calibration = directory / "calibration"
    control = read(calibration / "launch-receipt.json")
    calibration_allocation = read(calibration / "allocation.json")
    seal_check(directory, plan_hash, launch, {"allocation.json": launch["allocationSha256"],
              "calibration/launch-receipt.json": launch["calibrationLaunchSha256"]})
    seal_check(calibration, plan_hash, control, {"allocation.json": control["allocationSha256"]})
    source = plan["cohortReadinessDiagnostic"]
    trace_format = source.get("traceFormat")
    if (trace_format not in {None, LITE_FORMAT, PATH_FORMAT}
            or (trace_format in (LITE_FORMAT, PATH_FORMAT) and source["eligibleVisits"] is not False)):
        raise ValueError("unknown or inconsistent readiness observation format")
    if trace_format == PATH_FORMAT and (source.get("firstTokenInputTokens") != PATH_INPUT_TOKENS
            or not source.get("nixlWorkerSha256") or allocation.get("cohortFirstTokenNixlWorkerSha256") != source["nixlWorkerSha256"]):
        raise ValueError("the first-token path requires its sealed native worker and prompt length")
    pins = ("modelConfigSha256", "earlyReceiveCoreSha256", "earlyReceiveGraphRunnerSha256",
            "decodeGraphModelStateSha256", "decodeGraphCohortSchedulerSha256")
    if (allocation["order"] != plan["armOrder"] or calibration_allocation != {**allocation, "order": list(CONTROL)}
            or allocation["usedGpuCount"] != 2 or any(allocation[key] != plan[key] for key in pins)
            or allocation["coreSha256"] != plan["nativeCoreSha256"]
            or source["sourceRequestsSha256"] != sha256(json_bytes(plan["requests"]))
            or source["selectedOffers"] != [row["id"] for row in plan["requests"][8:]]):
        raise ValueError("the run did not use the sealed observation order and offer selection")
    with (root / "gpus.csv").open() as stream:
        gpus = list(csv.DictReader(stream, skipinitialspace=True))
    uuids = sorted(row["uuid"] for row in gpus)
    if len(uuids) < 2 or len(set(uuids)) != len(uuids) or any(row["name"] != "NVIDIA GB300" for row in gpus):
        raise ValueError("the captured allocation is missing distinct physical GB300 GPUs")
    results = {arm: check_arm(directory, arm, plan, plan_hash, launch, arm in {"engineOnly", "joint"}) for arm in ARMS}
    calibrations = {arm: check_arm(calibration, arm, plan, plan_hash, control, False) for arm in CONTROL}
    return {"planSha256": plan_hash, "workloadSha256": source["sourceRequestsSha256"], "gpuUuids": uuids,
            "allocation": allocation, "calibration": calibrations, "comparison": results,
            **({"traceFormat": trace_format} if trace_format else {})}


def check_pair(abba, baab):
    orders = [allocation["allocation"]["order"] for allocation in (abba, baab)]
    if (orders != [["baseline", "engineOnly", "joint", "routerOnly"], ["engineOnly", "baseline", "routerOnly", "joint"]]
            or abba["workloadSha256"] != baab["workloadSha256"] or set(abba["gpuUuids"]) & set(baab["gpuUuids"])
            or abba["allocation"]["slurmJobId"] == baab["allocation"]["slurmJobId"]
            or abba.get("traceFormat") != baab.get("traceFormat")):
        raise ValueError("the observation pair is not the sealed opposite-order crossover")
    keys = ("goodput", *LATENCY_KEYS)
    pairs = (("baseline", "engineOnly"), ("routerOnly", "joint"))
    controls = {key: [entry["calibration"]["routerOnly"][key] - entry["calibration"]["baseline"][key]
                      for entry in (abba, baab)] for key in keys}
    contrasts = {key: [entry["comparison"][b][key] - entry["comparison"][a][key]
                       for entry in (abba, baab) for a, b in pairs] for key in keys}
    clear = all(max(map(abs, contrasts[key])) <= max(map(abs, controls[key])) for key in keys)
    extra = {}
    trace_format = abba.get("traceFormat")
    if trace_format in (LITE_FORMAT, PATH_FORMAT):
        cohort_results = {}
        for cohort in (("short", "long", "1024") if trace_format == PATH_FORMAT else ("short", "long")):
            aa = {key: [entry["calibration"]["routerOnly"]["clientCohorts"][cohort][key]
                        - entry["calibration"]["baseline"]["clientCohorts"][cohort][key]
                        for entry in (abba, baab)] for key in keys}
            delta = {key: [entry["comparison"][b]["clientCohorts"][cohort][key]
                           - entry["comparison"][a]["clientCohorts"][cohort][key]
                           for entry in (abba, baab) for a, b in pairs] for key in keys}
            cohort_clear = all(max(map(abs, delta[key])) <= max(map(abs, aa[key])) for key in keys)
            clear = clear and cohort_clear
            cohort_results[cohort] = {"sameSettingDeltas": aa, "probeOnMinusOff": delta, "withinControls": cohort_clear}
        extra = {"traceFormat": trace_format, "clientCohorts": cohort_results}
    return {"kind": "gb300-cohort-readiness-observation-pair", "schemaVersion": 1,
            "status": "checked_observation" if clear else "probe_perturbed_workload", "gainScored": False,
            "sameSettingDeltas": controls, "probeOnMinusOff": contrasts, "allocations": [abba, baab], **extra}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("abba", type=Path)
    parser.add_argument("baab", type=Path)
    args = parser.parse_args()
    result = check_pair(check_allocation(args.abba, args.stage / "abba"), check_allocation(args.baab, args.stage / "baab"))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
