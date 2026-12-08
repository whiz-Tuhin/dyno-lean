"""Validate the all-stock load retention and the post-window token references."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from check import offer_fields, verify_iterations, verify_requests
from dynosim.capture import json_bytes, sha256
from experiments.live_engine_codesign import request_body
from experiments.ops.trtllm_smoke.reference import valid_tokens
from stock_replay import CACHE_FILE, STOCK_KIND

STAGE = Path(__file__).resolve().parent
LAYOUT = ("capture.json", "metrics-source.json", "native-prefill-iterations.jsonl",
          "frontend.log", "prefill.log", "decode.log")


def validate_stream(row, offer, model):
    if row["requestBodySha256"] != sha256(request_body(model, offer)):
        raise ValueError("the transmitted request body differs from the sealed native input")
    chunks = row["tokenChunks"]
    times = [item["atUs"] for item in chunks]
    if (not all(type(value) is int for value in times) or times != sorted(times)
            or any(type(item["count"]) is not int or item["count"] <= 0 for item in chunks)
            or sum(part["count"] for part in chunks) != row["emittedTokens"]
            or (bool(times) and (times[0] != row["firstTokenUs"] or times[-1] != row["lastTokenUs"]))):
        raise ValueError("the token chunk receipt differs from client timing or emitted tokens")
    usage = row["streamUsage"]
    if usage is None:
        return None
    cached = usage["cachedPromptTokens"]
    if (usage.get("promptTokens") != len(offer["prompt"])
            or cached is not None and (type(cached) is not int or not 0 <= cached <= len(offer["prompt"]))):
        raise ValueError("the streaming usage receipt does not match the raw-token prompt")
    return cached


def check_probes(capture, plan, by_id):
    forward = plan["postWindowProbeIds"]
    order = [(1, name) for name in forward] + [(2, name) for name in reversed(forward)]
    records = capture["postWindowProbes"]
    if len(records) != len(order):
        raise ValueError("missing isolated post-window probes")
    examined = []
    previous = capture["finishedMonotonicNs"]
    for (repeat, case_id), row in zip(order, records, strict=True):
        original = by_id[case_id]
        started = row["startedMonotonicNs"]
        end = started + row["terminalUs"] * 1000
        if (row["sourceCaseId"] != case_id or row["repeat"] != repeat
                or row["id"] != f"post-window-{repeat}-{case_id}" or row["arrivalUs"] != 0
                or row["inputTokens"] != len(original["prompt"]) or row["outputTokens"] != original["outputTokens"]
                or not previous < started <= end < capture["stopMonotonicNs"]):
            raise ValueError("post-window probe identity, order or chronology changed")
        if (not valid_tokens(row["tokenIds"], row["emittedTokens"])
                or (sha256(json_bytes(row["tokenIds"])) if row["tokenIds"] else None) != row["tokenSha256"]):
            raise ValueError("the isolated probe token proof is malformed")
        cached = validate_stream(row, original, plan["model"])
        examined.append({"caseId": case_id, "repeat": repeat, "status": row["status"],
                          "exact": (row["status"] == "completed" and row["tokenSha256"] == original["expectedTokenSha256"]),
                          "engineReportedCachedPromptTokens": cached})
        previous = end
    return examined


def check(output: Path, checker: Path) -> dict:
    plan_raw = (STAGE / "plan.json").read_bytes()
    plan = json.loads(plan_raw)
    digest = sha256(plan_raw)
    launch_data = (output / "launch.json").read_bytes()
    launch = json.loads(launch_data)
    cache_data = (output / CACHE_FILE).read_bytes()
    cache = json.loads(cache_data)
    if (plan["kind"] != STOCK_KIND or launch["diagnostic"] != STOCK_KIND or launch["planSha256"] != digest
            or launch["containerImage"] != plan["containerImage"] or launch["modeOrder"] != plan["modeOrder"]
            or launch["phases"].keys() != set(plan["modeOrder"])
            or launch["modelConfigSha256"] != plan["modelConfigSha256"] or not launch["node"]
            or launch["stageManifestSha256"] != sha256((STAGE / "inputs.sha256").read_bytes())
            or launch["cacheDefaultsSha256"] != sha256(cache_data)
            or cache != {"defaults": plan["cacheDefaults"], "dynamoVersion": plan["dynamoVersion"],
                         "tensorrtLlmVersion": plan["tensorrtLlmVersion"]}
            or len(launch["gpuInventory"]) != plan["allocatedGpuCount"]
            or any("GB300" not in gpu for gpu in launch["gpuInventory"])
            or len({gpu.split(",")[1].strip() for gpu in launch["gpuInventory"]}) != plan["allocatedGpuCount"]):
        raise ValueError("the launch does not match the sealed stock runtime and GPU allocation")

    expected = output / "lean-expected.json"
    offers = plan["requests"]
    order = plan["modeOrder"]
    expected.write_bytes(json_bytes({"schemaVersion": 1, "kind": "engine-replay-workload",
                                     "ttftUs": plan["ttftUs"], "meanItlUs": plan["meanItlUs"],
                                     "requests": [offer_fields(row) for row in offers]}))
    by_id = {row["id"]: row for row in offers}
    suspect_keys = {tuple(by_id[case]["prompt"]): case for case in plan["suspectProbeIds"]}
    variants = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    phases = {}
    previous_stop = 0
    for phase in order:
        scope = output / phase
        files = launch["phases"][phase]
        if files.keys() != set(LAYOUT) or any(sha256((scope / name).read_bytes()) != token for name, token in files.items()):
            raise ValueError("the stock phase evidence changed")
        capture = json.loads((scope / "capture.json").read_bytes())
        modes = verify_iterations(scope / "native-prefill-iterations.jsonl", capture, plan)
        ids = capture["workerInstanceIds"]
        if (capture["planSha256"] != digest or capture["phase"] != phase or capture["expectedMode"] != "non_overlap"
                or files["metrics-source.json"] != plan["nativeMetricsSourceSha256"]
                or capture["prefillConfigSha256"] != plan["configSha256"]["prefill-off.yaml"]
                or capture["decodeConfigSha256"] != plan["configSha256"]["decode.yaml"]
                or capture["advertisedBudgets"] != {"prefill": 1024, "decode": 1024}
                or ids.keys() != {"prefill", "decode"} or len(set(ids.values())) != 2
                or any(type(worker) is not int or worker <= 0 or capture["route"][f"{role}_worker_id"] != worker
                       for role, worker in ids.items())
                or not previous_stop < capture["startMonotonicNs"] < capture["offeredMonotonicNs"]
                < capture["nominalEndMonotonicNs"] <= capture["finishedMonotonicNs"] < capture["stopMonotonicNs"]
                or capture["nominalEndMonotonicNs"] - capture["offeredMonotonicNs"] != plan["windowUs"] * 1000):
            raise ValueError("wrong stock mode, worker roles or capture chronology")
        previous_stop = capture["stopMonotonicNs"]
        checks = verify_requests(capture, plan, output, checker, expected)
        del checks["exactTimings"]
        all_usage = Counter()
        for row, offer in zip(capture["outcomes"], offers, strict=True):
            cached = validate_stream(row, offer, plan["model"])
            case = suspect_keys.get(tuple(offer["prompt"]))
            if row["status"] == "completed":
                all_usage["absent" if cached is None else "positive" if cached > 0 else "zero"] += 1
            if case and row["status"] == "completed":
                variants[case][phase][row["tokenSha256"]].append(
                    {"id": row["id"], "arrivalUs": row["arrivalUs"], "engineReportedCachedPromptTokens": cached})
        phases[phase] = {**checks, "nativeMode": modes,
                         "loadedCacheUsage": dict(all_usage),
                         "isolatedAfterWindow": check_probes(capture, plan, by_id)}

    policy = plan["stabilityPolicy"]
    reproduced = []
    for case, by_phase in variants.items():
        ref = by_id[case]["expectedTokenSha256"]
        alternatives = Counter(digest for observations in by_phase.values()
                               for digest, rows in observations.items()
                               if digest != ref and len(rows) >= policy["minimumAlternateOffersPerPhase"])
        reproduced.extend({"caseId": case, "tokenSha256": digest, "stockPhases": n}
                          for digest, n in alternatives.items() if n >= policy["minimumStockPhases"])
    isolated_exact = all(item["exact"] for phase in phases.values() for item in phase["isolatedAfterWindow"])
    loaded_complete = all(phase["completed"] == len(offers) for phase in phases.values())
    if not all(phase["nativeMode"]["engaged"] for phase in phases.values()):
        status = "stock-mode-or-load-unqualified"
    elif not loaded_complete:
        status = "loaded-observations-incomplete"
    elif reproduced:
        status = "reproduced-stock-token-drift"
    elif any(phase["completionTokenMismatches"] for phase in phases.values()):
        status = "stock-token-drift-not-repeated"
    else:
        status = "all-loaded-stock-vectors-exact"
    return {"schemaVersion": 1, "kind": STOCK_KIND, "status": status, "phases": phases,
            "isolatedChecksExact": isolated_exact, "reproducedAlternatives": reproduced,
            "suspectCaseEvidence": variants, "slurmJobId": launch["slurmJobId"], "node": launch["node"],
            "planSha256": digest, "stageManifestSha256": launch["stageManifestSha256"],
            "launchSha256": sha256(launch_data), "cacheDefaultsSha256": launch["cacheDefaultsSha256"],
            "sourceOverlapReceiptSha256": plan["sourceOverlapReceiptSha256"],
            "referenceReceiptSha256": plan["referenceReceiptSha256"], "loadedOffersPerPhase": len(offers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checker", type=Path, default=STAGE.parents[1] / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    result = check(args.output, args.checker)
    (args.output / "checked.json").write_bytes(json_bytes(result))
    print(json.dumps({k: result[k] for k in ("status", "isolatedChecksExact", "reproducedAlternatives")}, indent=2))


if __name__ == "__main__":
    main()
