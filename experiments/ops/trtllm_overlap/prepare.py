"""Seal a one-factor TRT-LLM overlap replay from the checked native reference."""

from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import median

from dynosim.capture import json_bytes, sha256
from experiments.live_engine_codesign import load_plan
from experiments.live_http_ab import percentile
from experiments.ops.trtllm_smoke import reference

ROOT = Path(__file__).resolve().parents[2]
STAGE = Path(__file__).resolve().parent
REFERENCE = ROOT / ".lake/agent-campaign/gb300-trtllm-reference/4083234/captures/serve"
SOURCE = ROOT / ".lake/agent-campaign/gb300-itl-loaded/4082335-captures/plan.json"
RECEIPT = ROOT / "experiments/results/gb300-trtllm-reference-4083234.json"
QUALIFIED_STAGE = ROOT / ".lake/gb300-trtllm-reference.YRzvcE"
STRIP_ANSI = re.compile(r"\x1b\[[0-9;]*m")
REQUEST_ID = re.compile(r'x_request_id="reference-(?P<repeat>[12])-(?P<id>[^"]+)"')


def reproducible_roi(cases: list[dict], role_ids: dict) -> dict:
    raw = (REFERENCE / "frontend.log").read_bytes()
    events = defaultdict(dict)
    for line in STRIP_ANSI.sub("", raw.decode()).splitlines():
        request = REQUEST_ID.search(line)
        if request is None:
            continue
        if "request received" in line:
            event = "arrival"
        elif "route request completed" in line:
            event = next((role for role, worker in role_ids.items()
                          if f"phase={role.title()} worker_id={worker} request.attempt=0" in line), None)
            if event is None or not line.endswith('request.outcome="success"'):
                raise ValueError("missing successful attempt-0 route for a reference request")
        else:
            continue
        key = (int(request["repeat"]), request["id"])
        if event in events[key]:
            raise ValueError(f"duplicate {event} for {key}")
        events[key][event] = datetime.fromisoformat(line.split()[0])

    grouped = defaultdict(list)
    for repeat in (1, 2):
        for case in cases:
            event = events.pop((repeat, case["id"]))
            start, prefill, decode = (event[k] for k in ("arrival", "prefill", "decode"))
            if not start < prefill < decode or len(event) != 3:
                raise ValueError("invalid archived route chronology")
            grouped[(repeat, len(case["prompt"]))].append(
                ((prefill - start).total_seconds() * 1e6, (decode - prefill).total_seconds() * 1e6))
    if events:
        raise ValueError("unexpected extra reference routes")

    def summarize(values):
        return {"p50": median(values), "p95": percentile(list(values), .95) * 1e6}

    rows = []
    for (repeat, prompt), spans in sorted(grouped.items()):
        first, second = zip(*spans, strict=True)
        rows.append({"repeat": repeat, "inputTokens": prompt, "n": len(spans),
                     "receiptToPrefillRouteCompletedUs": summarize(first),
                     "prefillToDecodeRouteCompletedUs": summarize(second)})
    return {"referenceFrontendLogSha256": sha256(raw), "joinedRequests": len(cases) * 2, "classes": rows}


def main() -> None:
    source, source_digest = load_plan(SOURCE)
    cases_path = QUALIFIED_STAGE / "reference-cases.json"
    rebuilt_cases = reference.build_cases(SOURCE)
    if cases_path.read_bytes() != json_bytes(rebuilt_cases):
        raise ValueError("cases do not exactly match the source workload")
    receipt = reference.summarize(cases_path, REFERENCE)
    raw_receipt = (REFERENCE / reference.RECEIPT).read_bytes()
    if raw_receipt != json_bytes(receipt):
        raise ValueError("raw reference receipt is inconsistent")
    published = json.loads(RECEIPT.read_bytes())
    if (published.get("collection") != "checked" or published.get("slurmJobId") != "4083234"
            or any(published.get(key) != value for key, value in receipt.items())):
        raise ValueError("the checked 4083234 receipt does not match the native reference")
    lookup = {(r["promptSha256"], r["outputTokens"]): r["tokenSha256"] for r in receipt["references"]}
    requests = []
    keys = set()
    for row in source["requests"]:
        key = (sha256(json_bytes(row["prompt"])), row["outputTokens"])
        keys.add(key)
        requests.append({**row, "expectedTokenSha256": lookup[key]})
    if len(requests) != 720 or len(keys) != 48 or keys != lookup.keys():
        raise ValueError("the loaded trace does not have full native reference coverage")

    configs = {role: (QUALIFIED_STAGE / f"{role}.yaml").read_bytes() for role in ("prefill", "decode")}
    if {role: sha256(data) for role, data in configs.items()} != receipt["roleConfigsSha256"]:
        raise ValueError("runtime config does not match the native reference")
    original = b"\ndisable_overlap_scheduler: true\n"
    candidate = b"\ndisable_overlap_scheduler: false\n"
    if configs["prefill"].count(original) != 1 or candidate in configs["prefill"]:
        raise ValueError("expected exactly one prefill overlap control")
    payloads = {"prefill-off.yaml": configs["prefill"], "decode.yaml": configs["decode"],
                "prefill-on.yaml": configs["prefill"].replace(original, candidate)}
    configs_sha = {name: sha256(data) for name, data in payloads.items()}
    smoke = json.loads((REFERENCE / "smoke.json").read_bytes())
    offer_interval = [b["arrivalUs"] - a["arrivalUs"] for a, b in zip(requests, requests[1:])]
    roi = reproducible_roi(rebuilt_cases["cases"], smoke["workerInstanceIds"])
    roi["medianOfferIntervalUs"] = median(offer_interval)
    payloads["roi.json"] = json_bytes(roi)

    plan = {key: source[key] for key in ("windowUs", "ttftUs", "meanItlUs", "responseUs",
                                         "allocatedGpuCount", "gpuCount", "concurrency")}
    plan.update(schemaVersion=1, kind="gb300-trtllm-prefill-overlap-plan", requests=requests,
                model=receipt["model"], containerImage=receipt["containerImage"],
                tensorrtLlmVersion=receipt["tensorrtLlmVersion"], modelConfigSha256=receipt["modelConfigSha256"],
                sourcePlanSha256=source_digest, referenceSlurmJobId="4083234",
                referenceReceiptSha256=sha256(raw_receipt), referenceObservationsSha256=receipt["observationsSha256"],
                configSha256=configs_sha, modeOrder=["A1", "B1", "B2", "A2"],
                modes={"A": "non_overlap", "B": "overlap"}, workerGpuOrdinal=smoke["workerGpuOrdinal"],
                policy={"warmupRequests": 8, "minimumExactSloGain": 36, "maximumItlP95RegressionUs": 1000,
                        "minimumPrefillIterations": 32, "minimumQueuedPrefillIterations": 10,
                        "engagementGuardUs": 500000, "maximumDispatchP95Us": 1000,
                        "maximumPairedDispatchP95JitterUs": 250})
    payloads["plan.json"] = json_bytes(plan)

    for name, data in payloads.items():
        path = STAGE / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"refusing to overwrite differing {name}")
        path.write_bytes(data)
    print(json.dumps({"planSha256": sha256(payloads["plan.json"]), "roleConfigsSha256": configs_sha,
                      "offers": len(requests), "referenceCases": len(keys), "roi": roi}, indent=2))


if __name__ == "__main__":
    main()
