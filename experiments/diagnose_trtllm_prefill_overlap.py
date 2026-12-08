"""Join the checked load captures to the same-node frontend events and isolated token reference."""
from collections import Counter, defaultdict
from datetime import UTC, datetime
import json
from math import ceil
from pathlib import Path
import re
from statistics import median

from dynosim.capture import json_bytes, sha256
from experiments.live_engine_codesign import request_body

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".lake/agent-campaign"
HERE = STATE / "scouting"
JOB = STATE / "gb300-trtllm-prefill-overlap/4083469"
CAPTURE = JOB / "captures"
REF = STATE / "gb300-trtllm-reference/4083234/captures/serve/reference-observations.jsonl"
PLAN = ROOT / ".lake/gb300-trtllm-overlap.NWN0DB/plan.json"
ORDER = ("A1", "B1", "B2", "A2")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RID = re.compile(r'x_request_id="([^"]+)"')
SEGMENTS = ("dispatchDelayUs", "dispatchToReceiptUs", "receiptToPrefillSelectUs",
            "prefillSelectToPrefillRouteTerminalUs", "prefillTerminalToDecodeSelectUs",
            "decodeSelectToFirstTokenUs", "firstToLastTokenUs", "arrivalToFirstTokenUs",
            "prefillSelectToWorkerIngressUs", "prefillIngressToSubmitUs", "prefillSubmitToWorkerTerminalUs",
            "prefillWorkerToRouteTerminalUs", "decodeSelectToWorkerIngressUs", "decodeIngressToSubmitUs",
            "decodeSubmitToFirstTokenUs")


def epoch_us(value):
    return int(value.timestamp()) * 1_000_000 + value.microsecond


def stats(data):
    ordered = sorted(data)
    return {"p50": median(ordered), "p95": ordered[ceil(len(data) * .95) - 1]} if ordered else None


def join_frontend(path, ids, workers):
    by_id = defaultdict(dict)
    for line in ANSI.sub("", path.read_text()).splitlines():
        rid = RID.search(line)
        if rid is None or rid[1] not in ids:
            continue
        ident = rid[1]
        if " request received " in line:
            by_id[ident]["dynamoId"] = re.search(r"request received request_id=([0-9a-f-]{36})", line)[1]
            event = "receive"
        elif " Selected worker " in line:
            role = re.search(r"worker_type=(prefill|decode)", line)[1]
            if f"worker_id={workers[role]} " not in line:
                raise ValueError("different worker selected in the loaded frontend ledger")
            event = role + "Select"
        elif " route request completed " in line:
            role = re.search(r"phase=(Prefill|Decode)", line)[1].lower()
            if f"worker_id={workers[role]} request.attempt=0 " not in line:
                raise ValueError("external retry or wrong role in route completion")
            if role == "prefill":
                by_id[ident]["prefillOverlapBlocks"] = int(re.search(r"overlap_blocks=(\d+)", line)[1])
            event = role + "End"
        elif " request completed " in line and "dynamo_llm::http::service::metrics" in line:
            by_id[ident]["reportedTtftUs"] = round(float(re.search(r'ttft_ms="([\d.]+)"', line)[1]) * 1000)
            event = "done"
        else:
            continue
        if event in by_id[ident]:
            raise ValueError(f"duplicate frontend event for {ident}")
        by_id[ident][event] = epoch_us(datetime.fromisoformat(line.split()[0]))
    return by_id


def join_worker(path, desired, worker):
    by_id = defaultdict(dict)
    for line in ANSI.sub("", path.read_text()).splitlines():
        if " Engine ID map: " in line:
            m = re.search(r"request_id=([0-9a-f-]{36}) trtllm_client_id=(\d+) disagg_request_id=(\d+)", line)
            if m is None or m[1] not in desired:
                continue
            ident = m[1]
            by_id[ident].update(clientId=int(m[2]), disaggId=int(m[3]))
            label = "submit"
        else:
            m = re.search(r' request (received|completed) request_id=([0-9a-f-]{36}) otel.kind="server"', line)
            if m is None or m[2] not in desired:
                continue
            label, ident = m[1], m[2]
            if not line.endswith(f"instance_id={worker}"):
                raise ValueError("unexpected worker instance in the serving ledger")
        if label in by_id[ident]:
            raise ValueError(f"duplicate worker event for {ident}")
        by_id[ident][label] = epoch_us(datetime.fromisoformat(line.split()[0]))
    assert by_id.keys() == desired
    assert len({row["clientId"] for row in by_id.values()}) == len(desired)
    return by_id


def main():
    plan_raw = PLAN.read_bytes()
    plan = json.loads(plan_raw)
    raw_launch = (CAPTURE / "launch.json").read_bytes()
    launch = json.loads(raw_launch)
    checked = json.loads((JOB / "checked/results.json").read_bytes())
    raw_ref = REF.read_bytes()
    assert (sha256(plan_raw) == checked["planSha256"] and sha256(raw_launch) == checked["nativeLaunchSha256"]
            and sha256(raw_ref) == checked["referenceObservationsSha256"])
    refs = {row["tokenSha256"]: row["tokenIds"] for row in map(json.loads, raw_ref.splitlines())}
    phase_inputs = {}
    by_phase = {}
    offers = {row["id"]: row for row in plan["requests"]}
    wrong = {}
    native = {}
    clock = {}
    by_key = defaultdict(list)
    for i, offer in enumerate(plan["requests"], start=1):
        by_key[(sha256(json_bytes(offer["prompt"])), offer["outputTokens"])].append((i, offer))
    for phase in ORDER:
        scope = CAPTURE / phase
        for name, digest in launch["phases"][phase].items():
            assert sha256((scope / name).read_bytes()) == digest, (phase, name)
        artifact = json.loads((scope / "capture.json").read_bytes())
        if artifact["planSha256"] != sha256(plan_raw) or len(artifact["outcomes"]) != len(offers):
            raise ValueError("capture scope differs from the 720-offer plan")
        by_id = join_frontend(scope / "frontend.log", offers, artifact["workerInstanceIds"])
        desired = {item["dynamoId"] for item in by_id.values()}
        assert len(desired) == len(offers)
        worker_logs = {role: join_worker(scope / (role + ".log"), desired, instance)
                       for role, instance in artifact["workerInstanceIds"].items()}
        origin = artifact["offeredUtcNs"] / 1000
        drift = (artifact["finishedUtcNs"] - artifact["offeredUtcNs"]
                 - (artifact["finishedMonotonicNs"] - artifact["offeredMonotonicNs"])) / 1000
        clock[phase] = drift
        phase_inputs[phase] = {name: launch["phases"][phase][name]
                               for name in ("capture.json", "frontend.log", "prefill.log", "decode.log",
                                            "native-prefill-iterations.jsonl")}
        by_phase[phase], wrong[phase] = {}, {}
        for obs, offer in zip(artifact["outcomes"], plan["requests"], strict=True):
            ident = obs["id"]
            arrival, dispatch, first, last = (obs[k] for k in ("arrivalUs", "dispatchDelayUs", "firstTokenUs", "lastTokenUs"))
            assert ident == offer["id"] and arrival == offer["arrivalUs"] and obs["status"] == "completed"
            assert sha256(json_bytes(obs["tokenIds"])) == obs["tokenSha256"]
            trace = by_id[ident]
            received, ps, pe, ds, de = (trace[k] - origin for k in
                                       ("receive", "prefillSelect", "prefillEnd", "decodeSelect", "decodeEnd"))
            # Decode route terminal covers the stream. The first-token segment stops at the client timestamp.
            if not arrival + dispatch <= received < ps <= pe <= ds <= first <= last:
                raise ValueError(f"inconsistent clock or unexpected route overlap for {phase} {ident}")
            pw = worker_logs["prefill"][trace["dynamoId"]]
            dw = worker_logs["decode"][trace["dynamoId"]]
            assert pw["disaggId"] != 0 and pw["disaggId"] == dw["disaggId"]
            pi, pq, pt = (pw[k] - origin for k in ("received", "submit", "completed"))
            di, dq = (dw[k] - origin for k in ("received", "submit"))
            assert ps <= pi <= pq <= pt <= pe and ds <= di <= dq <= first
            by_phase[phase][ident] = dict(zip(SEGMENTS, (
                dispatch, received - arrival - dispatch, ps - received, pe - ps, ds - pe,
                first - ds, last - first, first - arrival, pi - ps, pq - pi, pt - pq, pe - pt,
                di - ds, dq - di, first - dq,
            ), strict=True))
            by_phase[phase][ident].update(prefillOverlapBlocks=trace["prefillOverlapBlocks"],
                                         frontendTtftVsClientUs=(first - received) - trace["reportedTtftUs"],
                                         decodeTerminalAfterFirstUs=de - first,
                                         outputTokenSha256=obs["tokenSha256"])
            if obs["tokenSha256"] != offer["expectedTokenSha256"]:
                expected = refs[offer["expectedTokenSha256"]]
                wrong[phase][ident] = next(i for i, pair in enumerate(zip(expected, obs["tokenIds"], strict=True), 1)
                                           if pair[0] != pair[1])

        active = []
        for line in (scope / "native-prefill-iterations.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            when = epoch_us(datetime.strptime(row["timestamp"], "%m-%d-%Y %H:%M:%S.%f").replace(tzinfo=UTC))
            if origin + 500_000 <= when < origin + plan["windowUs"] - 500_000 and row["numCtxTokens"] > 0:
                active.append(row)
        native[phase] = {key: stats([row[key] for row in active if row[key] is not None]) for key in (
            "numCtxTokens", "numQueuedContextRequests", "hostStepTimeMS", "gpuForwardTimeMS")}

    common = set(offers).difference(*(set(ledger) for ledger in wrong.values()))
    diagnostics = {}
    for phase in ORDER:
        phase_rows = by_phase[phase]
        diagnostics[phase] = {
            "commonExact": {key: stats([phase_rows[x][key] for x in common]) for key in SEGMENTS},
            "routerPrefillOverlapBlocks": dict(Counter(item["prefillOverlapBlocks"] for item in phase_rows.values())),
            "clientMinusFrontendTtftUs": stats([item["frontendTtftVsClientUs"] for item in phase_rows.values()]),
            "decodeTerminalAfterFirstUs": stats([item["decodeTerminalAfterFirstUs"] for item in phase_rows.values()]),
            "ttftP95PerArrivalQuarterUs": [
                stats([phase_rows[x]["arrivalToFirstTokenUs"] for x in common
                       if 2_500_000 * i <= offers[x]["arrivalUs"] < 2_500_000 * (i + 1)])["p95"]
                for i in range(4)
            ],
            "nativePrefill": native[phase],
        }
    paired = {f"{b}-{a}": {
        key: stats([by_phase[b][ident][key] - by_phase[a][ident][key] for ident in common])
        for key in SEGMENTS
    } for a, b in (("A1", "B1"), ("A2", "B2"), ("A1", "A2"), ("B1", "B2"))}
    pairs = []
    for (key, cap), members in by_key.items():
        all_ids = {offer["id"] for _, offer in members}
        if not any(all_ids.intersection(member) for member in wrong.values()):
            continue
        bodies = {sha256(request_body(plan["model"], offer)) for _, offer in members}
        assert len(bodies) == 1
        pairs.append({"promptSha256": key, "outputCap": cap, "requestBodySha256": bodies.pop(),
                      "sourceCaseId": members[0][1]["id"], "inputTokens": len(members[0][1]["prompt"]),
                      "offersPerArm": len(members), "allPositions": [i for i, _ in members],
                      "mismatches": {phase: [
                          {"offerOrdinal": i, "id": offer["id"], "arrivalUs": offer["arrivalUs"],
                           "firstDifferingToken": wrong[phase][offer["id"]],
                           "observedTokenSha256": by_phase[phase][offer["id"]]["outputTokenSha256"],
                           "expectedTokenSha256": offer["expectedTokenSha256"],
                           "routerPrefillOverlapBlocks": by_phase[phase][offer["id"]]["prefillOverlapBlocks"]}
                          for i, offer in members if offer["id"] in wrong[phase]
                      ] for phase in ORDER}})
    result = {"jobId": "4083469", "planSha256": sha256(plan_raw), "launchSha256": sha256(raw_launch),
              "referenceObservationsSha256": sha256(raw_ref), "phaseEvidence": phase_inputs,
              "wallVsMonotonicDriftUs": clock, "commonExactRequests": len(common),
              "allFrontendJoinsPerArm": len(offers), "diagnostics": diagnostics,
              "pairedRequestDeltas": paired, "variantCases": pairs}
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / "2026-12-07-gb300-trtllm-4083469-analysis.json").write_bytes(json_bytes(result))


if __name__ == "__main__":
    main()
