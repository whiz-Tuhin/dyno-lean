"""Join the pinned worker and EngineCore handoff timestamps to client offers."""

import json
from pathlib import Path
from statistics import mean, median
import subprocess

from dynosim.capture import json_bytes, sha256
from .check_handoff_isolation import frontend_trace
from .vllm_passive_handoff import FILE


BOUNDARIES = (
    ("arrivalToPublishMs", "arrivalNs", "publishedNs"),
    ("publishToConsumeMs", "publishedNs", "consumedNs"),
    ("consumeToSubmitMs", "consumedNs", "submittedNs"),
    ("submitToFirstTokenMs", "submittedNs", "firstTokenNs"),
    ("arrivalToFirstTokenMs", "arrivalNs", "firstTokenNs"),
)
FORWARD_BOUNDARIES = (
    ("submitToForwardStartMs", "submitted", "forwardStart"),
    ("gpuForwardMs", "forwardStart", "forwardEnd"),
    ("forwardEndToFirstTokenMs", "forwardEnd", "firstToken"),
)
OUTPUT_BOUNDARIES = (
    ("forwardEndToCopyReadyMs", "forwardEnd", "copyReady"),
    ("copyReadyToRetrievedMs", "copyReady", "retrieved"),
    ("retrievedToQueuedMs", "retrieved", "queued"),
    ("engineQueueToSocketMs", "queued", "socket"),
    ("socketToFirstTokenMs", "socket", "firstToken"),
)
MAX_BRACKET_NS = 500_000
EVENT_MARGIN_NS = 10_000


def forward_clock(trace: dict):
    start_lo, start_hi = trace["clockStartNs"]
    end_lo, end_hi = trace["clockEndNs"]
    elapsed = trace["deviceElapsedNs"]
    if (trace["invalid"] is not False or not 0 < start_lo <= start_hi < end_lo <= end_hi
            or max(start_hi - start_lo, end_hi - end_lo) > MAX_BRACKET_NS
            or not 0 < elapsed < 30_000_000_000 or abs(end_lo - start_lo - elapsed) * 1000 > elapsed):
        raise ValueError("forward events have no valid pair of host clock anchors")

    def map_to_host(offset: int) -> tuple[int, int]:
        low = start_lo + (end_lo - start_lo) * offset // elapsed
        high = start_hi + ((end_hi - start_hi) * offset + elapsed - 1) // elapsed
        return low - EVENT_MARGIN_NS, high + EVENT_MARGIN_NS

    return map_to_host


def forward_bounds(trace: dict) -> dict:
    map_to_host = forward_clock(trace)
    elapsed = trace["deviceElapsedNs"]
    attempts = {}
    last_pass = 0
    last_end = 0
    for batch in trace["batches"]:
        begin, end = batch["startOffsetNs"], batch["endOffsetNs"]
        ids = batch["attemptIds"]
        if (not last_end <= begin < end < elapsed or not last_pass < batch["pass"]
                or not 0 < len(set(ids)) == len(ids) <= batch["batchSize"] <= 32
                or batch["mode"] not in {"FULL", "PIECEWISE", "EAGER"} or attempts.keys() & set(ids)):
            raise ValueError("duplicate, unordered or invalid first-forward batch")
        last_pass, last_end = batch["pass"], end
        bounds = {"forwardStart": map_to_host(begin), "forwardEnd": map_to_host(end)}
        attempts.update({key: (batch["pass"], bounds) for key in ids})
    return attempts


def output_bounds(row: dict, source: dict, map_to_host, expected_token: int, elapsed: int) -> None:
    offset = source["copyOffsetNs"]
    if source["tokenId"] != expected_token or not 0 < offset < elapsed:
        raise ValueError("output copy did not carry the first observed token in the anchored window")
    low, high = map_to_host(offset)
    copy_ready = max(low, source["copyBeginNs"], row["forwardEnd"][0]), min(high, source["waitEndNs"])
    row["outputTiming"] = {"copyLowerNs": copy_ready[0], "copyUpperNs": copy_ready[1], **{key: source[key]
        for key in ("producerPass", "resultPass", "copyBeginNs", "waitStartNs", "waitEndNs", "retrievedNs",
                    "schedulerNs", "queuedNs", "socketNs")}}
    row.update(copyReady=copy_ready, **{edge: (source[edge + "Ns"], source[edge + "Ns"])
                                      for edge in ("retrieved", "queued", "socket")})


def check_phase(directory: Path, plan: dict, order: list[str], launch: dict, output: Path, checker: Path) -> dict:
    samples = {}
    offers = {row["id"]: row for row in plan["requests"]}
    for arm in order:
        source = directory / arm
        raw = (source / FILE).read_bytes()
        if sha256(raw) != launch["arms"][arm]["files"][FILE]:
            raise ValueError("passive trace differs from the sealed launch")
        trace = json.loads(raw)
        client = json.loads((source / "capture.json").read_bytes())
        gate = json.loads((source / "early-receive-before.json").read_bytes())
        if (trace["kind"] != "passive-handoff" or trace["schemaVersion"] != 1
                or trace["overflow"] is not False or trace["enginePid"] != gate["enginePid"]
                or trace["clockDomain"] != client["clockDomain"]):
            raise ValueError("passive handoff requires the same clock and decode worker")
        forward = plan.get("earlyReceiveForwardRunnerSha256")
        if ("gpuForward" in trace) != bool(forward):
            raise ValueError("capture does not match the sealed forward timing mode")
        events = forward_bounds(trace["gpuForward"]) if forward else {}
        output_trace = trace.get("gpuForward", {}).get("firstOutput")
        if bool(output_trace) != bool(plan.get("earlyReceiveFirstOutputSha256")):
            raise ValueError("capture does not match the sealed output timing mode")
        native_outputs = {}
        if output_trace is not None:
            if output_trace["invalid"] is not False:
                raise ValueError("native first output trace has mismatched attempts or tokens")
            map_to_host = forward_clock(trace["gpuForward"])
            native_outputs = output_trace["rows"]
        origin = client["originMonotonicNs"]
        completed = {row["id"]: row for row in client["outcomes"]
                     if row["status"] == "completed" and row["tokenSha256"] == offers[row["id"]]["expectedTokenSha256"]}
        frontend, _ = frontend_trace(source / "frontend-request", {key: offers[key] for key in completed})
        context_to_offer = {row["request_id"]: key for key, row in frontend.items()}
        if len(context_to_offer) != len(frontend):
            raise ValueError("multiple offers share a frontend request")
        joined = {}
        for attempt, row in trace["rows"].items():
            key = context_to_offer.get(row["dynamoId"])
            if key is None or "submittedNs" not in row:
                continue
            if key in joined:
                raise ValueError("multiple completed attempts for the same offer")
            client_row = completed[key]
            joined[key] = {"offerId": key, "attemptId": attempt,
                           "arrivalNs": origin + client_row["arrivalUs"] * 1000,
                           "firstTokenNs": origin + client_row["firstTokenUs"] * 1000,
                           **{name: row[name] for name in
                              ("publishedNs", "consumedNs", "submittedNs", "publishedPass", "consumedPass", "submittedPass")}}
        forward_offers = 0
        output_offers = 0
        for row in joined.values():
            if row["attemptId"] not in events:
                continue
            pass_id, bounds = events[row["attemptId"]]
            if pass_id != row["submittedPass"]:
                raise ValueError("forward event corresponds to a different submit pass")
            submitted, first_token = row["submittedNs"], row["firstTokenNs"]
            for edge, (lower, upper) in bounds.items():
                lower, upper = max(lower, submitted), min(upper, first_token)
                if lower > upper:
                    raise ValueError("first forward is outside the observed host timeline")
                row[edge] = lower, upper
            row.update(submitted=(submitted, submitted), firstToken=(first_token, first_token))
            row["forwardTiming"] = {"pass": pass_id, "startLowerNs": row["forwardStart"][0],
                                    "startUpperNs": row["forwardStart"][1], "endLowerNs": row["forwardEnd"][0],
                                    "endUpperNs": row["forwardEnd"][1]}
            forward_offers += 1
            if native := native_outputs.get(row["attemptId"]):
                output_bounds(row, native, map_to_host, completed[row["offerId"]]["tokenIds"][0],
                              trace["gpuForward"]["deviceElapsedNs"])
                output_offers += 1
        expected = output / f"{arm}-handoff-workload.json"
        expected.write_bytes(json_bytes({"schemaVersion": 1, "kind": "passive-handoff-workload",
                                         "offerIds": [key for key in offers if key in joined]}))
        observed = output / f"{arm}-handoff-observations.json"
        observed.write_bytes(json_bytes({"schemaVersion": 1, "kind": "passive-handoff-observations",
                                         "samples": [joined[key] for key in offers if key in joined]}))
        checked = subprocess.run([checker, "check-passive-handoff", expected, observed], capture_output=True, timeout=30)
        verdict = json.loads(checked.stdout)
        details = verdict.get("details", {})
        if (checked.returncode or details.get("checkedOffers") != len(joined)
                or details.get("checkedForwardOffers", 0) != forward_offers
                or details.get("checkedOutputOffers", 0) != output_offers):
            raise ValueError(f"Lean rejected the passive handoff timeline for {arm}")
        samples[arm] = joined
    return samples


def timing_change(base, change, matched, boundaries):
    intervals = {}
    if matched:
        for name, start, end in boundaries:
            low = mean((change[key][end][0] - change[key][start][1])
                       - (base[key][end][1] - base[key][start][0]) for key in matched)
            high = mean((change[key][end][1] - change[key][start][0])
                        - (base[key][end][0] - base[key][start][1]) for key in matched)
            intervals[name] = [round(low / 1_000_000, 4), round(high / 1_000_000, 4)]
    return intervals


def output_arm_summary(rows):
    first_forward = 0
    ready_before_wait = 0
    wait_bounds = []
    for row in rows:
        timing = row["outputTiming"]
        first_forward += timing["producerPass"] == row["submittedPass"]
        low, high = row["copyReady"]
        wait_start = timing["waitStartNs"]
        ready_before_wait += high <= wait_start
        wait_bounds.append((wait_start - high, wait_start - low))
    intervals = [round(mean(bound) / 1_000_000, 4) for bound in zip(*wait_bounds)]
    return {"firstTokenFromInitialForward": first_forward, "copyReadyBeforeWait": ready_before_wait,
            "meanCopyReadyToWaitMs": intervals}


def compare_pairs(samples: dict, pairs: tuple, offered: int, *, forward_events: bool = False,
                  output_events: bool = False) -> list[dict]:
    results = []
    for baseline, candidate in pairs:
        base, change = samples[baseline], samples[candidate]
        common = base.keys() & change.keys()
        deltas = {}
        if common:
            for name, start, end in BOUNDARIES:
                values = [(change[key][end] - change[key][start]) - (base[key][end] - base[key][start]) for key in common]
                deltas[name] = {"mean": round(mean(values) / 1_000_000, 4),
                                "median": round(median(values) / 1_000_000, 4)}
        passes = [change[key]["submittedPass"] - change[key]["publishedPass"]
                  - base[key]["submittedPass"] + base[key]["publishedPass"] for key in common]
        row = {"baseline": baseline, "candidate": candidate, "commonOffers": len(common),
                        "coverageClear": len(common) * 10 >= offered * 9, "pairedChangeMs": deltas,
                        "offersWithFewerPasses": sum(value < 0 for value in passes),
                        "offersWithMorePasses": sum(value > 0 for value in passes)}
        if forward_events:
            matched = [key for key in sorted(common) if "forwardStart" in base[key] and "forwardStart" in change[key]]
            row["forwardEvents"] = {"commonOffers": len(matched), "coverageClear": len(matched) * 10 >= offered * 9,
                                    "meanPairedBoundsMs": timing_change(base, change, matched, FORWARD_BOUNDARIES)}
        if output_events:
            matched = [key for key in sorted(common) if "outputTiming" in base[key] and "outputTiming" in change[key]]
            row["outputEvents"] = {"commonOffers": len(matched), "coverageClear": len(matched) * 10 >= offered * 9,
                                   "meanPairedBoundsMs": timing_change(base, change, matched, OUTPUT_BOUNDARIES),
                                   "arms": {name: output_arm_summary(samples[name][key] for key in matched)
                                            for name in (baseline, candidate)}}
        results.append(row)
    return results
