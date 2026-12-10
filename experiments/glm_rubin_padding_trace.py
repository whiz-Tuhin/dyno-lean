"""Bind each rank's observed forward to the checked decode intake windows."""

from collections import defaultdict
import json
from statistics import median

from .audit_glm_c640 import check
from .check_glm_first_token_tap import receive_stage_key
from .check_glm_prefill_trace import read_events
from .glm_rubin_handoff_load import ORDERS, PADDING_ELISION_ARMS, arm_order, verify
from .glm_rubin_model_token_smoke import TRACE_FILES


def checked_intake_windows(events, capture, checked_blocks):
    received = {row["traceparent"].split("-")[1]: row for row in events if row["event"] == "firstTokenHandoffReceive"}
    imports = {(row["scope"], row["clientId"], row["clock"]): row for row in events if row["event"] == "firstTokenImport"}
    activations = defaultdict(list)
    for row in events:
        if row["event"] == "firstTokenGenActivated":
            activations[receive_stage_key(row)].append(row["timestampNs"])

    offers = []
    last_import = 0
    for captured, checked in zip(capture["blocks"], checked_blocks, strict=True):
        by_offer = {row["offerId"]: row for row in checked["leanVerdict"]["details"]["beforePostIntervalsNs"]}
        for offer in captured["offers"]:
            recv = received[offer["traceId"]]
            imported = imports[recv["scope"], recv["clientId"], recv["clock"]]
            last_import = max(last_import, imported["timestampNs"])
            activated, = activations[receive_stage_key(imported)]
            if activated - recv["timestampNs"] != by_offer[offer["requestId"]]["receiveToActivation"]:
                raise ValueError("the absolute decoder intake interval does not match the checked attempt")
            offers.append({"offerId": offer["requestId"], "load": captured["mode"], "clock": recv["clock"],
                           "receivedNs": recv["timestampNs"], "activatedNs": activated})
    warmup = [received[offer["traceId"]]["timestampNs"] for block in capture.get("warmupBlocks", ())
              for offer in block["offers"]]
    return offers, min(warmup, default=min(offer["receivedNs"] for offer in offers)), last_import


def padding_witness(events, capture, checked_blocks):
    return forward_witness(events, *checked_intake_windows(events, capture, checked_blocks))


def forward_witness(events, offers, run_start, last_import):
    clock, = {offer["clock"] for offer in offers}
    first = min(offer["receivedNs"] for offer in offers)
    last = max(offer["activatedNs"] for offer in offers)

    pending = {}
    passes = defaultdict(list)
    for row in events:
        event = row["event"]
        if event not in ("adpForwardStart", "adpForwardPassEnd") or row["clock"] != clock:
            continue
        key = (row["scope"], row["pid"], row["processEpoch"], row["rank"], row["iteration"])
        at = row["timestampNs"]
        if event == "adpForwardStart":
            if key in pending:
                raise ValueError("duplicate open forward on a decode rank")
            pending[key] = row
            continue
        start = pending.pop(key, None)
        if at < run_start or (start is not None and start["timestampNs"] > last_import):
            continue
        if start is None or row["world"] != 2 or start["world"] != 2:
            if at <= last or start is not None:
                raise ValueError("a measured forward lacks its paired rank-local start or uses another topology")
            continue
        passes[row["iteration"]].append({"rank": row["rank"], "clock": clock, "startedNs": start["timestampNs"],
                                         "passEndedNs": at, "rows": start["rows"], "realRows": start["realRows"]})
    if any(run_start <= row["timestampNs"] <= last for row in pending.values()):
        raise ValueError("a measured forward is missing its rank-local pass end")
    passes = {iteration: rows for iteration, rows in passes.items()
              if any(row["startedNs"] < last and row["passEndedNs"] > first for row in rows)}
    return {"schemaVersion": 1, "kind": "glm-adp-padding-trace", "clock": clock, "world": 2, "offers": offers,
            "passes": [{"iteration": iteration, "ranks": sorted(rows, key=lambda row: row["rank"])}
                       for iteration, rows in sorted(passes.items())]}


def verify_padding_trace(directory, sidecar, lean):
    timing = verify(directory, sidecar, lean, receive_stages=True, require_local_ready=True, handoff_phases=True)
    outcome = {**timing, "kind": "glm-rubin-padding-trace", "status": "inconclusive",
               "scope": "Stock two-rank Rubin decode forward overlap with checked intake windows"}
    if timing["status"] != "timing_checked":
        return outcome
    capture = json.loads((directory / "capture.json").read_bytes())["arms"]
    events = list(read_events((directory / TRACE_FILES[1],)))
    try:
        witness = padding_witness(events, capture, timing["blocks"])
    except (KeyError, ValueError) as error:
        outcome["paddingCaptureError"] = str(error)
        return outcome
    verdict = check(lean, witness, ("accepted", "rejected"), command="check-glm-adp-padding")
    outcome["paddingLeanVerdict"] = verdict
    if verdict["status"] == "accepted":
        outcome["status"] = "timing_checked"
        outcome["paddingMedianOverlapNs"] = {mode: median(row["paddingOnlyOverlapNs"] for row in verdict["details"]["offers"]
                                                           if row["load"] == mode) for mode in ("serial", "burst")}
    return outcome


def trial_votes(events):
    def executor_pass(row):
        return row["scope"], row["pid"], row["processEpoch"], row["rank"], row["iteration"]

    starts, ends, votes = {}, {}, {}
    destinations = {"adpForwardStart": starts, "adpForwardPassEnd": ends, "adpElisionVote": votes}
    for row in events:
        if row["event"] not in destinations:
            continue
        table = destinations[row["event"]]
        key = executor_pass(row)
        if key in table:
            raise ValueError("duplicate forward or elision vote on a rank and iteration")
        table[key] = row

    by_arm = defaultdict(lambda: defaultdict(list))
    for key, row in votes.items():
        start, end = starts.get(key), ends.get(key)
        if (row["world"] != 2 or not row["arm"]
                or (row["skipped"] and (start is not None or end is not None))
                or (not row["skipped"] and (start is None or end is None or start["world"] != 2 or end["world"] != 2
                    or start["clock"] != row["clock"] or end["clock"] != row["clock"]))):
            raise ValueError("the elision vote disagrees with the observed native forward")
        forward = None if start is None else {
            "rank": start["rank"], "clock": start["clock"], "startedNs": start["timestampNs"],
            "passEndedNs": end["timestampNs"], "rows": start["rows"], "realRows": start["realRows"]}
        by_arm[row["arm"]][row["iteration"]].append({
            "rank": row["rank"], "skipped": row["skipped"], "clock": row["clock"], "timeNs": row["timestampNs"],
            "state": row["state"], "forward": forward})
    return {code: [{"iteration": iteration, "ranks": sorted(ranks, key=lambda rank: rank["rank"])}
                   for iteration, ranks in sorted(by_iteration.items())]
            for code, by_iteration in by_arm.items()}


def verify_padding_elision(directory, sidecar, lean):
    block_group = "paddingElisionArms"
    capture = json.loads((directory / "capture.json").read_bytes())["arms"][block_group]
    arms = {arm: verify(directory, sidecar, lean, handoff_phases=True, receive_stages=True,
                        require_local_ready=True, arm=arm, arm_group=block_group) for arm in PADDING_ELISION_ARMS}
    result = {"kind": "glm-rubin-padding-elision", "slurmJobId": arms["stock"]["slurmJobId"],
              "scope": "Matched two-rank padding skip on one warmed GLM Rubin tray",
              "criteria": {"minimumBurstP90SavingsNs": 25_000_000, "maximumSerialP90RegressionNs": 10_000_000,
                           "maximumResponseP90RegressionNs": 15_000_000},
              "arms": arms, "status": "inconclusive", "pairs": []}
    if any(arm["status"] != "timing_checked" for arm in arms.values()):
        return result
    events = list(read_events((directory / TRACE_FILES[1],)))
    votes = trial_votes(events)
    intake = {arm: {offer["offerId"]: offer for offer in checked_intake_windows(
        events, capture[arm], arms[arm]["blocks"])[0]} for arm in PADDING_ELISION_ARMS}
    for index, mode in enumerate(ORDERS):
        order = arm_order(index, PADDING_ELISION_ARMS)
        first, second = (capture[arm]["blocks"][index]["offers"] for arm in order)
        if max(row["terminalNs"] for row in first) >= min(row["sendNs"] for row in second):
            raise ValueError("the padding elision trial ran in the wrong order or overlapped")
        pair = {"load": mode, "order": list(order)}
        for arm in PADDING_ELISION_ARMS:
            block = arms[arm]["blocks"][index]
            block_intake = [intake[arm][offer["requestId"]] for offer in capture[arm]["blocks"][index]["offers"]]
            clock, = {offer["clock"] for offer in block_intake}
            arm_code = 4 * (index + 1) + int(arm == "skip")
            pair[arm] = {"firstTokenP90Ns": block["clientFirstContentNs"]["p90Ns"],
                         "responseP90Ns": block["responseNs"]["p90Ns"], "clock": clock,
                         "intake": block_intake, "votes": votes.get(arm_code, [])}
        result["pairs"].append(pair)
    decision = check(lean, {"schemaVersion": 1, "kind": "glm-adp-elision-trial", "pairs": result["pairs"]},
                     ("accepted", "inconclusive", "rejected"), command="check-glm-adp-elision-trial")
    if decision["reason"] == "invalid_adp_elision_trial":
        raise ValueError("the padding elision comparison failed its request and rank evidence rules")
    statuses = {"accepted": "qualified_diagnostic_gain", "rejected": "threshold_missed", "inconclusive": "not_engaged"}
    return {**result, "status": statuses[decision["status"]], "leanVerdict": decision}
