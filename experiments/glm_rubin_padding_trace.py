"""Bind each rank's observed forward to the checked decode intake windows."""

from collections import defaultdict
import json
from statistics import median

from .audit_glm_c640 import check
from .check_glm_first_token_tap import receive_stage_key
from .check_glm_prefill_trace import read_events
from .glm_rubin_handoff_load import verify
from .glm_rubin_model_token_smoke import TRACE_FILES


def padding_witness(events, capture, checked_blocks):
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
    clock, = {offer["clock"] for offer in offers}
    first = min(offer["receivedNs"] for offer in offers)
    last = max(offer["activatedNs"] for offer in offers)
    warmup = [received[offer["traceId"]]["timestampNs"] for block in capture.get("warmupBlocks", ())
              for offer in block["offers"]]
    run_start = min(warmup, default=first)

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
