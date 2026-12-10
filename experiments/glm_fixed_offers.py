"""Validate observed HTTP sends against a sealed GLM fixed-arrival workload."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from typing import NamedTuple
from zipfile import ZipFile

from dynosim.capture import json_bytes
from .audit_glm_c640 import PROFILE
from .glm_agentx_send_capture import KIND as JOURNAL_KIND, PHASE_KIND


PLAN_FILE = "fixed-offers.json"
MAX_SEND_TOLERANCE_NS = 10_000_000
PHASES = {"warmup", "profiling"}


class PlannedOffer(NamedTuple):
    phase: str
    scheduled_ns: int
    body_sha256: str
    conversation_id: str
    turn_index: int

    @property
    def native_key(self):
        return self.phase, self.conversation_id, self.turn_index


def read_plan(raw):
    plan = json.loads(raw)
    if (plan.get("schemaVersion"), plan.get("kind")) != (1, "glm-fixed-offer-plan"):
        raise ValueError("expected a GLM fixed-offer plan")
    tolerance = plan["sendToleranceNs"]
    if type(tolerance) is not int or not 0 < tolerance <= MAX_SEND_TOLERANCE_NS:
        raise ValueError("declare a positive send tolerance of at most 10 ms")
    offers = {}
    native_keys = set()
    for row in plan["offers"]:
        offer_id, phase, scheduled, digest = (row[key] for key in ("offerId", "phase", "scheduledNs", "bodySha256"))
        if (not isinstance(offer_id, str) or not offer_id or offer_id in offers or phase not in PHASES
                or type(scheduled) is not int or scheduled < 0 or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError("invalid or repeated planned offer")
        conversation = row.get("conversationId", offer_id)
        turn = row.get("turnIndex", 0)
        if (("conversationId" in row) != ("turnIndex" in row) or not isinstance(conversation, str) or not conversation
                or type(turn) is not int or turn < 0):
            raise ValueError("specify both a valid conversation ID and turn index for an explicit turn")
        offer = PlannedOffer(phase, scheduled, digest, conversation, turn)
        if offer.native_key in native_keys:
            raise ValueError("the fixed plan repeats a conversation turn in the same phase")
        native_keys.add(offer.native_key)
        offers[offer_id] = offer
    if not any(offer.phase == "profiling" for offer in offers.values()):
        raise ValueError("the offer plan needs at least one measured request")
    return sha256(raw).hexdigest(), tolerance, offers


def sealed_plan(packet, manifest):
    digest = manifest.get("fileSha256", {}).get(PLAN_FILE)
    if digest is None:
        return None
    plan = read_plan((packet / PLAN_FILE).read_bytes())
    if plan[0] != digest:
        raise ValueError("the fixed-offer plan differs from the sealed packet")
    return plan


def profile_metadata(client):
    with ZipFile(client) as archive, archive.open(PROFILE) as profile:
        for line in profile:
            yield json.loads(line)["metadata"]


def native_key(meta):
    turn = meta.get("turn_index")
    conversation = meta.get("conversation_id")
    if type(turn) is not int or turn < 0 or not isinstance(conversation, str) or not conversation:
        raise ValueError("the native profile is missing a valid conversation and turn")
    return meta["benchmark_phase"], conversation, turn


def audit_profile_turns(client):
    """Measure observed continuation gaps by execution, including reused conversation IDs."""
    executions = defaultdict(list)
    planned_keys = Counter()
    for meta in profile_metadata(client):
        if meta["benchmark_phase"] != "profiling" or meta["was_cancelled"] or meta["context_overflow_skip"]:
            continue
        _, conversation, turn = native_key(meta)
        execution, start, end = (meta[key] for key in ("x_correlation_id", "request_start_ns", "request_end_ns"))
        if not isinstance(execution, str) or not execution or type(start) is not int or type(end) is not int or start > end:
            raise ValueError("the archived profile lacks a valid execution ID or request boundaries")
        executions[execution].append((turn, start, end, conversation))
        planned_keys[conversation, turn] += 1

    adjacent = 0
    gaps = dict.fromkeys((10, 50, 100, 240), 0)
    for turns in executions.values():
        if len({row[0] for row in turns}) != len(turns) or len({row[3] for row in turns}) != 1:
            raise ValueError("the archived correlation ID mixes conversations or repeats a turn")
        turns.sort()
        for (previous, _, end, _), (turn, start, _, _) in zip(turns, turns[1:]):
            if turn != previous + 1:
                continue
            gap = start - end
            if gap < 0:
                raise ValueError("an archived continuation starts before its predecessor completed")
            adjacent += 1
            for milliseconds in gaps:
                gaps[milliseconds] += gap < milliseconds * 1_000_000

    with client.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    timed = planned_keys.total()
    return {"clientExportSha256": digest, "timedTurns": timed, "correlationIds": len(executions),
            "continuations": sum(count for (_, turn), count in planned_keys.items() if turn > 0),
            "duplicateConversationAndTurnKeys": timed - len(planned_keys), "adjacentObservedTurns": adjacent,
            "gapsBelowMs": {str(milliseconds): count for milliseconds, count in gaps.items()}}


def normalize_journals(plan, journals, client, job_id, schedule_origin_ns=None):
    """Join each captured body to its native phase, conversation and turn."""
    plan_digest, _, offers = plan
    by_turn = {offer.native_key: offer_id for offer_id, offer in offers.items()}
    request_to_offer = {}
    for meta in profile_metadata(client):
        offer_id = by_turn.pop(native_key(meta), None)
        request_id = meta["x_request_id"]
        if offer_id is None or not isinstance(request_id, str) or not request_id or request_id in request_to_offer:
            raise ValueError("the native profile differs from the sealed conversation turn identities")
        request_to_offer[request_id] = offer_id

    sends = []
    seen = set()
    origins = {}
    for path in sorted(journals.glob("*.jsonl")):
        with path.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                if row["jobId"] != job_id:
                    raise ValueError("HTTP journal belongs to another Slurm job")
                if row["kind"] == PHASE_KIND:
                    phase = row["phase"]
                    if phase not in PHASES or phase in origins:
                        raise ValueError("HTTP journal has an unexpected or duplicate scheduler phase")
                    origins[phase] = row["originUnixNs"]
                    continue
                request_id = row["requestId"]
                offer_id = request_to_offer.pop(request_id, None)
                if row["kind"] != JOURNAL_KIND or offer_id is None or offer_id in seen:
                    raise ValueError("HTTP journal has a duplicate or unprofiled send")
                seen.add(offer_id)
                sends.append({"offerId": offer_id, "requestId": request_id,
                              "sentUnixNs": row["sentUnixNs"], "bodySha256": row["bodySha256"]})
    if by_turn or request_to_offer or seen != offers.keys():
        raise ValueError("HTTP journals and the native profile do not cover all sealed offers")
    if schedule_origin_ns is not None:
        if origins:
            raise ValueError("use the recorded native scheduler phase origins")
        clock = {"scheduleOriginUnixNs": schedule_origin_ns}
    else:
        clock = {"phaseOriginsUnixNs": origins}
        phase_origins(clock, offers)
    return {"schemaVersion": 1, "kind": "glm-observed-http-sends", "jobId": job_id, "planSha256": plan_digest,
            **clock, "sends": sorted(sends, key=lambda row: row["offerId"])}


def phase_origins(receipt, offers):
    phases = {offer.phase for offer in offers.values()}
    if "phaseOriginsUnixNs" in receipt:
        if "scheduleOriginUnixNs" in receipt:
            raise ValueError("conflicting schedule clock origins")
        origins = receipt["phaseOriginsUnixNs"]
    else:
        origins = dict.fromkeys(phases, receipt["scheduleOriginUnixNs"])
    if set(origins) != phases or any(type(ns) is not int or ns <= 0 for ns in origins.values()):
        raise ValueError("each sealed offer phase needs a measured clock origin")
    if "phaseOriginsUnixNs" in receipt and phases == PHASES and origins["warmup"] >= origins["profiling"]:
        raise ValueError("the profiling scheduler must start after warmup starts")
    return origins


def check_sends(plan, raw, client, job, allocation):
    """Bind exact serialized bodies and actual send times to native request records."""
    plan_digest, tolerance, offers = plan
    receipt = json.loads(raw)
    if (receipt.get("schemaVersion"), receipt.get("kind"), receipt.get("jobId"), receipt.get("planSha256")) != (
            1, "glm-observed-http-sends", job, plan_digest):
        raise ValueError("the observed HTTP sends belong to a different job or offer plan")
    start, end = allocation
    origins = phase_origins(receipt, offers)
    if any(not start <= origin < end for origin in origins.values()):
        raise ValueError("the offer schedule origin is outside the allocation")
    witnessed = set()
    sent_by_request = {}
    conversation_sends = defaultdict(list)
    max_deviation = 0
    for row in receipt["sends"]:
        offer_id, request_id = row["offerId"], row["requestId"]
        if (offer_id not in offers or offer_id in witnessed or not isinstance(request_id, str) or not request_id
                or request_id in sent_by_request):
            raise ValueError("unknown or duplicate logical offer or HTTP request ID")
        offer = offers[offer_id]
        if row["bodySha256"] != offer.body_sha256:
            raise ValueError(f"sent HTTP body differs from the sealed offer {offer_id}")
        sent = row["sentUnixNs"]
        if type(sent) is not int or not start <= sent <= end:
            raise ValueError("an HTTP send is outside the allocation")
        if ("phaseOriginsUnixNs" in receipt and offer.phase == "warmup"
                and "profiling" in origins and sent >= origins["profiling"]):
            raise ValueError("a warmup send occurred after profiling started")
        deviation = abs(sent - origins[offer.phase] - offer.scheduled_ns)
        if deviation > tolerance:
            raise ValueError(f"HTTP send missed its sealed arrival tolerance for {offer_id}")
        max_deviation = max(max_deviation, deviation)
        sent_by_request[request_id] = (offer.native_key, sent)
        conversation_sends[offer.phase, offer.conversation_id].append((offer.turn_index, offer.scheduled_ns, sent))
        witnessed.add(offer_id)
    if witnessed != offers.keys():
        raise ValueError("observed HTTP sends omit sealed offers")
    for conversation, turns in conversation_sends.items():
        turns.sort()
        for (_, previous_offset, previous_sent), (_, offset, sent) in zip(turns, turns[1:]):
            if previous_offset > offset or previous_sent >= sent:
                raise ValueError(f"HTTP sends violate the conversation turn order in {conversation}")

    for meta in profile_metadata(client):
        observation = sent_by_request.pop(meta["x_request_id"], None)
        began = meta.get("request_start_ns")
        if (observation is None or native_key(meta) != observation[0]
                or type(began) is not int or not start <= began <= observation[1]):
            raise ValueError("HTTP sends do not join one-to-one to the native profile, turn and client clock")
    if sent_by_request:
        raise ValueError("the native profile omits observed HTTP sends")
    return {"planSha256": plan_digest, "sendReceiptSha256": sha256(raw).hexdigest(), "matchedOffers": len(witnessed),
            "sendToleranceNs": tolerance, "maxSendDeviationNs": max_deviation}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "journals", "client", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--schedule-origin-ns", type=int, help="manual origin for a standalone transport fixture")
    args = parser.parse_args()
    manifest = json.loads((args.packet / "packet.json").read_bytes())
    plan = sealed_plan(args.packet, manifest)
    if plan is None:
        raise ValueError("the packet needs a sealed fixed-offer plan")
    receipt = normalize_journals(plan, args.journals, args.client, args.job_id, args.schedule_origin_ns)
    args.output.write_bytes(json_bytes(receipt))
