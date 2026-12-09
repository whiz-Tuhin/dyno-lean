"""Validate observed HTTP sends against a sealed GLM fixed-arrival workload."""

from hashlib import sha256
import json
import re
from zipfile import ZipFile

from .audit_glm_c640 import PROFILE


PLAN_FILE = "fixed-offers.json"
SEND_FILE = "observed-sends.json"
MAX_SEND_TOLERANCE_NS = 10_000_000
PHASES = {"warmup", "profiling"}


def read_plan(raw):
    plan = json.loads(raw)
    if (plan.get("schemaVersion"), plan.get("kind")) != (1, "glm-fixed-offer-plan"):
        raise ValueError("expected a GLM fixed-offer plan")
    tolerance = plan["sendToleranceNs"]
    if type(tolerance) is not int or not 0 < tolerance <= MAX_SEND_TOLERANCE_NS:
        raise ValueError("declare a positive send tolerance of at most 10 ms")
    offers = {}
    for row in plan["offers"]:
        offer_id, phase, scheduled, digest = (row[key] for key in ("offerId", "phase", "scheduledNs", "bodySha256"))
        if (not isinstance(offer_id, str) or not offer_id or offer_id in offers or phase not in PHASES
                or type(scheduled) is not int or scheduled < 0 or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError("invalid or repeated planned offer")
        offers[offer_id] = (phase, scheduled, digest)
    if not any(phase == "profiling" for phase, _, _ in offers.values()):
        raise ValueError("the offer plan needs at least one measured request")
    return sha256(raw).hexdigest(), tolerance, offers


def check_sends(plan, raw, client, job, allocation):
    """Bind exact serialized bodies and actual send times to native request records."""
    plan_digest, tolerance, offers = plan
    receipt = json.loads(raw)
    if (receipt.get("schemaVersion"), receipt.get("kind"), receipt.get("jobId"), receipt.get("planSha256")) != (
            1, "glm-observed-http-sends", job, plan_digest):
        raise ValueError("the observed HTTP sends belong to a different job or offer plan")
    start, end = allocation
    origin = receipt["scheduleOriginUnixNs"]
    if type(origin) is not int or not start <= origin < end:
        raise ValueError("the offer schedule origin is outside the allocation")
    witnessed = set()
    sent_by_request = {}
    max_deviation = 0
    for row in receipt["sends"]:
        offer_id, request_id = row["offerId"], row["requestId"]
        if (offer_id not in offers or offer_id in witnessed or not isinstance(request_id, str) or not request_id
                or request_id in sent_by_request):
            raise ValueError("unknown or duplicate logical offer or HTTP request ID")
        phase, scheduled, digest = offers[offer_id]
        if row["bodySha256"] != digest:
            raise ValueError(f"sent HTTP body differs from the sealed offer {offer_id}")
        sent = row["sentUnixNs"]
        if type(sent) is not int or not start <= sent <= end:
            raise ValueError("an HTTP send is outside the allocation")
        deviation = abs(sent - origin - scheduled)
        if deviation > tolerance:
            raise ValueError(f"HTTP send missed its sealed arrival tolerance for {offer_id}")
        max_deviation = max(max_deviation, deviation)
        sent_by_request[request_id] = (phase, sent)
        witnessed.add(offer_id)
    if witnessed != offers.keys():
        raise ValueError("observed HTTP sends omit sealed offers")

    with ZipFile(client) as archive, archive.open(PROFILE) as profile:
        for line in profile:
            meta = json.loads(line)["metadata"]
            observation = sent_by_request.pop(meta["x_request_id"], None)
            began = meta.get("request_start_ns")
            if (observation is None or meta["benchmark_phase"] != observation[0]
                    or type(began) is not int or not start <= began <= observation[1]):
                raise ValueError("HTTP sends do not join one-to-one to the native profile, phase and client clock")
    if sent_by_request:
        raise ValueError("the native profile omits observed HTTP sends")
    return {"planSha256": plan_digest, "sendReceiptSha256": sha256(raw).hexdigest(), "matchedOffers": len(witnessed),
            "sendToleranceNs": tolerance, "maxSendDeviationNs": max_deviation}
