"""Join the single-device, one-token-per-forward short graph diagnostic.

Select the complete paired offer set and its tail cohort before inspecting these
probe timings. The caller checks the sealed workload, run factors, and trace
integrity. The comparison measures gaps within each clock. Their offsets cancel,
and the error bounds supplied by the caller must cover clock rate and timestamp
uncertainty. Reported bounds describe the observed sample, with no inference
about uninstrumented throughput or a change in the marginal p95.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from dynosim.capture import json_bytes, sha256


REFERENCE_JOBS = {"abba": "4093529", "baab": "4093531"}
REFERENCE_PREFIX = "gb300-early-receive-qwen8b-isolated-graph-"
MAX_HOST_CLOCK_ENVELOPE_US = 250


def freeze_tail_offers(state: Path, results: Path, offered_ids: Sequence[str]) -> dict:
    """Select the slowest 5% by mean ITL across the four archived eager controls."""
    offered = set(offered_ids)
    if len(offered_ids) != 240 or len(offered) != len(offered_ids):
        raise ValueError("the short graph attribution needs the same 240 sealed offers")
    durations = {offer: [] for offer in offered_ids}
    source = []
    for order, job in REFERENCE_JOBS.items():
        name = f"{REFERENCE_PREFIX}{order}"
        evidence = (results / f"{name}-{job}.json").read_bytes()
        verified = json.loads(evidence)
        calibration = state / name / job / "captures" / "arms" / "calibration"
        launch_raw = (calibration / "launch-receipt.json").read_bytes()
        launch = json.loads(launch_raw)
        plan_sha = verified["planSha256"]
        if (verified["slurmJobId"] != job or not verified["qualityClear"]
                or verified["sequence"] != order or launch["planSha256"] != plan_sha
                or sha256(launch_raw) != verified["calibration"]["gb300"]["launchSha256"]):
            raise ValueError("the calibration launch differs from the checked short graph evidence")
        for arm in ("baseline", "routerOnly"):
            data = (calibration / arm / "capture.json").read_bytes()
            recorded = launch["arms"][arm]["files"]["capture.json"]
            capture = json.loads(data)
            rows = capture["outcomes"]
            if (sha256(data) != recorded or capture["arm"] != arm or capture["planSha256"] != plan_sha
                    or len(rows) != len(offered) or {row["id"] for row in rows} != offered):
                raise ValueError("the eager control does not match the sealed offers")
            for row in rows:
                if (row["status"] != "completed" or row["outputTokens"] != 8 or row["emittedTokens"] != 8
                        or not row["arrivalUs"] <= row["firstTokenUs"] <= row["lastTokenUs"] <= row["terminalUs"]):
                    raise ValueError("the reference controls must have complete ordered eight-token responses")
                durations[row["id"]].append(Fraction(row["lastTokenUs"] - row["firstTokenUs"], 7))
            source.append({"slurmJobId": job, "arm": arm, "captureSha256": recorded,
                           "checkedReceiptSha256": sha256(evidence)})
    ranked = sorted(offered, key=lambda offer: (-mean(durations[offer]), offer))
    return {"schemaVersion": 1, "kind": "short-graph-attribution-cohort",
            "orderedOffersSha256": sha256(json_bytes(list(offered_ids))), "offers": len(offered),
            "tailOffers": ranked[:len(ranked) // 20], "sourceControls": source}


def measured_host_clock_envelope(anchors: Sequence[dict], batches: Sequence[dict]) -> float:
    """Bound observed CPU-clock offset variation across bracketing samples."""
    if len(anchors) < 3:
        raise ValueError("need start, interior, and stop host-clock anchors")
    first, last = anchors[0]["profilerUs"], anchors[-1]["profilerUs"]
    observed = [row for row in batches if "firstModelLaunchUs" in row]
    if (not observed or any(not first < row["firstModelLaunchUs"] < row["firstModelLaunchReturnUs"] < last
                            for row in observed)):
        raise ValueError("host-clock anchors do not bracket the model launch span")
    origin = anchors[0]["monotonicBeforeNs"]
    bounds = []
    for row in anchors:
        offset = row["profilerUs"] - first
        lower = (row["monotonicBeforeNs"] - origin) / 1000 - offset
        upper = (row["monotonicAfterNs"] - origin) / 1000 - offset
        if not isfinite(lower) or not isfinite(upper) or lower >= upper:
            raise ValueError("invalid host-clock offset interval")
        bounds.append((lower, upper))
    envelope = max(upper for _, upper in bounds) - min(lower for lower, _ in bounds) + 1
    if envelope > MAX_HOST_CLOCK_ENVELOPE_US:
        raise ValueError("host-clock offset varies beyond the predeclared tolerance")
    return envelope


@dataclass(frozen=True)
class ArmTrace:
    client: Sequence[dict]
    batches: Sequence[dict]
    # Native materialized tokens with offerId, attemptId, one-based ordinal,
    # batch, and tokenId. Scheduler membership cannot supply this ledger.
    produced: Sequence[dict]


def _join(trace: ArmTrace, offers: set[str], mode: str) -> dict[str, tuple]:
    client, batches, attempts, produced = {}, {}, {}, {}
    for row in trace.client:
        offer = row["id"]
        if offer in offers:
            if offer in client:
                raise ValueError(f"duplicate client outcome for {offer}")
            client[offer] = row
    if client.keys() != offers:
        raise ValueError("missing selected client outcomes")

    for row in trace.batches:
        number = row["batch"]
        if type(number) is not int or number < 1 or number in batches:
            raise ValueError("invalid or duplicate decode batch number")
        members = {}
        for attempt, offer, scheduled in row["members"]:
            if offer in offers:
                if (not isinstance(attempt, str) or not attempt or offer in members
                        or type(scheduled) is not int or scheduled != 1
                        or attempts.setdefault(offer, attempt) != attempt):
                    raise ValueError(f"ambiguous or non-single-token decode membership for {offer}")
                members[offer] = attempt
        batches[number] = row, members
    if len(set(attempts.values())) != len(offers):
        raise ValueError("selected offers require distinct decode attempts")

    for row in trace.produced:
        offer = row["offerId"]
        if offer in offers:
            ordinal = row["ordinal"]
            key = offer, ordinal
            if type(ordinal) is not int or ordinal < 1 or key in produced:
                raise ValueError(f"invalid or duplicate produced token ordinal for {offer}")
            produced[key] = row

    joined, devices = {}, set()
    for offer, row in client.items():
        ids = row.get("tokenIds")
        digest = row.get("requestBodySha256")
        if (row.get("status") != "completed" or not isinstance(ids, list) or len(ids) < 2
                or len(ids) != row.get("outputTokens") or len(ids) != row.get("emittedTokens")
                or any(type(token) is not int or token < 0 for token in ids)
                or not isinstance(digest, str) or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)):
            raise ValueError(f"missing complete exact client output for {offer}")
        times = []
        for chunk in row.get("tokenChunks", ()):
            received, count = chunk["atUs"], chunk["count"]
            if (type(received) is not int or received < row["arrivalUs"]
                    or (times and times[-1] > received) or type(count) is not int
                    or not 0 < count <= len(ids) - len(times)):
                raise ValueError(f"invalid ordered client token chunks for {offer}")
            times.extend([received] * count)
        if (len(times) != len(ids) or times[0] != row.get("firstTokenUs")
                or times[-1] != row.get("lastTokenUs") or times[-1] > row["terminalUs"]):
            raise ValueError(f"incomplete client token chunks for {offer}")

        submissions = []
        last_batch = 0
        for ordinal, token in enumerate(ids, start=1):
            native = produced.pop((offer, ordinal), None)
            if native is None or type(native.get("tokenId")) is not int or native["tokenId"] != token:
                raise ValueError(f"missing or mismatched produced token for {offer} ordinal {ordinal}")
            number = native.get("batch")
            if type(number) is not int or number <= last_batch or number not in batches:
                raise ValueError(f"missing or out-of-order producing batch for {offer}")
            batch, members = batches[number]
            if native.get("attemptId") != attempts[offer] or members.get(offer) != attempts[offer]:
                raise ValueError(f"producing batch belongs to a different attempt for {offer}")
            forward_in, launch_in, launch_out, forward_out, device_in, device_out = (
                batch.get(name) for name in ("modelForwardHostUs", "firstModelLaunchUs", "firstModelLaunchReturnUs",
                                             "modelForwardEndHostUs", "deviceStartUs", "deviceEndUs")
            )
            if (batch.get("launchMode") != mode or type(batch.get("device")) is not int
                    or not all(type(at) in (int, float) and isfinite(at) for at in
                               (forward_in, launch_in, launch_out, forward_out, device_in, device_out))
                    or not (forward_in <= launch_in < launch_out <= forward_out and device_in < device_out)
                    or (submissions and submissions[-1][1] > launch_in)):
                raise ValueError(f"missing ordered model-forward launch and device bounds for {offer}")
            devices.add(batch["device"])
            submissions.append((launch_in, launch_out))
            last_batch = number
        joined[offer] = (row["arrivalUs"], digest, ids), [(at, at + 1) for at in times], submissions
    if produced or len(devices) != 1:
        raise ValueError("extra produced tokens or more than one traced device")
    return joined


def _mean_gap_bounds(times: Sequence[tuple[float, float]], span_error_us: float,
                     rate_error: float) -> tuple[float, float]:
    # Mean consecutive gaps telescope, so error enters through the endpoints.
    gaps = len(times) - 1
    lower = times[-1][0] - times[0][1] - span_error_us
    upper = times[-1][1] - times[0][0] + span_error_us
    return max(0, lower) * (1 - rate_error) / gaps, upper * (1 + rate_error) / gaps


def compare_short_graph_attribution(
    eager: ArmTrace, graph: ArmTrace, *, offer_ids: Sequence[str], tail_offer_ids: Sequence[str],
    profiler_timestamp_error_us: float, duration_rate_error_ppm: float,
) -> dict:
    """Bound the share of paired tail ITL gains accounted for by shorter submission gaps.

    Submission to CUDA lies between entry into and return from the first
    scoped launch API with a correlated model kernel. Device
    timestamps establish activity without entering the gap calculation.
    The client timestamps denote
    chunk receipt, so coalesced tokens have the same visible timestamp.
    Each offer has equal weight. ``duration_rate_error_ppm`` bounds the scale
    error of both elapsed-time clocks, and ``profiler_timestamp_error_us`` bounds
    each launch API timestamp. Client chunk times
    are floored to a microsecond. Subtracting submission gaps from receipt gaps
    leaves the change in submission-to-receipt delay within the stream. The
    decomposition is descriptive.
    """
    offers, tail = set(offer_ids), set(tail_offer_ids)
    if (len(offers) != len(offer_ids) or len(tail) != len(tail_offer_ids)
            or not tail or not tail <= offers):
        raise ValueError("require a unique paired offer set and a nonempty fixed tail subset")
    if (not isfinite(profiler_timestamp_error_us) or profiler_timestamp_error_us < 0
            or not isfinite(duration_rate_error_ppm) or not 0 <= duration_rate_error_ppm < 1_000_000):
        raise ValueError("require finite, nonnegative duration and timestamp errors")
    eager_join, graph_join = _join(eager, offers, "kernel"), _join(graph, offers, "graph")
    for offer in offers:
        if eager_join[offer][0] != graph_join[offer][0]:
            raise ValueError(f"paired request or output differs for {offer}")

    rate_error = duration_rate_error_ppm / 1_000_000
    reductions = {"client": [], "submission": []}
    for offer in tail_offer_ids:
        for name, index, error in (("client", 1, 0), ("submission", 2, 2 * profiler_timestamp_error_us)):
            a_lo, a_hi = _mean_gap_bounds(eager_join[offer][index], error, rate_error)
            b_lo, b_hi = _mean_gap_bounds(graph_join[offer][index], error, rate_error)
            reductions[name].append((a_lo - b_hi, a_hi - b_lo))
    client, submission = (tuple(map(mean, zip(*reductions[name]))) for name in reductions)

    share, verdict = None, "inconclusive"
    if client[0] > 0:
        values = [numerator / denominator for numerator in submission for denominator in client]
        share = min(values), max(values)
        if share[0] >= 0.5:
            verdict = "supports_at_least_half"
        elif share[1] < 0.5:
            verdict = "below_half"
    return {"coveredOffers": len(offers), "tailOfferIds": list(tail_offer_ids),
            "tailTokenGaps": sum(len(eager_join[offer][1]) - 1 for offer in tail),
            "meanClientItlReductionUs": client, "meanUsefulSubmissionGapReductionUs": submission,
            "submissionShareBounds": share, "halfShareVerdict": verdict}
