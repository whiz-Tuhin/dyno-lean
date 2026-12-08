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
from math import isfinite
from statistics import mean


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
            low, launch, high, start, end = (
                batch.get(name) for name in ("modelForwardHostUs", "launchUs", "modelForwardEndHostUs",
                                             "deviceStartUs", "deviceEndUs")
            )
            if (batch.get("launchMode") != mode or type(batch.get("device")) is not int
                    or not all(type(at) in (int, float) and isfinite(at) for at in (low, launch, high, start, end))
                    or not (low <= launch < high and launch <= start < end)
                    or (submissions and (submissions[-1][0] >= launch or submissions[-1][1] >= start))):
                raise ValueError(f"missing ordered model-forward launch and device bounds for {offer}")
            devices.add(batch["device"])
            submissions.append((launch, start))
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

    Submission lies between entry into the scoped CUDA launch API and the
    start of its first correlated model kernel. The client timestamps denote
    chunk receipt, so coalesced tokens have the same visible timestamp.
    Each offer has equal weight. ``duration_rate_error_ppm`` bounds the scale
    error of both clocks, and ``profiler_timestamp_error_us`` bounds each launch
    and device timestamp, including profiler clock alignment. Client chunk times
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
