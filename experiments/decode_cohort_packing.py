"""Replay bounded homogeneous packing on a fixed Dynamo offer schedule."""

import argparse
from collections import deque
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path


MAX_ACTIVE_PER_COHORT = 15
MAX_SKIPPED_TURNS = 2
CAPTURE_BOUND_TOKENS = 272


@dataclass(frozen=True)
class ReadyCohort:
    executable: int
    oldest_first_ready_us: int | None = None
    skipped_turns: int = 0


def choose_cohort(short: ReadyCohort, long: ReadyCohort, prefer_short: bool, *, packing: bool = True
                  ) -> tuple[bool | None, str]:
    """Choose at a service opportunity. True names the short cohort."""
    if short.executable == 0 and long.executable == 0:
        return None, "no-work"
    if short.executable == 0 or long.executable == 0:
        return short.executable > 0, "one-ready"

    short_due, long_due = (cohort.skipped_turns >= MAX_SKIPPED_TURNS for cohort in (short, long))
    if short_due or long_due:
        return (prefer_short if short_due == long_due else short_due), "bounded-wait"

    first_short, first_long = short.oldest_first_ready_us, long.oldest_first_ready_us
    if first_short is not None and first_long is not None:
        return (prefer_short if first_short == first_long else first_short < first_long), "first-ready"
    if first_short is not None or first_long is not None:
        return first_short is not None, "first-ready"

    if packing and short.executable != long.executable:
        return short.executable > long.executable, "packing"
    return prefer_short, "alternation"


@dataclass(frozen=True)
class Timing:
    short_forward_us: int
    long_forward_us: int
    added_per_request_us: int
    ready_base_us: int
    ready_us_per_prompt_token: int
    ready_jitter_us: int


@dataclass
class Offer:
    identity: str
    arrival_us: int
    ready_us: int
    short: bool
    output_tokens: int
    produced_us: list[int] = field(default_factory=list)


def scenario(workload: dict, timing: Timing) -> list[Offer]:
    offers = []
    for row in workload["requests"]:
        salt = int.from_bytes(sha256(row["id"].encode()).digest()[:4], "big")
        jitter = salt % (2 * timing.ready_jitter_us + 1) - timing.ready_jitter_us
        ready_us = row["arrivalUs"] + max(0, timing.ready_base_us
                                          + row["inputTokens"] * timing.ready_us_per_prompt_token + jitter)
        short = row["inputTokens"] + row["outputTokens"] <= CAPTURE_BOUND_TOKENS
        offers.append(Offer(row["id"], row["arrivalUs"], ready_us, short, row["outputTokens"]))
    return sorted(offers, key=lambda offer: (offer.ready_us, offer.arrival_us, offer.identity))


def p95(values: list[float]) -> float:
    return sorted(values)[(95 * len(values) + 99) // 100 - 1]


def replay(workload: dict, timing: Timing, policy: str) -> dict:
    """Model frozen arrivals with assumed readiness and forward costs, without a GPU trace."""
    if policy not in {"ready-alternation", "first-ready", "bounded-packing"}:
        raise ValueError("unrecognized replay policy")
    offers = scenario(workload, timing)
    waiting = deque(offers)
    pending = {True: deque(), False: deque()}
    skipped = {True: 0, False: 0}
    forward_us = {True: timing.short_forward_us, False: timing.long_forward_us}
    reasons = {"one-ready": 0, "bounded-wait": 0, "first-ready": 0, "packing": 0, "alternation": 0}
    forwards = singleton_forwards = packing_overrides = max_ready = max_skipped = 0
    now = 0
    prefer_short = True
    while waiting or pending[True] or pending[False]:
        if not pending[True] and not pending[False]:
            now = max(now, waiting[0].ready_us)
        while waiting and waiting[0].ready_us <= now:
            offer = waiting.popleft()
            pending[offer.short].append(offer)
        max_ready = max(max_ready, len(pending[True]) + len(pending[False]))

        batches = {short: list(queue)[:MAX_ACTIVE_PER_COHORT] for short, queue in pending.items()}
        state = {short: ReadyCohort(len(batch), min((offer.ready_us for offer in batch if not offer.produced_us), default=None),
                                    skipped[short]) for short, batch in batches.items()}
        if policy == "ready-alternation":
            chosen = prefer_short if batches[prefer_short] else not prefer_short
            reason = "alternation" if batches[not chosen] else "one-ready"
        else:
            chosen, reason = choose_cohort(state[True], state[False], prefer_short, packing=policy == "bounded-packing")
        if chosen is None:
            raise RuntimeError("ready workload lost all executable work")
        reasons[reason] += 1
        packing_overrides += reason == "packing" and chosen != prefer_short
        forwards += 1
        batch = batches[chosen]
        singleton_forwards += len(batch) == 1
        now += forward_us[chosen] + timing.added_per_request_us * len(batch)
        for offer in batch:
            offer.produced_us.append(now)
        pending[chosen] = deque(offer for offer in pending[chosen] if len(offer.produced_us) < offer.output_tokens)
        skipped[chosen] = 0
        skipped[not chosen] = skipped[not chosen] + 1 if batches[not chosen] else 0
        max_skipped = max(max_skipped, skipped[not chosen])
        prefer_short = not prefer_short

    def tails(group: list[Offer]) -> dict:
        ttft = [offer.produced_us[0] - offer.arrival_us for offer in group]
        itl = [(offer.produced_us[-1] - offer.produced_us[0]) / (offer.output_tokens - 1) for offer in group]
        return {"p95TtftUs": p95(ttft), "p95MeanItlUs": p95(itl),
                "p95ReadyToFirstUs": p95([offer.produced_us[0] - offer.ready_us for offer in group])}

    return {"policy": policy, "offered": len(offers), "producedTokens": sum(len(offer.produced_us) for offer in offers),
            "forwards": forwards, "singletonForwards": singleton_forwards, "decisionReasons": reasons,
            "packingOverrides": packing_overrides, "maxReadyOffers": max_ready, "maxSkippedTurns": max_skipped,
            "all": tails(offers), "short": tails([offer for offer in offers if offer.short]),
            "long": tails([offer for offer in offers if not offer.short])}


def audit_trace(directory: Path) -> dict:
    """Count opportunities using opposing active residents as a non-causal proxy."""
    arms = {}
    for arm in ("baseline", "engineOnly", "routerOnly", "joint"):
        rows = json.loads((directory / f"{arm}-length-batches.json").read_bytes())["steps"]
        both = singletons = opposing_larger = opposing_larger_by_two = 0
        for row in rows:
            issued = row["shortScheduled"] + row["longScheduled"]
            opposite = row["longActive"] if row["shortScheduled"] else row["shortActive"]
            singletons += issued == 1
            if row["readyShort"] and row["readyLong"]:
                both += 1
                opposing_larger += opposite > issued
                opposing_larger_by_two += opposite >= issued + 2
        arms[arm] = {"forwards": len(rows), "singletonForwards": singletons, "bothObservedReady": both,
                     "opposingActiveGreaterThanIssued": opposing_larger,
                     "opposingActiveAtLeastTwoMoreThanIssued": opposing_larger_by_two}
    return arms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path, help="checked comparison directory containing the sealed workload")
    args = parser.parse_args()
    raw = (args.comparison / "workload.json").read_bytes()
    workload = json.loads(raw)
    timings = [Timing(short * 1000, long * 1000, 400, 32_000, 16, jitter * 1000)
               for short, long in ((4, 12), (5, 15), (6, 14), (6, 16), (8, 20), (12, 24), (16, 28))
               for jitter in (0, 12)]
    results = [{"timing": asdict(timing), "policies": [replay(workload, timing, policy)
                for policy in ("ready-alternation", "first-ready", "bounded-packing")]} for timing in timings]
    print(json.dumps({"schemaVersion": 1, "kind": "decode-cohort-packing-replay",
                      "workloadSha256": sha256(raw).hexdigest(), "trace": audit_trace(args.comparison),
                      "sensitivity": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
