"""Deterministic mixed contexts derived from the pinned Qwen3-8B prompts."""

from collections import Counter
from itertools import cycle, islice
import re

from dynosim.capture import json_bytes, sha256


# Six offers per length. Around 272, cover both the requested final length and
# the decode step immediately before the final sampled token.
PROMPT_LENGTHS = (256, 64, 263, 264, 265, 266, 512, 1024)
SHUFFLE_SEED = "dyno-lean/guarded-graph-shuffle-v1/6"
CHECKED_PERIODIC_OFFERS_SHA256 = "7b5dac561fe6025678577b89256b24e48285916d433e7a799b04f5041889f6be"
TOKEN_DIGEST = re.compile(r"[0-9a-f]{64}")


def mixed_graph_prompts(source: list[dict]) -> list[dict]:
    if len(source) != 48 or any(len(row["prompt"]) not in (64, 256) or row["outputTokens"] != 8 for row in source):
        raise ValueError("the mixed graph workload requires the 48 stock prompts with eight output tokens each")
    return [{**row, "prompt": list(islice(cycle(row["prompt"]), size))}
            for row, size in zip(source, cycle(PROMPT_LENGTHS))]


def shuffled_slots(count: int) -> list[int]:
    warmup = len(PROMPT_LENGTHS)
    shuffled = sorted(range(warmup, count), key=lambda slot: (sha256(f"{SHUFFLE_SEED}/{slot}".encode()), slot))
    return [*range(warmup), *shuffled]


def shuffled_mixed_graph_offers(offers: list[dict]) -> tuple[list[dict], dict]:
    """Permute sealed offers after the warmup prefix and seal the resulting order."""
    warmup = len(PROMPT_LENGTHS)
    arrivals = [slot * 1_000_000 // 24 for slot in range(240)]
    if ([row["arrivalUs"] for row in offers] != arrivals
            or len({row["id"] for row in offers}) != len(arrivals)
            or Counter(len(row["prompt"]) for row in offers) != dict.fromkeys(PROMPT_LENGTHS, 30)
            or any(row["outputTokens"] != 8 or not isinstance(row.get("expectedTokenSha256"), str)
                   or TOKEN_DIGEST.fullmatch(row["expectedTokenSha256"]) is None for row in offers)):
        raise ValueError("expected 240 sealed mixed-length offers at the original 24 requests/s arrival slots")

    order = shuffled_slots(len(offers))
    shuffled = [{**offers[index], "arrivalUs": arrival} for index, arrival in zip(order, arrivals, strict=True)]

    # Exclude fixed-prefix destinations but retain the predecessor at the boundary.
    predecessors = {str(length): Counter() for length in PROMPT_LENGTHS}
    for previous, following in zip(shuffled[warmup - 1:-1], shuffled[warmup:], strict=True):
        predecessors[str(len(following["prompt"]))][str(len(previous["prompt"]))] += 1
    if any(len(counts) != len(PROMPT_LENGTHS) for counts in predecessors.values()):
        raise ValueError("the shuffled offers do not cover every predecessor length for each prompt length")

    summary = {"schemaVersion": 1, "kind": "gb300-qwen8b-mixed-graph-shuffle",
               "method": "sha256-source-slot", "seed": SHUFFLE_SEED, "fixedPrefixOffers": warmup,
               "offerCount": len(offers), "sourceRequestsSha256": sha256(json_bytes(offers)),
               "shuffledRequestsSha256": sha256(json_bytes(shuffled)), "predecessorCounts": predecessors}
    return shuffled, {**summary, "summarySha256": sha256(json_bytes(summary))}


def verify_shuffled_mixed_graph(offers: list[dict], summary: dict) -> None:
    original = [None] * len(offers)
    for destination, source in enumerate(shuffled_slots(len(offers))):
        original[source] = {**offers[destination], "arrivalUs": offers[source]["arrivalUs"]}
    expected, seal = shuffled_mixed_graph_offers(original)
    if expected != offers or seal != summary or seal["sourceRequestsSha256"] != CHECKED_PERIODIC_OFFERS_SHA256:
        raise ValueError("shuffled offers differ from the independently checked periodic workload")
