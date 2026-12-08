"""Deterministic mixed contexts derived from the pinned Qwen3-8B prompts."""

from itertools import cycle, islice


# Six offers per length. Around 272, cover both the requested final length and
# the decode step immediately before the final sampled token.
PROMPT_LENGTHS = (256, 64, 263, 264, 265, 266, 512, 1024)


def mixed_graph_prompts(source: list[dict]) -> list[dict]:
    if len(source) != 48 or any(len(row["prompt"]) not in (64, 256) or row["outputTokens"] != 8 for row in source):
        raise ValueError("the mixed graph workload requires the 48 stock prompts with eight output tokens each")
    return [{**row, "prompt": list(islice(cycle(row["prompt"]), size))}
            for row, size in zip(source, cycle(PROMPT_LENGTHS))]
