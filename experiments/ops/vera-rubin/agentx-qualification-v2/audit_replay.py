"""Audit token accounting from a checked, bounded Rubin AgentX replay."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from verify import digest, record_population


BASELINE_STEP_TOKENS = 8_192
USAGE = {
    "prompt": "usage_prompt_tokens",
    "cached": "usage_prompt_cache_read_tokens",
    "completion": "usage_completion_tokens",
    "reasoning": "usage_reasoning_tokens",
    "total": "usage_total_tokens",
}


def token_usage(metrics):
    try:
        values = {name: metrics[key]["value"] for name, key in USAGE.items()}
    except KeyError as error:
        raise ValueError(f"native record is missing token usage for {error.args[0]}") from error
    if (any(type(value) is not int or value < 0 for value in values.values())
            or values["cached"] > values["prompt"] or values["reasoning"] > values["completion"]
            or values["total"] != values["prompt"] + values["completion"]):
        raise ValueError("native record has inconsistent token usage")
    return values | {"uncached": values["prompt"] - values["cached"]}


def summarize(rows, traces):
    amounts = {name: sum(row[name] for row in rows) for name in (*USAGE, "uncached")}
    return {
        "requests": len(rows),
        "traces": traces,
        "promptTokens": amounts["prompt"],
        "cachedPromptTokens": amounts["cached"],
        "uncachedPromptTokens": amounts["uncached"],
        "maximumUncachedPromptTokensPerRequest": max(row["uncached"] for row in rows),
        "requestsAboveReferenceStepBudget": sum(row["uncached"] > BASELINE_STEP_TOKENS for row in rows),
        "completionTokens": amounts["completion"],
        "reasoningTokens": amounts["reasoning"],
        "requestsWithAllCompletionTokensReportedAsReasoning": sum(
            0 < row["completion"] == row["reasoning"] for row in rows),
    }


def audit(receipt_path: Path, records_path: Path):
    receipt = json.loads(receipt_path.read_bytes())
    if (receipt["schemaVersion"] != 2 or receipt["kind"] != "vera-rubin-agentx-serving-qualification"
            or receipt["verified"] is not True or receipt["submissionValid"] is not False):
        raise ValueError("expected a checked Rubin bounded qualification receipt")
    replay = receipt["replay"]
    records_digest = digest(records_path)
    if records_digest != replay["nativeRecordsSha256"]:
        raise ValueError("native records differ from the checked qualification receipt")
    requests, traces = record_population(records_path)
    if requests != replay["recordCountByPhase"] or traces != replay["traceCountByPhase"]:
        raise ValueError("native record populations differ from the checked qualification receipt")

    phases = defaultdict(list)
    with records_path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            phases[record["metadata"]["phase_kind"]].append(token_usage(record["metrics"]))
    return {
        "schemaVersion": 1,
        "kind": "vera-rubin-agentx-qualification-replay-audit",
        "slurmJobId": receipt["slurmJobId"],
        "checkedReceiptSha256": digest(receipt_path),
        "nativeRecordsSha256": records_digest,
        "referenceStepBudgetTokens": BASELINE_STEP_TOKENS,
        "phaseUsage": {phase: summarize(phases[phase], traces[phase]) for phase in sorted(phases)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checked_receipt", type=Path)
    parser.add_argument("native_records", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.checked_receipt, args.native_records), indent=2))
