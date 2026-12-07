"""Join the four isolated handoff captures to Lean and frontend request traces."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from dynosim.capture import json_bytes, sha256
from .live_engine_codesign import ARMS, load_plan


def frontend_trace(path: Path, offers: dict) -> tuple[dict, dict]:
    rows = {}
    if not path.is_file():
        return rows, {}
    raw = path.read_bytes()
    for line in raw.splitlines():
        envelope = json.loads(line)
        record = envelope.get("event", envelope)
        row = record.get("request") or {}
        request_id = row.get("x_request_id")
        if request_id not in offers:
            continue
        offer = offers[request_id]
        if (record.get("event_type") != "request_end" or request_id in rows
                or row["input_tokens"] != len(offer["prompt"]) or row["output_tokens"] != offer["outputTokens"]):
            raise ValueError(f"unexpected frontend trace record for {request_id}")
        rows[request_id] = row
    summary = {"sha256": sha256(raw), "joinedOffers": len(rows)}
    for field in ("prefill_wait_time_ms", "prefill_time_ms", "ttft_ms", "kv_transfer_estimated_latency_ms"):
        values = [row[field] for row in rows.values() if row.get(field) is not None]
        if values:
            summary[field] = {"observations": len(values), "median": median(values)}
    return rows, summary


def analyze(plan_path: Path, directory: Path, comparison_path: Path) -> dict:
    plan, plan_sha = load_plan(plan_path)
    result = json.loads(comparison_path.read_bytes())
    if (not plan.get("captureTokenIds") or plan["concurrency"] != 1
            or result["planSha256"] != plan_sha or result["leanVerdict"]["status"] != "accepted"):
        raise ValueError("expected a Lean-checked isolated plan that captures tokens")
    offers = {row["id"]: row for row in plan["requests"]}
    layouts = {}
    for arm in ARMS:
        raw = (directory / arm / "capture.json").read_bytes()
        if sha256(raw) != result["captureSha256"][arm]:
            raise ValueError(f"{arm} capture differs from the Lean-checked capture")
        outcomes = json.loads(raw)["outcomes"]
        traces, trace_summary = frontend_trace(directory / arm / "frontend-request", offers)
        sequences = {}
        mismatches = defaultdict(int)
        client_ttft, trace_gap, residual = [], [], []
        for index, row in enumerate(outcomes):
            request_id = row["id"]
            tokens = row["tokenIds"]
            offer = offers[request_id]
            next_arrival = outcomes[index + 1]["arrivalUs"] if index + 1 < len(outcomes) else plan["windowUs"]
            if (row["status"] != "completed" or len(tokens) != offer["outputTokens"]
                    or row["terminalUs"] > next_arrival or sha256(json_bytes(tokens)) != row["tokenSha256"]):
                raise ValueError(f"{arm}/{request_id} does not establish an isolated complete output")
            if request_id in traces and traces[request_id].get("request_id") is None:
                raise ValueError(f"{arm}/{request_id} lacks an internal request identifier")
            latency = (row["firstTokenUs"] - row["arrivalUs"] - row["dispatchDelayUs"]) / 1000
            client_ttft.append(latency)
            trace = traces.get(request_id, {})
            if trace.get("ttft_ms") is not None:
                gap = latency - trace["ttft_ms"]
                trace_gap.append(gap)
                residual.append(gap - trace.get("kv_transfer_estimated_latency_ms", 0))
            sequences[request_id] = tokens
            if offer["expectedTokenSha256"] != row["tokenSha256"]:
                label, _ = request_id.rsplit("-repeat-", 1)
                mismatches[label] += 1
        if sum(mismatches.values()) != result["arms"][arm]["qualityMismatches"]:
            raise ValueError(f"{arm} token differences disagree with the checker")
        trace_summary["clientTtftMedianMs"] = median(client_ttft)
        if trace_gap:
            trace_summary["clientMinusTraceTtftMedianMs"] = median(trace_gap)
            trace_summary["clientMinusTraceAndHandoffMedianMs"] = median(residual)
        layouts[arm] = {"sequences": sequences, "mismatches": mismatches, "frontendTrace": trace_summary}

    summary = {}
    match = {"routerOnly": "baseline", "joint": "engineOnly"}
    for arm, layout in layouts.items():
        differences = defaultdict(set)
        if arm in match:
            reference = layouts[match[arm]]["sequences"]
            for request_id, tokens in layout["sequences"].items():
                label, _ = request_id.rsplit("-repeat-", 1)
                for position, (expected, observed) in enumerate(zip(reference[request_id], tokens, strict=True), 1):
                    if expected != observed:
                        differences[label].add((position, expected, observed))
                        break
        summary[arm] = {"mismatchesByPrompt": {label: layout["mismatches"][label] for label in plan["diagnosticPrompts"]},
                        "firstDifferences": {label: [{"position": position, "aggregateTokenId": expected,
                                                      "disaggregateTokenId": observed}
                                                     for position, expected, observed in sorted(items)]
                                             for label, items in differences.items()},
                        "frontendTrace": layout["frontendTrace"]}
    return {"schemaVersion": 1, "kind": "gb300-handoff-isolation", "slurmJobId": result["gb300"]["slurmJobId"],
            "sourceSlurmJobId": plan["sourceSlurmJobId"], "planSha256": plan_sha,
            "checkerSha256": result["checkerSha256"], "captureSha256": result["captureSha256"],
            "leanVerdict": result["leanVerdict"], "offersPerArm": len(offers),
            "prompts": plan["diagnosticPrompts"], "arms": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.plan, args.directory, args.comparison)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
