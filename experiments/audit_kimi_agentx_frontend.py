"""Audit the prefill contribution to first-token latency in archived Kimi AgentX runs."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import re

from dynosim.capture import json_bytes, sha256 as digest_bytes
from .audit_glm_c640 import ANSI, check, sha256
from .check_glm_pair_witness import LEAN


NANO = 1_000_000_000
BASIS_POINTS = 10_000
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
HEADER = re.compile(r'\bx_request_id="([^"\s]+)"')
FIELD = re.compile(r'\b([a-z_][a-z_.]+)=(?:"([^"\s]*)"|([^\s]+))')
EVENTS = {
    ": request received request_id=": "received",
    ": request completed request_id=": "completed",
    ": Selected worker ": "selected",
    ": route request completed ": "routed",
}
WINDOWS = {"fullRun": (0, 3600), "opening": (0, 20), "following": (20, 120)}
WORKFLOW_RUN = "43673516330"
IMAGE = "sha256:0507dd0ba274bdb5bb8223f3248c0772db2a9517cfd1c06f132ec2989713635e"


@dataclass(frozen=True)
class FrontendEvent:
    kind: str
    ns: int
    fields: dict[str, str]


def wall_ns(stamp):
    date = datetime.fromisoformat(stamp)
    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)
    span = date - EPOCH
    return (span.days * 86_400 + span.seconds) * NANO + span.microseconds * 1000


def nearest_p90(sample):
    values = sorted(sample)
    if not values:
        raise ValueError("a measured window is empty")
    return values[(90 * len(values) + 99) // 100 - 1]


def profile_rows(profile, summary):
    config = summary["input_config"]
    phase, = config["phases"]
    if (summary["aiperf_version"] != "1.0.14" or phase["kind"] != "profiling"
            or phase["timing_mode"] != "agentic_replay" or phase["concurrency"] != 56 or phase["duration"] != 3600
            or summary["error_summary"] or summary["request_count"]["unit"] != "requests"):
        raise ValueError("expected the complete error-free archived Kimi c56 AgentX profile")
    origin = wall_ns(summary["start_time"])
    rows, counts = {}, Counter()
    with profile.open("rb") as stream:
        for line in stream:
            record = json.loads(line)
            meta, metrics = record["metadata"], record["metrics"]
            request, phase_name, started = (meta[key] for key in ("x_request_id", "benchmark_phase", "request_start_ns"))
            if (not isinstance(request, str) or not request or request in rows or phase_name not in ("warmup", "profiling")
                    or type(started) is not int or not 0 < started <= meta["request_end_ns"]
                    or meta["was_cancelled"] or meta["context_overflow_skip"] or record.get("error")
                    or (phase_name == "profiling" and not origin <= started < origin + 3600 * NANO)):
                raise ValueError("client profile has a missing, duplicate or invalid offer")
            prompt, output, cache = [metrics[key] for key in (
                "usage_prompt_tokens", "usage_completion_tokens", "usage_prompt_cache_read_tokens")]
            ttft = metrics["time_to_first_token"]
            if (any(item["unit"] != "tokens" or type(item["value"]) is not int or item["value"] <= 0
                    for item in (prompt, output)) or ttft["unit"] != "ms" or not 0 < ttft["value"]
                    or cache["unit"] != "tokens" or type(cache["value"]) is not int
                    or not 0 <= cache["value"] <= prompt["value"]):
                raise ValueError("client profile is missing token or first-token measurements")
            rows[request] = (phase_name, started - origin, prompt["value"], output["value"],
                             round(Decimal(str(ttft["value"])) * 1_000_000), cache["value"])
            counts[phase_name] += 1
    if counts["profiling"] != summary["request_count"]["avg"] or not counts["warmup"]:
        raise ValueError("per-request export disagrees with the AgentX summary census")
    return rows, counts


def frontend_rows(path):
    rows = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if "x_request_id" not in line:
                continue
            line = ANSI.sub("", line)
            match = HEADER.search(line)
            if match is None:
                continue
            for marker, event in EVENTS.items():
                if marker in line:
                    fields = {key: quoted or unquoted for key, quoted, unquoted in FIELD.findall(line)}
                    rows[match[1]].append(FrontendEvent(event, wall_ns(line.split(maxsplit=1)[0]), fields))
                    break
    return rows


def paired_offers(client, frontend):
    if client.keys() != frontend.keys():
        raise ValueError("frontend and AgentX offer IDs have different coverage")
    contexts = set()
    rows = []
    for request, (phase, arrival, prompt, output, client_ttft, client_cache_tokens) in client.items():
        events = frontend[request]
        if [event.kind for event in events] != ["received", "selected", "routed", "selected", "routed", "completed"]:
            raise ValueError("every offer needs the original arrival and both successful route lifecycles")
        received, prefill, prefill_done, decode, decode_done, completed = events
        context = received.fields["dynamo.request.id"]
        identity = (context, received.fields["dynamo.process.epoch"])
        if (context in contexts or any((e.fields["dynamo.request.id"], e.fields["dynamo.process.epoch"]) != identity
                                       for e in events) or any(a.ns > b.ns for a, b in zip(events, events[1:]))):
            raise ValueError("frontend events disagree about ordering, process or request identity")
        contexts.add(context)
        fields = completed.fields
        for selection, route, role in ((prefill, prefill_done, "prefill"), (decode, decode_done, "decode")):
            if (selection.fields["worker_id"] != fields[f"{role}_worker_id"]
                    or route.fields["worker_id"] != fields[f"{role}_worker_id"]
                    or route.fields["request.attempt"] != "0" or route.fields["request.outcome"] != "success"):
                raise ValueError("selected workers or route attempts disagree with the final frontend report")
        front_ttft = round(Decimal(fields["ttft_ms"]) * 1_000_000)
        before = prefill.ns - received.ns
        prefill_leg = prefill_done.ns - prefill.ns
        after = front_ttft - before - prefill_leg
        if (fields["status"] != "success" or int(fields["input_tokens"]) != prompt or int(fields["output_tokens"]) != output
                or fields["prefill_worker_id"] == fields["decode_worker_id"] or after < 0
                or client_ttft < prefill_leg or front_ttft <= 0):
            raise ValueError("frontend and client disagree about the latency boundary or token counts")
        if phase == "profiling":
            rows.append({"offerId": request, "clientArrivalNs": arrival, "clientTtftNs": client_ttft,
                         "frontendTtftNs": front_ttft, "beforePrefillDispatchNs": before,
                         "prefillDispatchToResultNs": prefill_leg, "afterPrefillResultNs": after,
                         "clientCacheReadTokens": client_cache_tokens})
    return rows


def screen(offers, lean):
    field = "frontendTtftNs"
    baseline = nearest_p90(row[field] for row in offers)
    target = baseline * 90 // 100
    components = ("beforePrefillDispatchNs", "prefillDispatchToResultNs", "afterPrefillResultNs")
    def stage_screen(eligible, *, find_threshold=False):
        def replay(fraction):
            budgets = [duration * fraction // BASIS_POINTS for duration in eligible]
            data = {"schemaVersion": 1, "kind": "serving-stage-advance", "targetNs": target,
                    "prefillCapsNs": [max(1, max(budgets))], "decodeCapsNs": [0],
                    "offers": [{"offerId": row["offerId"], "clientTtftNs": row[field],
                                "prefillBudgetNs": budget, "decodeBudgetNs": 0}
                               for row, budget in zip(offers, budgets, strict=True)]}
            verdict = check(lean, data, "accepted", command="check-serving-stage-advance")
            result = verdict["details"]["screen"]
            case, = result["decodeCases"]
            outcome, = case["prefillAfterDecode"]["caps"]
            updated = [row[field] - budget for row, budget in zip(offers, budgets, strict=True)]
            if (result["baselineP90Ns"] != baseline or result["offers"] != len(offers)
                    or outcome["optimisticP90Ns"] != nearest_p90(updated)
                    or outcome["additionalCrossings"] != sum(
                        value <= target < row[field] for row, value in zip(offers, updated, strict=True))):
                raise ValueError("the verified screen differs from an independent nearest-rank calculation")
            return result["additionalCrossingsRequired"], outcome, digest_bytes(json_bytes(data))

        need, outcome, digest = replay(BASIS_POINTS)
        result = {"eligibleOffers": sum(duration > 0 for duration in eligible), "targetCrossingsRequired": need,
                  "afterRemovingStage": outcome, "leanInputSha256": digest}
        if find_threshold and outcome["optimisticP90Ns"] <= target:
            shares = sorted(((row[field] - target) * BASIS_POINTS + duration - 1) // duration
                            for row, duration in zip(offers, eligible, strict=True) if 0 < row[field] - target <= duration)
            minimum = shares[need - 1]
            _, at_threshold, threshold_digest = replay(minimum)
            _, below, below_digest = replay(minimum - 1)
            if not at_threshold["optimisticP90Ns"] <= target < below["optimisticP90Ns"]:
                raise ValueError("the asserted uniform prefill reduction is not the first passing value")
            result["minimumUniformReduction"] = {
                "basisPoints": minimum, "atThreshold": at_threshold, "belowThreshold": below,
                "thresholdInputSha256": threshold_digest, "belowInputSha256": below_digest,
            }
        return result

    prefill = "prefillDispatchToResultNs"
    counterfactuals = {stage: {"observedStageP90Ns": nearest_p90(row[stage] for row in offers),
                                **stage_screen([row[stage] for row in offers], find_threshold=stage == prefill)}
                       for stage in components}
    cohorts = {label: stage_screen([row[prefill] if (row["clientCacheReadTokens"] > 0) == reported else 0
                                   for row in offers], find_threshold=True)
               for label, reported in (("noReportedReuse", False), ("reportedReuse", True))}
    return {"offers": len(offers), "clientTtftP90Ns": nearest_p90(row["clientTtftNs"] for row in offers),
            "frontendTtftP90Ns": baseline, "target10PctNs": target, "fixedOfferStageCeilings": counterfactuals,
            "prefillCeilingsByClientCacheReport": cohorts}


def audit(archive, lean):
    points = []
    for decode, job in ((3, "45687"), (5, "45722")):
        tag = f"_d{decode}x8_conc56_"
        client_dir, = archive.glob(f"agentic*{tag}*/conc_56/aiperf_artifacts")
        server_log, = archive.glob(f"multinode*{tag}*/x/*frontend*.out")
        job_file, = archive.glob(f"job_event*{tag}*/job_event.json")
        identity = json.loads(job_file.read_bytes())
        if (str(identity["run_id"]), str(identity["slurm_job_id"]), identity["outcome"], identity["conc"],
                identity["versions"]["image_digest"], identity["versions"]["agentx_harness"]) != (
                WORKFLOW_RUN, job, "success", 56, IMAGE, "1.0.14"):
            raise ValueError("the archived job does not identify the pinned Kimi AgentX serving point")
        profile, summary = (client_dir / f for f in ("profile_export.jsonl", "profile_export_aiperf.json"))
        client, counts = profile_rows(profile, json.loads(summary.read_bytes()))
        offers = paired_offers(client, frontend_rows(server_log))
        windows = {name: screen([row for row in offers if lower * NANO <= row["clientArrivalNs"] < upper * NANO], lean)
                   for name, (lower, upper) in WINDOWS.items()}
        points.append({"layout": f"1P{decode}D", "slurmJobId": job, "concurrency": 56,
                       "matchedFrontendOffers": len(client), "warmupOffers": counts["warmup"],
                       "sources": {"jobSha256": sha256(job_file), "clientRecordsSha256": sha256(profile),
                                   "clientSummarySha256": sha256(summary),
                                   "frontendLogSha256": sha256(server_log)}, "windows": windows})
    return {"schemaVersion": 1, "kind": "kimi-agentx-archived-frontend-timing",
            "sourceWorkflowRun": WORKFLOW_RUN, "measurementScope": "archived GB300 AgentX, one stock run at each topology",
            "outcome": "observed_latency_and_fixed_stage_ceilings", "points": points,
            "windowsSinceClientProfilingStartSeconds": WINDOWS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(audit(args.archive, args.lean)))
