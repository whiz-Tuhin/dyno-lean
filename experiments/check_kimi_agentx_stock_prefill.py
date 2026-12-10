"""Check a live AgentX stock prefill window against the independent HTTP attempt ledger."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import check, sha256 as file_sha256
from .audit_kimi_agentx_frontend import NANO, wall_ns
from .check_glm_pair_witness import LEAN
from .check_kimi_live_pressure import capture as pressure_capture, verify as verify_pressure
from .check_prefill_reuse_shadow import events, join, registry
from .glm_agentx_send_capture import ATTEMPT_KIND, ATTEMPTS_DIR, HARNESS_VERSION
from .glm_fixed_offers import PHASES, read_journals
from .kimi_agentx_decode_join import decode_handoffs
from .kimi_agentx_single_prefill import layout_from_worker_log
from .kimi_store_load_join import capture_join, records, worker_registry
from .replay_kimi_decode_capacity import check_capacity
from .vllm_prefill_reuse_shadow import MARKER as NATIVE_MARKER, PREFIX_FORWARD_MARKER, PROMPT_END_FORWARD_MARKER


KIND = "kimi-agentx-stock-prefill"
PREFIX_FIELDS = ("tpRank", "dcpRank", "pid", "clock", "batchDigest", "mode", "firstScheduledPosition",
                 "scheduledTokens", "batchTokens", "hostIssueNs", "streamStartEnqueuedNs",
                 "streamStartSeenNs", "streamEndSeenNs")


def prefix_forward_rows(logs, registration, *, marker=PREFIX_FORWARD_MARKER):
    by_attempt = defaultdict(list)
    for row in records(logs, marker):
        key = row["scope"], row["dpRank"]
        if type(key[1]) is not int or key not in registration:
            raise ValueError("prefix forward came from outside the registered prefill group")
        forward = {name: row[name] for name in PREFIX_FIELDS}
        if marker == PROMPT_END_FORWARD_MARKER:
            forward["promptTokens"] = row["promptTokens"]
        for field in ("installedStoreSlots", "placeholderTokens"):
            if field in row:
                forward[field] = row[field]
        by_attempt[(*key, row["attemptId"])].append(forward)
    return {attempt: sorted(ranks, key=lambda rank: rank["tpRank"]) for attempt, ranks in by_attempt.items()}


def load_window(path, expected_sha, summary):
    raw = path.read_bytes()
    plan = json.loads(raw)
    if sha256(raw) != expected_sha or (plan.get("schemaVersion"), plan.get("kind")) != (1, KIND):
        raise ValueError("expected the window plan sealed before the AgentX job")
    start, duration, concurrency, model = (plan[key] for key in ("burstOffsetNs", "durationSeconds", "concurrency", "model"))
    if (type(start) is not int or start % 1000 or type(duration) is not int or not 0 <= start <= (duration - 120) * NANO
            or type(concurrency) is not int or concurrency <= 0 or not isinstance(model, str) or not model):
        raise ValueError("invalid AgentX load point or 120-second window")
    config = summary["input_config"]
    phase, = config["phases"]
    models = [item["name"] for item in config["models"]["items"]]
    if (summary["aiperf_version"], phase["kind"], phase["timing_mode"], phase["duration"], phase["concurrency"], models) != (
            HARNESS_VERSION, "profiling", "agentic_replay", duration, concurrency, [model]):
        raise ValueError("AgentX profile schedule differs from the sealed window plan")
    if plan.get("decodeDeviceForward") is True and plan.get("decodeHandoff") is not True:
        raise ValueError("decode device bounds require the sealed handoff observer")
    return plan


def load_attempts(journals, job):
    _, origins = read_journals(journals, job)
    if origins.keys() != PHASES or origins["warmup"] >= origins["profiling"]:
        raise ValueError("AgentX has no ordered native phase origins")
    attempts, digests = {}, []
    for path in sorted((journals / ATTEMPTS_DIR).glob("*.jsonl")):
        raw = path.read_bytes()
        digests.append(sha256(raw))
        for line in raw.splitlines():
            row = json.loads(line)
            request, start = row["requestId"], row["startedUnixNs"]
            if (row["kind"] != ATTEMPT_KIND or row["jobId"] != job or not isinstance(request, str) or not request
                    or request in attempts or type(start) is not int or start < origins["warmup"]):
                raise ValueError("HTTP attempt ledger has a duplicate, invalid, or foreign offer")
            attempts[request] = start
    if not attempts:
        raise ValueError("the stock check needs an independent HTTP attempt ledger")
    return attempts, origins, digests


def token_usage(metrics, key, *, allow_zero=False):
    value = metrics[key]
    if value["unit"] != "tokens" or type(value["value"]) is not int or value["value"] < int(not allow_zero):
        raise ValueError(f"invalid native client usage {key}")
    return value["value"]


def profile(path, summary, attempts, origin, end):
    expected_count = summary["request_count"]
    if expected_count["unit"] != "requests":
        raise ValueError("expected the native AgentX count of successful requests")
    rows = {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        meta = row["metadata"]
        request, phase = meta["x_request_id"], meta["benchmark_phase"]
        if not isinstance(request, str) or not request or request in rows or phase not in PHASES:
            raise ValueError("native client profile has a missing, duplicate or unclassified offer")
        skipped = meta["was_cancelled"] or meta["context_overflow_skip"]
        failed = skipped or bool(row.get("error"))
        started = meta["request_start_ns"]
        transport = attempts.get(request)
        if transport is not None and (
                type(started) is not int or not 0 < started <= transport
                or (phase == "warmup") != (transport < origin)
                or (phase == "profiling" and not origin <= transport < end)):
            raise ValueError("native client and HTTP attempt timestamps or phases disagree")
        if transport is None and phase == "profiling" and not skipped and (type(started) is not int or not origin <= started < end):
            raise ValueError("profile offer with no transport record cannot be assigned to a measured window")
        tokens = None if failed else (token_usage(row["metrics"], "usage_prompt_tokens"),
                                      token_usage(row["metrics"], "usage_completion_tokens", allow_zero=True))
        rows[request] = (phase, started, skipped, tokens)
    successes = sum(phase == "profiling" and tokens is not None for phase, _, _, tokens in rows.values())
    if successes != expected_count["avg"]:
        raise ValueError("native per-request results differ from the summary's completed count")
    return rows


def profiling_offers(attempts, profiles, origin, end):
    planned = {}
    for request, transport in attempts.items():
        if transport >= end:
            raise ValueError("a recorded HTTP attempt starts after the profiling offer window")
        if origin <= transport < end:
            planned[request] = ((transport - origin) // 1000, None, "no_client_profile")
    for request, (phase, started, skipped, tokens) in profiles.items():
        if request in planned:
            planned[request] = (planned[request][0], tokens, "client_error" if tokens is None else None)
        elif request not in attempts and phase == "profiling":
            if type(started) is int and origin <= started < end:
                # Cancelled or overflowed rows without a proven send still occupy a
                # slot if the client recorded a start inside this window.
                planned[request] = ((started - origin) // 1000, None, "no_transport_attempt")
            elif not skipped and type(started) is not int:
                raise ValueError("cannot place the incomplete client offer")
    return planned


def frontend_rows(raw, offered):
    rows = {}
    for line in raw.splitlines():
        envelope = json.loads(line)
        record = envelope.get("event", envelope)
        trace = record.get("request") or {}
        request = trace.get("x_request_id")
        if record.get("event_type") != "request_end" or request not in offered:
            continue
        if request in rows:
            raise ValueError("more than one Dynamo frontend terminal trace for an offered request")
        rows[request] = trace
    return rows


def pressure_evidence(logs, complete, layout, lean):
    scope, = {scope for scope, _ in layout}
    capture = pressure_capture(logs, scope)
    frontend = {trace["request_id"]: trace for trace in complete.values()}
    native = {event["requestId"]: event for raw in logs for event in events(raw, NATIVE_MARKER, frontend)}
    joined, excluded = [], Counter()
    for window in capture["windows"]:
        denied = window["denied"]
        request = denied["requestId"]
        if request not in frontend:
            excluded["no_joined_profiling_offer"] += 1
            continue
        placement = frontend[request]["worker"]
        position = layout.get((denied["scope"], denied["engineDpRank"]))
        if position != (placement["prefill_worker_id"], placement["prefill_dp_rank"]):
            raise ValueError("allocation pressure was recorded by a different prefill worker")
        if window["scheduled"] is not None:
            actual = native.get(request)
            if not actual or (actual["scope"], actual["engineDpRank"], actual["attemptId"],
                              actual.get("timing", {}).get("schedulerClock")) != (
                    denied["scope"], denied["engineDpRank"], denied["attemptId"], denied["clock"]):
                raise ValueError("allocation pressure schedule differs from the native first-prefill attempt")
        joined.append(window)
    payload = {**capture, "windows": joined}
    verdict = verify_pressure(lean, payload, ("accepted", "inconclusive"))
    return {"joinedWindows": len(joined), "excludedWindows": dict(excluded),
            "samplingIntervalsAtLimit": capture["samplingIntervalsAtLimit"],
            "leanInputSha256": sha256(json_bytes(payload)), "leanVerdict": verdict}


def verify(plan_path, plan_sha, job, journals, profile_path, summary_path, frontend_path, native_paths,
           topology_path, lean, *, registration_log=None, store_topology=None, store_logs=(), prefix_forward_logs=(),
           decode_logs=()):
    if prefix_forward_logs and registration_log is None:
        raise ValueError("prefix forward evidence requires the independent TP8/DCP8 prefill leader registration")
    summary = json.loads(summary_path.read_bytes())
    plan = load_window(plan_path, plan_sha, summary)
    if decode_logs and plan.get("decodeHandoff") is not True:
        raise ValueError("decode handoff logs require a sealed plan with that observer")
    attempts, origins, attempt_digests = load_attempts(journals, job)
    origin = origins["profiling"]
    if abs(wall_ns(summary["start_time"]) - origin) >= 1000:
        raise ValueError("native profiling origin differs from the summary timestamp")
    end = origin + plan["durationSeconds"] * NANO
    profiles = profile(profile_path, summary, attempts, origin, end)
    planned = profiling_offers(attempts, profiles, origin, end)
    raw_frontend = frontend_path.read_bytes()
    frontend = frontend_rows(raw_frontend, planned)
    if registration_log is not None:
        raw_registration = registration_log.read_bytes()
        layout = layout_from_worker_log(raw_registration)
        (worker, rank), = layout.values()
        proof = {"prefillRegistrationLogSha256": sha256(raw_registration)}
        for trace in frontend.values():
            placement = trace.get("worker") or {}
            if placement.get("prefill_worker_id") == worker and placement.get("prefill_dp_rank") is None:
                placement["prefill_dp_rank"] = rank
    else:
        raw_layout = topology_path.read_bytes()
        layout = registry(json.loads(raw_layout))
        proof = {"topologySha256": sha256(raw_layout)}
    complete, missing = {}, {}
    for request, (_, tokens, reason) in planned.items():
        trace = frontend.get(request)
        if reason is None and trace is not None and all((trace.get("worker") or {}).get(key) is not None
                                                       for key in ("prefill_worker_id", "prefill_dp_rank")):
            if (trace.get("input_tokens"), trace.get("output_tokens")) != tokens:
                raise ValueError("native client and Dynamo frontend usage disagree")
            complete[request] = trace
        else:
            missing[request] = reason or "no_frontend_placement"
    native = [path.read_bytes() for path in native_paths]
    store_capture = None
    sources = {"planSha256": plan_sha, "attemptJournalSha256": attempt_digests, "profileSha256": file_sha256(profile_path),
               "summarySha256": file_sha256(summary_path), "frontendSha256": sha256(raw_frontend),
               "nativeLogSha256": [sha256(raw) for raw in native], **proof,
               "phaseJournalSha256": [file_sha256(path) for path in sorted(journals.glob("*.jsonl"))]}
    if store_topology is not None:
        store_capture = capture_join(worker_registry(json.loads(store_topology.read_bytes())),
                                     [path.read_bytes() for path in store_logs], native)
        sources.update(storeTopologySha256=file_sha256(store_topology),
                       storeLogSha256=[file_sha256(path) for path in store_logs])
    forward_rows = None
    prompt_end_rows = {} if plan.get("promptEndForward") is True else None
    if prefix_forward_logs:
        raw_logs = [path.read_bytes() for path in prefix_forward_logs]
        forward_rows = prefix_forward_rows(raw_logs, layout)
        if prompt_end_rows is not None:
            prompt_end_rows = prefix_forward_rows(raw_logs, layout, marker=PROMPT_END_FORWARD_MARKER)
        sources["prefixForwardLogSha256"] = [sha256(raw) for raw in raw_logs]
        if store_capture is None:
            # The independent leader log has established PP1, TP8 and DP1.
            # The runner capture admits only PCP1 and verifies rank coordinates.
            group, = layout
            ranks = {(0, 0, tp): tp for tp in range(8)}
            store_capture = capture_join({group: ranks}, raw_logs, native, require_read_token=True)
    handoff, turn_rows = None, []
    if plan.get("decodeHandoff") is True:
        raw_decode = [path.read_bytes() for path in decode_logs]
        handoff, turn_rows = decode_handoffs(raw_decode, complete, device_forward=plan.get("decodeDeviceForward") is True)
        sources["decodeHandoffLogSha256"] = [sha256(raw) for raw in raw_decode]
    joined, _ = join(complete, b"", native, layout, store_capture,
                     {request: planned[request][0] for request in complete}, prefix_forwards=forward_rows,
                     prompt_end_forwards=prompt_end_rows, decode_handoffs=handoff)
    rows = {row["offerId"]: row for row in joined}
    for request, trace in complete.items():
        ttft = trace.get("ttft_ms")
        if ttft is None:
            continue
        if type(ttft) not in (int, float):
            raise ValueError("invalid frontend TTFT")
        ns = Decimal(str(ttft)) * 1_000_000
        if not ns.is_finite() or not 0 < ns:
            raise ValueError("invalid frontend TTFT")
        rows[request]["frontendTtftNs"] = round(ns)
    for request in missing:
        rows[request] = {"offerId": request, "prefillArrivalUs": planned[request][0]}
    artifact = {"kind": "prefill-reuse-shadow", "schemaVersion": 1,
                "stockProfilingWindow": {"burstOffsetUs": plan["burstOffsetNs"] // 1000,
                                         "durationUs": plan["durationSeconds"] * 1_000_000},
                "offers": [rows[request] for request in sorted(rows)]}
    if plan.get("lookupCapacity") is True:
        require_lookup_capacity(artifact["offers"])
        artifact["stockProfilingWindow"]["lookupCapacity"] = True
    verdict = check(lean, artifact, ("accepted", "inconclusive"), command="check-prefill-reuse-shadow")
    capacity = ({"decodeCapacity": check_capacity(artifact["offers"], turn_rows, lean)}
                if plan.get("decodeCapacity") is True else {})
    if plan.get("decodeBeforeReport") is True:
        capacity["decodeBeforeReport"] = check_capacity(artifact["offers"], turn_rows, lean, before_report=True)
    pressure = ({"storePressure": pressure_evidence(native, complete, layout, lean)}
                if plan.get("storePressure") is True else {})
    return {"kind": KIND + "-check", "schemaVersion": 1, "jobId": job, "phaseOriginsUnixNs": origins, **capacity, **pressure,
            "profilingOffers": len(rows), "frontendPlacementsJoined": len(complete),
            "missingBeforeNativeJoin": dict(Counter(missing.values())), "sources": sources,
            "leanInputSha256": sha256(json_bytes(artifact)), "leanVerdict": verdict}


def require_lookup_capacity(offers):
    for offer in offers:
        lookup = ((offer.get("native") or {}).get("timing") or {}).get("storeLookupTiming") or {}
        pending = lookup.get("pending")
        if pending is not None and (not isinstance(pending, dict) or not isinstance(pending.get("gates"), list)):
            raise ValueError("the sealed lookup plan requires capacity samples on pending lookups")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "journals", "profile", "summary", "frontend-trace", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    placement = parser.add_mutually_exclusive_group(required=True)
    placement.add_argument("--topology", type=Path)
    placement.add_argument("--prefill-registration-log", type=Path, help="the pinned TP8/DCP8 prefill leader log")
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--native-log", type=Path, action="append", default=[])
    parser.add_argument("--store-worker-topology", type=Path)
    parser.add_argument("--store-worker-log", type=Path, action="append", default=[])
    parser.add_argument("--prefix-forward-log", type=Path, action="append", default=[])
    parser.add_argument("--decode-handoff-log", type=Path, action="append", default=[])
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    if args.store_worker_log and not args.store_worker_topology:
        parser.error("--store-worker-log requires --store-worker-topology")
    if args.prefix_forward_log and not args.prefill_registration_log:
        parser.error("--prefix-forward-log requires --prefill-registration-log")
    result = verify(args.plan, args.plan_sha256, args.job, args.journals, args.profile, args.summary, args.frontend_trace,
                    args.native_log, args.topology, args.lean, registration_log=args.prefill_registration_log,
                    store_topology=args.store_worker_topology,
                    store_logs=args.store_worker_log, prefix_forward_logs=args.prefix_forward_log,
                    decode_logs=args.decode_handoff_log)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(0 if result["leanVerdict"]["status"] == "accepted" else 1)


if __name__ == "__main__":
    main()
