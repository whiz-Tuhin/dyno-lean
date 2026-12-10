"""Join the measured GLM-5.3 c640 AgentX client export to its Dynamo OTel trace."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZipFile

from dynosim.capture import json_bytes


ROOT = Path(__file__).resolve().parents[1]
RUN = "47878035294"
JOB = "48819"
ARTIFACTS = {"job": 16173175808, "benchmark": 16171942602, "client": 16172232704, "server": 16173415269}
PROFILE = "conc_640/aiperf_artifacts/profile_export.jsonl"
PROFILE_WINDOW = "conc_640/agentic_power_concurrency_640.json"
NS_PER_MS = 1_000_000
RAILS = ("mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3")
POOL = re.compile(r"\[RANK (\d+)\] KV pool: transfer agent parameters .*?'device_list': '([^']+)'")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
PREFILL_ENDPOINT = re.compile(r"Successfully unregistered endpoint instance from discovery.*?\binstance_id=(\d+)")
POOL_STATS = re.compile(
    r"^\[([^\]]+)\].*?\[RANK (\d+)\] KV pool stats:.*?\| loads n=(\d+) failed=(\d+) "
    r"recomputed=\d+ \(total \d+\) gib=([\d.]+) wait_ms mean=([\d.]+) max=([\d.]+) "
    r"read_ms mean=([\d.]+) max=([\d.]+) parked=\d+ \| from gpu gib=([\d.]+).*? "
    r"host gib=([\d.]+) s=[\d.]+ self gib=([\d.]+)"
)


@dataclass(frozen=True, slots=True)
class Span:
    span_id: str
    parent: str | None
    service: str
    start: int
    end: int
    identity: tuple | None = None
    request: str | None = None
    ttft: int | None = None


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_one(path):
    with ZipFile(path) as archive:
        return json.loads(archive.read(archive.namelist()[0]))


def clients(path, *, fields=None, include_first_output=False):
    outcomes = {}
    seen = set()
    phases = Counter()
    with ZipFile(path) as archive, archive.open(PROFILE) as stream:
        for line in stream:
            row = json.loads(line)
            meta = row["metadata"]
            if fields is not None:
                fields["profileFields"].update(row)
                fields["metadataFields"].update(meta)
                fields["metricNames"].update(row["metrics"])
                for metric in row["metrics"].values():
                    fields["metricFields"].update(metric)
            key = meta["x_request_id"]
            phase = meta["benchmark_phase"]
            if not isinstance(key, str) or not key or key in seen or meta["was_cancelled"] or meta["context_overflow_skip"]:
                raise ValueError("the archived client export contains a repeated or incomplete request")
            seen.add(key)
            phases[phase] += 1
            if phase == "profiling":
                ttft = row["metrics"]["time_to_first_token"]
                if ttft["unit"] != "ms" or not ttft["value"] > 0:
                    raise ValueError("unexpected first-token metric")
                prompt, cached = (row["metrics"].get(name, {}).get("value") for name in
                                  ("usage_prompt_tokens", "usage_prompt_cache_read_tokens"))
                reported = ({"tokens": prompt, "cacheReadTokens": cached} if type(prompt) is int and type(cached) is int
                            and 0 <= cached <= prompt and prompt > 0 else None)
                outcomes[key] = {"clientTtftNs": round(ttft["value"] * NS_PER_MS), "stages": None,
                                 "reportedPrompt": reported}
                if include_first_output and (ttfo := row["metrics"].get("time_to_first_output_token")) is not None:
                    if ttfo["unit"] != "ms" or not ttfo["value"] > 0:
                        raise ValueError("unexpected first-output metric")
                    outcomes[key]["clientTtfoNs"] = round(ttfo["value"] * NS_PER_MS)
    return outcomes, phases


def value(attrs, key):
    return next(iter(attrs.get(key, {}).values()), None)


def traces(path, outcomes, *, fields=None):
    groups = defaultdict(dict)
    span_counts = Counter()
    with path.open("rb") as stream:
        for line in stream:
            packet = json.loads(line)
            for resource in packet["resourceSpans"]:
                service = next(a["value"]["stringValue"] for a in resource["resource"]["attributes"]
                               if a["key"] == "service.name")
                for scope in resource["scopeSpans"]:
                    for row in scope["spans"]:
                        name = row["name"]
                        span_counts[name] += 1
                        if fields is not None:
                            fields["spanAttributes"].update(a["key"] for a in row.get("attributes", ()))
                            for event in row.get("events", ()):
                                fields["eventAttributes"].update(a["key"] for a in event.get("attributes", ()))
                                fields["eventNames"].add(event["name"].split(" for stream ", 1)[0])
                        if name not in ("http-request", "engine.generate", "request.dispatch", "worker.admission",
                                        "response.streaming.decode", "worker.operation.prefill", "handle_payload"):
                            continue
                        attrs = {field["key"]: field["value"] for field in row.get("attributes", [])}
                        request = value(attrs, "request_id" if name == "http-request" else "dynamo.request.id")
                        identity = None
                        ttft = None
                        if name == "http-request":
                            external = value(attrs, "x_request_id")
                            measured = value(attrs, "ttft_ms")
                            if external not in outcomes or not request or measured is None:
                                continue
                            kind = "http"
                            identity = (external,)
                            ttft = round(float(measured) * NS_PER_MS)
                        elif name == "handle_payload":
                            if (service != "dynamo-prefill" or value(attrs, "component") != "prefill"
                                    or value(attrs, "endpoint") != "generate"):
                                continue
                            kind = (name, "prefill")
                            request = value(attrs, "request_id")
                            identity = (value(attrs, "instance_id"),)
                        else:
                            role = value(attrs, "disagg_role" if name == "engine.generate" else "dynamo.operation.role")
                            if role not in ("prefill", "decode"):
                                continue
                            kind = (name, role)
                            if name != "engine.generate":
                                identity = tuple(value(attrs, key) for key in (
                                    "dynamo.instance.id", "dynamo.process.epoch", "dynamo.operation.id"))
                        span = Span(row["spanId"], row.get("parentSpanId"), service, int(row["startTimeUnixNano"]),
                                    int(row["endTimeUnixNano"]), identity, request, ttft)
                        slots = groups[row["traceId"]].setdefault(kind, set())
                        slots.add(span)
    return groups, span_counts


def serving_spans(group):
    if len(group.get("http", ())) != 1:
        return None, "ambiguous_http"
    stages = (("request.dispatch", "prefill"), ("engine.generate", "prefill"), ("request.dispatch", "decode"),
              ("engine.generate", "decode"), ("worker.admission", "decode"), ("response.streaming.decode", "decode"))
    if any(key not in group for key in stages):
        return None, "missing_span"
    if any(len(group[key]) != 1 for key in stages):
        return None, "ambiguous_span"
    http = next(iter(group["http"]))
    pd, prefill, dd, decode, admit, stream = (next(iter(group[key])) for key in stages)
    if (http.service != "dynamo-frontend" or pd.service != "dynamo-prefill" or dd.service != "dynamo-decode"
            or any(span.request != http.request or not all(span.identity) for span in (pd, dd, admit, stream))
            or admit.identity != dd.identity or stream.identity != dd.identity
            or (prefill.parent, prefill.service) != (pd.span_id, pd.service)
            or (decode.parent, decode.service) != (dd.span_id, dd.service)
            or admit.service != dd.service or stream.service != dd.service):
        return None, "operation_mismatch"
    if (not pd.start <= prefill.start < prefill.end <= pd.end
            or not admit.start <= admit.end <= dd.start <= decode.start < decode.end <= dd.end <= stream.start <= stream.end):
        return None, "unordered_local_spans"
    return (http, prefill, decode, admit), "joined"


def joined(group, client):
    spans, reason = serving_spans(group)
    if spans is None:
        return None, reason
    http, prefill, decode, admit = spans
    if (http.ttft <= 0 or http.start + http.ttft > http.end
            or abs(http.start + http.ttft - decode.end) > 10 * NS_PER_MS
            or prefill.end > decode.start + 10 * NS_PER_MS):
        return None, "first_token_anchor_mismatch"
    intervals = {"serverTtftNs": http.ttft, "prefillGenerateNs": prefill.end - prefill.start,
                 "decodeGenerateNs": decode.end - decode.start, "decodeAdmissionNs": admit.end - admit.start}
    if sum(v for k, v in intervals.items() if k != "serverTtftNs") > min(http.ttft, client["clientTtftNs"]):
        return None, "intervals_exceed_ttft"
    return intervals, "joined"


def prefill_placement(group, endpoint_hosts):
    names = ("request.dispatch", "worker.operation.prefill", "worker.admission", "handle_payload")
    candidates = [group.get((name, "prefill"), ()) for name in names]
    if any(len(items) != 1 for items in candidates):
        return None, "missing_or_ambiguous_prefill_placement_span"
    dispatch, operation, admission, handler = (next(iter(items)) for items in candidates)
    if (dispatch.parent != operation.span_id or operation.parent != handler.span_id
            or admission.parent != handler.span_id or dispatch.identity != operation.identity
            or admission.identity != operation.identity or dispatch.request != operation.request
            or admission.request != operation.request or handler.request != operation.request
            or any(span.service != "dynamo-prefill" for span in (dispatch, operation, admission, handler))
            or not handler.start <= admission.start <= admission.end <= operation.start <= dispatch.start
            or not dispatch.end <= operation.end <= handler.end):
        return None, "prefill_parent_or_operation_mismatch"
    physical = endpoint_hosts.get(handler.identity[0])
    if physical is None:
        return None, "prefill_endpoint_not_mapped"
    worker, node = physical
    return (worker, dispatch.identity[1], dispatch.identity[0] != node, admission.end - admission.start), "joined"


def correlate(groups, outcomes, endpoint_hosts, *, attempts=None, first_token_attempts=None):
    links = defaultdict(list)
    for trace_id, group in groups.items():
        for http in group.get("http", ()):
            links[http.identity[0]].append((trace_id, group))
    reasons = Counter()
    placement_reasons = Counter()
    epoch_workers = {}
    for key, row in outcomes.items():
        matches = links.get(key, ())
        if not matches:
            reasons["missing_http"] += 1
        elif len(matches) != 1 or len(matches[0][1]["http"]) != 1:
            reasons["ambiguous_http"] += 1
        else:
            trace_id, group = matches[0]
            row["stages"], reason = joined(group, row)
            reasons[reason] += 1
            if row["stages"] is not None and first_token_attempts is not None:
                request = next(iter(group["http"])).request
                prefill = next(iter(group[("engine.generate", "prefill")]))
                decode = next(iter(group[("engine.generate", "decode")]))
                token_attempt = {"offerId": key, "prefillSpanId": prefill.span_id, "decodeSpanId": decode.span_id}
                if first_token_attempts.setdefault((trace_id, request), token_attempt) != token_attempt:
                    raise ValueError("one first-token attempt identifies multiple client offers")
            if row["stages"] is not None and endpoint_hosts:
                placement, status = prefill_placement(group, endpoint_hosts)
                placement_reasons[status] += 1
                if placement is not None:
                    worker, epoch, differs, interval = placement
                    if attempts is not None:
                        request = next(iter(group["http"])).request
                        handler = next(iter(group[("handle_payload", "prefill")]))
                        prefill = next(iter(group[("engine.generate", "prefill")]))
                        attempt = {"externalId": key, "host": endpoint_hosts[handler.identity[0]][1],
                                   "prefillSpanId": prefill.span_id}
                        if attempts.setdefault((trace_id, request), attempt) != attempt:
                            raise ValueError("a Dynamo trace and request identify multiple client offers")
                    if epoch_workers.setdefault(epoch, worker) != worker:
                        raise ValueError("one prefill process passed the placement join on multiple physical workers")
                    row.update(prefillWorker=worker, prefillLifecycleLabelDiffers=differs)
                    stages = row["stages"]
                    if interval + sum(v for key, v in stages.items() if key != "serverTtftNs") <= min(
                            stages["serverTtftNs"], row["clientTtftNs"]):
                        stages["prefillAdmissionNs"] = interval
                    else:
                        placement_reasons["prefill_admission_exceeds_ttft_budget"] += 1
    return dict(reasons), dict(placement_reasons)


def rail_check(path):
    ranks = {}
    with path.open(errors="replace") as stream:
        for line in stream:
            if match := POOL.search(line):
                devices = tuple(item.strip() for item in match[2].split(","))
                if match[1] in ranks and ranks[match[1]] != devices:
                    raise ValueError("inconsistent KV pool device startup readback")
                ranks[match[1]] = devices
    return {"ranksWithReadback": len(ranks), "ranksWithAllFourRails": sum(devices == RAILS for devices in ranks.values())}


def pool_windows(path, start, end):
    previous = {}
    totals = Counter()
    reads_ms, waits_ms, remote_gpu_gib, host_gib, local_gib = 0.0, 0.0, 0.0, 0.0, 0.0
    max_read_ms, max_wait_ms = 0.0, 0.0
    with path.open(errors="replace") as stream:
        for line in stream:
            if not (match := POOL_STATS.search(line)):
                continue
            time, rank, loads, failed, _gib, wait, wait_max, read, read_max, gpu, host, local = match.groups()
            at = datetime.strptime(time, "%m/%d/%Y-%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            before = previous.get(rank)
            previous[rank] = at
            # The logger has one-second resolution. Omit windows crossing a profiling boundary.
            if before is None or not start + 1 <= before < at <= end - 1:
                continue
            count = int(loads)
            totals.update(windows=1, activeWindows=int(count > 0), rankLoads=count, failedRankLoads=int(failed))
            reads_ms += count * float(read)
            waits_ms += count * float(wait)
            max_read_ms = max(max_read_ms, float(read_max))
            max_wait_ms = max(max_wait_ms, float(wait_max))
            remote_gpu_gib += float(gpu)
            host_gib += float(host)
            local_gib += float(local)
    if not totals["windows"]:
        raise ValueError("no fully inside-window KV pool readbacks")
    count = totals["rankLoads"]
    return {**totals, "loadWeightedReadMeanMs": round(reads_ms / count, 2) if count else None,
            "loadWeightedWaitMeanMs": round(waits_ms / count, 2) if count else None,
            "maxReadMs": max_read_ms if count else None, "maxWaitMs": max_wait_ms if count else None,
            "remoteGpuGiB": round(remote_gpu_gib, 2), "remoteHostGiB": round(host_gib, 2),
            "selfGiB": round(local_gib, 2)}


def prefill_logs(worker_zero, peers):
    by_worker = {"prefillWorker0": worker_zero}
    for path in peers:
        match = re.search(r"_prefill_w([123])\.out$", path.name)
        if not match or f"prefillWorker{match[1]}" in by_worker:
            raise ValueError("peer logs must identify distinct prefill workers 1 to 3")
        by_worker[f"prefillWorker{match[1]}"] = path
    return by_worker


def prefill_endpoints(worker_logs):
    hosts = {}
    for worker, path in worker_logs.items():
        node = path.name.split("_prefill_w", 1)[0]
        matches = []
        with path.open(errors="replace") as stream:
            for line in stream:
                if match := PREFILL_ENDPOINT.search(ANSI.sub("", line)):
                    matches.append(match[1])
        if len(matches) != 1 or matches[0] in hosts or node in [node for _, node in hosts.values()]:
            raise ValueError("expected one distinct retired endpoint and node per archived prefill worker")
        hosts[matches[0]] = (worker, node)
    return hosts


def lean_rows(rows, *, workload=False):
    fields = ("clientTtftNs", "stages", "reportedPrompt") if workload else ("clientTtftNs", "stages")
    return [{key: row[key] for key in fields} for row in rows]


def prefill_cohorts(lean, rows, workers, tail_ns):
    by_worker = defaultdict(list)
    for row in rows:
        if "prefillWorker" in row:
            by_worker[row["prefillWorker"]].append(row)
    result = {}
    for worker in workers:
        group = by_worker[worker]
        if not group:
            continue
        workload = defaultdict(list)
        for row in group:
            reported = row["reportedPrompt"]
            if reported is None:
                workload["unknown"].append(row)
                continue
            prompt, cached = reported["tokens"], reported["cacheReadTokens"]
            band = next((ceiling for ceiling in (4096, 16384, 65536) if prompt < ceiling), None)
            band_name = f"lt-{band}" if band is not None else "gte-65536"
            hit = "half-or-more" if 2 * cached >= prompt else "less-than-half"
            workload[f"{band_name}:{hit}"].append(row)
        cohorts = {}
        for key, offers in sorted(workload.items()):
            ordered = sorted(row["stages"]["prefillGenerateNs"] for row in offers)
            cohorts[key] = {"requests": len(offers), "prefillGenerateP90Ns": ordered[(90 * len(ordered) + 99) // 100 - 1],
                            "requestsAtOrAboveWholeRunP90": sum(row["clientTtftNs"] >= tail_ns for row in offers)}
        verdict = check(lean, {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": lean_rows(group)}, "accepted")
        result[worker] = {"leanVerdict": verdict,
                          "lifecycleInstanceLabelDiffers": sum(row["prefillLifecycleLabelDiffers"] for row in group),
                          "requestsAtOrAboveWholeRunP90": sum(row["clientTtftNs"] >= tail_ns for row in group),
                          "reportedPromptAndCacheBands": cohorts}
    return result


def check(lean, payload, expected, *, command="check-serving-trace-tail"):
    with tempfile.TemporaryDirectory(prefix="dyno-glm-c640-") as directory:
        path = Path(directory) / "input.json"
        path.write_bytes(json_bytes(payload))
        result = subprocess.run([str(lean), command, str(path)], text=True,
                                capture_output=True, timeout=120)
    verdict = json.loads(result.stdout)
    valid = (expected,) if isinstance(expected, str) else expected
    if verdict.get("status") not in valid or (result.returncode == 0) != (verdict.get("status") == "accepted"):
        raise ValueError(f"unexpected Lean verdict: {verdict}")
    return verdict


def audit(args):
    job, benchmark = load_one(args.job), load_one(args.benchmark)
    if (str(job["run_id"]) != RUN or job["slurm_job_id"] != JOB or job["outcome"] != "success"
            or job["conc"] != 640 or benchmark["conc"] != 640 or benchmark["num_gpus"] != 48
            or job["image"] != benchmark["image"] or job["recipe_fingerprint"] != benchmark["recipe_fingerprint"]):
        raise ValueError("unexpected GLM c640 run identity")
    outcomes, phases = clients(args.client)
    accounting = benchmark["request_accounting"]
    if (len(outcomes), phases["warmup"], sum(phases.values())) != (
            accounting["records_profiled"], accounting["records_warmup_dropped"], accounting["records_total"]):
        raise ValueError("client ledger disagrees with benchmark accounting")
    with ZipFile(args.client) as archive:
        window = json.loads(archive.read(PROFILE_WINDOW))
    start, end = window["benchmark_start_time_unix"], window["benchmark_end_time_unix"]
    if (window["max_concurrency"] != 640 or window["completed"] != len(outcomes)
            or not datetime.fromisoformat(job["slurm_started_at"]).timestamp() <= start < end
            <= datetime.fromisoformat(job["slurm_ended_at"]).timestamp()):
        raise ValueError("KV pool readbacks must be bounded by the measured client window")
    worker_logs = prefill_logs(args.prefill_log, args.prefill_peer_log)
    endpoints = prefill_endpoints(worker_logs) if len(worker_logs) == 4 else {}
    groups, spans = traces(args.trace, outcomes)
    coverage, placement = correlate(groups, outcomes, endpoints)
    del groups
    payload = {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": lean_rows(outcomes.values(), workload=True)}
    verdict = check(args.lean, payload, "accepted")
    if verdict["details"]["joinedRequests"] != coverage["joined"]:
        raise ValueError("Lean and the trace join disagree about coverage")
    latency = benchmark["request_metrics"]["latency"]
    if abs(verdict["details"]["clientP90Ns"] - latency["ttft"]["p90"] * 1_000_000_000) > NS_PER_MS:
        raise ValueError("Lean and native p90 differ by more than one millisecond")
    control = {"clientTtftNs": 10, "stages": {
        "serverTtftNs": 9, "prefillGenerateNs": 8, "decodeGenerateNs": 3, "decodeAdmissionNs": 1,
    }}
    negative = check(args.lean, {**payload, "rows": [control]}, "rejected")
    pool_logs = {**worker_logs, "decodeWorker0": args.decode_log}
    return {"schemaVersion": 1, "kind": "glm53-c640-serving-trace-tail", "model": "GLM-5.3", "hardware": "GB300",
            "slurmJobId": JOB, "workflowRunId": RUN, "image": job["image"], "recipeFingerprint": job["recipe_fingerprint"],
            "runSourceRevision": job["versions"]["inferencex_sha"], "concurrency": 640, "servingGpus": 48,
            "measurementSeconds": benchmark["request_metrics"]["throughput"]["duration_seconds"],
            "profiledErrors": accounting["records_error_dropped"], "warmupRequests": phases["warmup"],
            "nativeTtftP90Ms": latency["ttft"]["p90"] * 1000, "nativeItlP90Ms": latency["itl"]["p90"] * 1000,
            "nativeTotalTokensPerSecondPerGpu": benchmark["request_metrics"]["throughput"]["per_gpu"]["total_tput_tps"],
            "clientJoinCoverage": coverage, "traceSpanCounts": dict(spans), "crossClockAnchorToleranceMs": 10,
            "prefillPlacementCoverage": placement,
            "prefillPlacementCohorts": prefill_cohorts(args.lean, outcomes.values(), worker_logs,
                                                       verdict["details"]["clientP90Ns"]),
            "configuredPoolRails": {worker: rail_check(path) for worker, path in pool_logs.items()},
            "poolRankWindows": {worker: pool_windows(path, start, end) for worker, path in pool_logs.items()},
            "leanVerdict": verdict, "impossibleIntervalBudgetControl": negative["reason"], "artifactIds": ARTIFACTS,
            "inputSha256": {name: sha256(getattr(args, name)) for name in (
                "job", "benchmark", "client", "trace", "prefill_log", "decode_log")},
            "prefillPeerLogsSha256": {worker: sha256(path) for worker, path in worker_logs.items()
                                      if worker != "prefillWorker0"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "benchmark", "client", "trace", "prefill-log", "decode-log", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prefill-peer-log", type=Path, action="append", default=[])
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(audit(args)))


if __name__ == "__main__":
    main()
