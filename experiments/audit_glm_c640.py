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


def clients(path):
    outcomes = {}
    seen = set()
    phases = Counter()
    with ZipFile(path) as archive, archive.open(PROFILE) as stream:
        for line in stream:
            row = json.loads(line)
            meta = row["metadata"]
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
                outcomes[key] = {"clientTtftNs": round(ttft["value"] * NS_PER_MS), "stages": None}
    return outcomes, phases


def value(attrs, key):
    return next(iter(attrs.get(key, {}).values()), None)


def traces(path, outcomes):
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
                        if name not in ("http-request", "engine.generate", "request.dispatch",
                                        "worker.admission", "response.streaming.decode"):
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
                        else:
                            role = value(attrs, "disagg_role" if name == "engine.generate" else "dynamo.operation.role")
                            if role not in ("prefill", "decode") or (name == "worker.admission" and role != "decode"):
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


def joined(group, client):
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
    if (http.ttft <= 0 or http.start + http.ttft > http.end
            or abs(http.start + http.ttft - decode.end) > 10 * NS_PER_MS
            or prefill.end > decode.start + 10 * NS_PER_MS):
        return None, "first_token_anchor_mismatch"
    intervals = {"serverTtftNs": http.ttft, "prefillGenerateNs": prefill.end - prefill.start,
                 "decodeGenerateNs": decode.end - decode.start, "decodeAdmissionNs": admit.end - admit.start}
    if sum(v for k, v in intervals.items() if k != "serverTtftNs") > min(http.ttft, client["clientTtftNs"]):
        return None, "intervals_exceed_ttft"
    return intervals, "joined"


def correlate(groups, outcomes):
    links = defaultdict(list)
    for group in groups.values():
        for http in group.get("http", ()):
            links[http.identity[0]].append(group)
    reasons = Counter()
    for key, row in outcomes.items():
        matches = links.get(key, ())
        if not matches:
            reasons["missing_http"] += 1
        elif len(matches) != 1 or len(matches[0]["http"]) != 1:
            reasons["ambiguous_http"] += 1
        else:
            row["stages"], reason = joined(matches[0], row)
            reasons[reason] += 1
    return dict(reasons)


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


def check(lean, payload, expected):
    with tempfile.TemporaryDirectory(prefix="dyno-glm-c640-") as directory:
        path = Path(directory) / "input.json"
        path.write_bytes(json_bytes(payload))
        result = subprocess.run([str(lean), "check-serving-trace-tail", str(path)], text=True,
                                capture_output=True, timeout=120)
    verdict = json.loads(result.stdout)
    if verdict.get("status") != expected or (result.returncode == 0) != (expected == "accepted"):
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
    groups, spans = traces(args.trace, outcomes)
    coverage = correlate(groups, outcomes)
    del groups
    payload = {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": list(outcomes.values())}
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
    worker_logs = prefill_logs(args.prefill_log, args.prefill_peer_log)
    pool_logs = {**worker_logs, "decodeWorker0": args.decode_log}
    return {"schemaVersion": 1, "kind": "glm53-c640-serving-trace-tail", "model": "GLM-5.3", "hardware": "GB300",
            "slurmJobId": JOB, "workflowRunId": RUN, "image": job["image"], "recipeFingerprint": job["recipe_fingerprint"],
            "runSourceRevision": job["versions"]["inferencex_sha"], "concurrency": 640, "servingGpus": 48,
            "measurementSeconds": benchmark["request_metrics"]["throughput"]["duration_seconds"],
            "profiledErrors": accounting["records_error_dropped"], "warmupRequests": phases["warmup"],
            "nativeTtftP90Ms": latency["ttft"]["p90"] * 1000, "nativeItlP90Ms": latency["itl"]["p90"] * 1000,
            "nativeTotalTokensPerSecondPerGpu": benchmark["request_metrics"]["throughput"]["per_gpu"]["total_tput_tps"],
            "clientJoinCoverage": coverage, "traceSpanCounts": dict(spans), "crossClockAnchorToleranceMs": 10,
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
