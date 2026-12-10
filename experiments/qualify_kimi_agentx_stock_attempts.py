"""Exercise the pinned AgentX HTTP transport and the stock prefill checker."""

import argparse
import asyncio
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from socket import socket
from tempfile import TemporaryDirectory
from threading import Thread
from time import time_ns

from dynosim.capture import json_bytes, rows_bytes, sha256
from .check_glm_pair_witness import LEAN
from .check_kimi_agentx_stock_prefill import KIND, NANO, verify
from .glm_agentx_send_capture import ATTEMPTS_DIR, HARNESS_VERSION, PHASE_KIND, install
from .glm_fixed_offers import read_journals
from .kimi_agentx_single_prefill import ENGINE_START, GENERATE, SCOPE
from .qualify_kimi_prefill_stage_timing import exercise, scheduler_parts
from .stage_kimi_prefill_reuse import SCHEDULER, stage
from .vllm_prefill_reuse_shadow import PREFILL_RESULT_MARKER


JOB = "501"
SUCCESS = ("hit-outside", "zero-reuse-opening", "hit-following")
REFUSED = "connection-refused"


def exercise_transport(journal):
    from aiperf.timing.phase import publisher
    from aiperf.transports import aiohttp_client, aiohttp_trace

    original_publisher = publisher.PhasePublisher.publish_phase_start
    seen = set()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.add(self.headers["X-Request-ID"])
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, socket() as refused:
        refused.bind(("127.0.0.1", 0))
        runner = Thread(target=server.serve_forever, daemon=True)
        runner.start()
        origin = time_ns() // 1000 * 1000
        close = install(journal, JOB, capture_attempts=True)

        async def capture():
            client = aiohttp_client.AioHttpClient(timeout=2)

            async def send(request, port):
                url = f"http://127.0.0.1:{port}/v1/chat/completions"
                reply = await client.post_request(url, b"{}", {"X-Request-ID": request, "Content-Type": "application/json"})
                expected_error = request == REFUSED
                if (reply.error is not None) != expected_error or (not expected_error and reply.status != 200):
                    raise ValueError("native HTTP fixture did not exercise success and refused connection")
                return reply.timestamp_ns

            try:
                recorded = {SUCCESS[0]: await send(SUCCESS[0], server.server_port)}
                await asyncio.sleep(1.5)
                recorded[SUCCESS[1]] = await send(SUCCESS[1], server.server_port)
                recorded[REFUSED] = await send(REFUSED, refused.getsockname()[1])
                await asyncio.sleep(20)
                recorded[SUCCESS[2]] = await send(SUCCESS[2], server.server_port)
                return recorded
            finally:
                await client.close()

        try:
            stamps = asyncio.run(capture())
        finally:
            close()
            aiohttp_client.create_aiohttp_trace_config = aiohttp_trace.create_aiohttp_trace_config
            publisher.PhasePublisher.publish_phase_start = original_publisher
            server.shutdown()
            runner.join()
    if seen != set(SUCCESS):
        raise ValueError("the refused request unexpectedly reached the loopback HTTP server")
    phases = [{"kind": PHASE_KIND, "jobId": JOB, "phase": phase, "originUnixNs": stamp}
              for phase, stamp in (("warmup", origin - NANO), ("profiling", origin))]
    (journal / "phases.jsonl").write_bytes(rows_bytes(phases))
    sends, _ = read_journals(journal, JOB)
    if set(sends) != seen or any(digest != sha256(b"{}") for _, digest in sends.values()):
        raise ValueError("the attempt recorder changed the separate body digest journal")
    return origin, stamps


def fixture_inputs(root, source, origin, stamps):
    def put(name, data):
        path = root / name
        path.write_bytes(data)
        return path

    staged = root / "overlay"
    manifest = stage(source, staged, agentx_stock=True)
    parts = scheduler_parts(staged / SCHEDULER, prefill_window=True)
    events = []
    for offer, ttft_ns in zip(SUCCESS, (2000, 3000, 4000), strict=True):
        recorded, _ = exercise(parts, offer, True, completed_ns=ttft_ns // 2)
        events.extend(recorded)
    native = put("native.log", ("\n".join(events) + "\n").encode())
    native_without_endpoint = put("incomplete.log", b"".join(
        line + b"\n" for line in native.read_bytes().splitlines()
        if not (line.startswith(PREFILL_RESULT_MARKER.encode()) and SUCCESS[2].encode() in line)))
    plan = put("plan.json", json_bytes({"schemaVersion": 1, "kind": KIND, "burstOffsetNs": NANO,
                                       "durationSeconds": 121, "concurrency": 56, "model": "fixture-kimi"}))
    frontend = put("frontend.jsonl", rows_bytes([
        {"event_type": "request_end", "request": {"request_id": offer, "x_request_id": offer, "input_tokens": 32,
         "output_tokens": 2, "ttft_ms": ttl, "worker": {"prefill_worker_id": 101, "prefill_dp_rank": 0}}}
        for offer, ttl in zip(SUCCESS, (0.002, 0.003, 0.004), strict=True)]))
    layout = put("topology.json", json_bytes({"schemaVersion": 1, "kind": "prefill-reuse-shadow-topology",
                                            "ranks": [{"scope": "fixture-prefill", "engineDpRank": 0,
                                                       "workerId": 101, "dpRank": 0}]}))

    def client_record(request):
        metadata = {"x_request_id": request, "benchmark_phase": "profiling", "request_start_ns": stamps[request],
                    "was_cancelled": False, "context_overflow_skip": False}
        if request == REFUSED:
            return {"metadata": metadata, "error": {"type": "connection_error"}, "metrics": {}}
        return {"metadata": metadata, "metrics": {"usage_prompt_tokens": {"unit": "tokens", "value": 32},
                                                 "usage_completion_tokens": {"unit": "tokens", "value": 2}}}

    def summary(count):
        return json_bytes({"aiperf_version": HARNESS_VERSION, "request_count": {"unit": "requests", "avg": count},
            "start_time": datetime.fromtimestamp(origin // NANO, timezone.utc).replace(
                microsecond=origin % NANO // 1000).isoformat(),
            "input_config": {"models": {"items": [{"name": "fixture-kimi"}]},
                             "phases": [{"kind": "profiling", "timing_mode": "agentic_replay", "duration": 121,
                                         "concurrency": 56}]}})

    profile = put("profile.jsonl", rows_bytes([client_record(request) for request in (*SUCCESS, REFUSED)]))
    profile_no_error = put("profile-clean.jsonl", rows_bytes([client_record(request) for request in SUCCESS]))
    summary_path = put("summary.json", summary(len(SUCCESS)))
    return manifest, plan, profile, profile_no_error, summary_path, frontend, native, native_without_endpoint, layout


def qualify(source, lean):
    with TemporaryDirectory(prefix="kimi-agentx-attempts-") as folder:
        root = Path(folder)
        journal = root / "journal"
        origin, stamps = exercise_transport(journal)
        manifest, plan, profile, clean, summary, frontend, native, incomplete, layout = fixture_inputs(
            root, source, origin, stamps)
        plan_sha = sha256(plan.read_bytes())
        attempts, = (journal / ATTEMPTS_DIR).glob("*.jsonl")
        attempts_raw = attempts.read_bytes()

        def inspect(profile_path, logs=(native,), frontend_path=frontend):
            return verify(plan, plan_sha, JOB, journal, profile_path, summary, frontend_path, logs, layout, lean)

        observed = inspect(profile)
        absent = inspect(clean)
        for receipt, reason in ((observed, "client_error"), (absent, "no_client_profile")):
            verdict = receipt["leanVerdict"]
            windows = verdict["details"]["stockFrontendTtftScreen"]
            if (verdict["status"] != "inconclusive" or receipt["missingBeforeNativeJoin"] != {reason: 1}
                    or (windows["fullRun"]["offers"], windows["fullRun"]["completeOffers"]) != (4, 3)
                    or (windows["discovery"]["offers"], windows["discovery"]["completeOffers"]) != (2, 1)
                    or windows["heldOut"]["observedP90Ns"] != 4000):
                raise ValueError("a refused request was removed from its denominator or changed the disjoint window")
        refused_row, = [line for line in attempts_raw.splitlines() if json.loads(line)["requestId"] == REFUSED]
        attempts.write_bytes(attempts_raw + refused_row + b"\n")
        try:
            inspect(profile)
        except ValueError as exc:
            if "duplicate" not in str(exc):
                raise
        else:
            raise ValueError("a repeated client attempt was accepted")
        attempts.write_bytes(b"\n".join(line for line in attempts_raw.splitlines() if line != refused_row) + b"\n")
        control = inspect(clean)["leanVerdict"]
        windows = control["details"]["stockFrontendTtftScreen"]
        if (control["status"] != "accepted" or (windows["fullRun"]["offers"], windows["fullRun"]["observedP90Ns"],
                windows["discovery"]["observedP90Ns"], windows["heldOut"]["observedP90Ns"]) != (3, 4000, 3000, 4000)):
            raise ValueError("complete fixture did not reproduce the frontend TTFT windows")
        zero = windows["discovery"]["nativeZeroReuse"]
        if (zero["offers"], zero["enqueueToScheduleP90Ns"], zero["scheduleToResultP90Ns"],
                zero["removeEnqueueToSchedule"]["optimisticP90Ns"], zero["removeScheduleToResult"]["optimisticP90Ns"],
                windows["fullRun"]["nativeZeroReuse"]["removeScheduleToResult"]["optimisticP90Ns"],
                windows["heldOut"]["nativeZeroReuse"]["offers"]) != (1, 888, 500, 2112, 2500, 4000, 0):
            raise ValueError("native zero-reuse stages did not preserve the all-offer TTFT denominator")
        missing = inspect(clean, (incomplete,))["leanVerdict"]
        if missing["status"] != "inconclusive" or missing["details"]["stockFrontendTtftScreen"]["heldOut"]["completeOffers"] != 0:
            raise ValueError("a missing native endpoint qualified")
        early = root / "short-frontend.jsonl"
        trace_rows = [json.loads(row) for row in frontend.read_bytes().splitlines()]
        trace_rows[-1]["request"]["ttft_ms"] = 0.0001
        early.write_bytes(rows_bytes(trace_rows))
        short = inspect(clean, frontend_path=early)["leanVerdict"]
        if short["status"] != "inconclusive" or short["details"]["stockFrontendTtftScreen"]["heldOut"]["completeOffers"] != 0:
            raise ValueError("an end-to-end latency shorter than the native prefill interval qualified")
        for row in trace_rows:
            del row["request"]["worker"]["prefill_dp_rank"]
        trace_rows[-1]["request"]["ttft_ms"] = 0.004
        rankless = root / "rankless.jsonl"
        rankless.write_bytes(rows_bytes(trace_rows))
        runtime_native = root / "prefill-native.log"
        runtime_native.write_bytes(native.read_bytes().replace(b'"fixture-prefill"', json.dumps(SCOPE).encode()))
        registration = root / "leader.log"
        startup = (f"{ENGINE_START} tensor_parallel_size=8, pipeline_parallel_size=1, data_parallel_size=1, "
                   f"decode_context_parallel_size=8\n{GENERATE}\n")

        def check_registration(worker_id):
            registration.write_text(startup + "Successfully unregistered endpoint instance from discovery "
                                     f"- worker removed from routing pool instance_id={worker_id}\n")
            return verify(plan, plan_sha, JOB, journal, clean, summary, rankless, (runtime_native,), None, lean,
                          registration_log=registration)

        registered = check_registration(101)
        foreign = check_registration(222)
        if (registered["leanVerdict"]["status"] != "accepted" or "prefillRegistrationLogSha256" not in registered["sources"]
                or foreign["leanVerdict"]["status"] != "inconclusive" or foreign["frontendPlacementsJoined"] != 0):
            raise ValueError("a rankless frontend trace did not require matching registration evidence")
    return {"schemaVersion": 1, "kind": KIND + "-attempt-fixture", "clientVersion": HARNESS_VERSION,
            "scope": "Pinned AgentX transport over CPU loopback with scripted frontend and native scheduler events",
            "engineRevision": manifest["engineRevision"], "refusedBeforeServerArrival": True,
            "refusedRetainedWithAndWithoutClientRecord": True, "duplicateAttemptRejected": True,
            "missingNativeEndpointInconclusive": True, "shortFrontendTtftInconclusive": True,
            "independentBodyDigestsPreserved": True, "ranklessFrontendRequiredMatchingRegistration": True,
            "completeControlVerdict": control,
            "refusedControlVerdict": observed["leanVerdict"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))
