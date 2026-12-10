"""Replay a small fixed workload through the native AgentX scheduler and profile exporter."""

import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import sleep, time_ns
from zipfile import ZipFile

from dynosim.capture import json_bytes, rows_bytes
from .audit_glm_c640 import PROFILE
from .glm_agentx_send_capture import HARNESS_VERSION, JOURNAL_DIR, RUBIN_CLIENT_VERSION
from .glm_fixed_offers import (
    MAX_SEND_TOLERANCE_NS, audit_profile_turns, check_sends, normalize_journals, profile_metadata, read_plan,
)
from .glm_phase_profile_control import phase_origin


def inputs(directory, *, two_turns=False):
    import orjson

    trace = []
    offers = []
    for index in range(12):
        name, offset = f"offer-{index}", 1000 + index * 90
        messages = [{"role": "user", "content": "one " * (index + 1)}]
        identity = {}
        if two_turns:
            conversation, turn = divmod(index, 2)
            name, offset = f"session-{conversation}", 1000 + conversation * 200 + turn * 100
            identity = {"conversationId": name, "turnIndex": turn}
            messages = [{"role": "user", "content": "one " * (conversation + 1)}]
            if turn:
                messages.extend([{"role": "assistant", "content": "first second"},
                                 {"role": "user", "content": "continue"}])
        payload = {"model": "mock-model", "messages": messages,
                   "stream": True, "max_tokens": 2, "stream_options": {"include_usage": True}}
        trace.append({"session_id": name, "timestamp": offset, "payload": payload})
        offers.append({"offerId": f"offer-{index}", **identity, "phase": "profiling", "scheduledNs": offset * 1_000_000,
                       "bodySha256": sha256(orjson.dumps(payload)).hexdigest()})
    data = directory / "offers.jsonl"
    # AIPerf serializes these raw payloads with orjson and preserves object field order.
    data.write_bytes(b"\n".join(orjson.dumps(row) for row in trace) + b"\n")
    plan = json_bytes({"schemaVersion": 1, "kind": "glm-fixed-offer-plan", "sendToleranceNs": MAX_SEND_TOLERANCE_NS,
                       "offers": offers})
    (directory / "fixed-offers.json").write_bytes(plan)
    return data


class LoopbackServer(ThreadingHTTPServer):
    def handle_error(self, request, address):
        if not isinstance(sys.exception(), (BrokenPipeError, ConnectionResetError)):
            super().handle_error(request, address)


def native_replay(directory, tokenizer, *, preconnect, rubin=False, two_turns=False, first_response_delay_ms=0):
    file = inputs(directory, two_turns=two_turns)
    hashes = {}
    health_connections, requests_on_health_connections = set(), set()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def respond(self, payload, content_type="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/health":
                health_connections.add(self.client_address)
            self.respond(b'{"object":"list","data":[{"id":"mock-model","object":"model"}]}')

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if request_id := self.headers.get("X-Request-ID"):
                hashes[request_id] = sha256(raw).hexdigest()
                if self.client_address in health_connections:
                    requests_on_health_connections.add(request_id)
            if first_response_delay_ms and len(json.loads(raw)["messages"]) == 1:
                sleep(first_response_delay_ms / 1000)
            frames = [
                {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "first"}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"content": " second"}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8,
                           "prompt_tokens_details": {"cached_tokens": 0}}},
            ]
            common = {"id": "fixture", "object": "chat.completion.chunk", "model": "mock-model", "created": 1}
            content = b"".join(b"data: " + json.dumps({**common, **frame}).encode() + b"\n\n" for frame in frames)
            self.respond(content + b"data: [DONE]\n\n", "text/event-stream")

    job = "789"
    artifacts = directory / "artifacts"
    journals = directory / JOURNAL_DIR
    mirror = directory / "phase-clock"
    with LoopbackServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        url = f"http://127.0.0.1:{server.server_port}"
        if rubin:
            command = [sys.executable, "-B", "-m", "aiperf", "profile", "--model", "mock-model",
                       "--url", url, "--endpoint", "/v1/chat/completions", "--endpoint-type", "chat",
                       "--tokenizer", str(tokenizer), "--streaming", "--use-server-token-count",
                       "--input-file", str(file), "--custom-dataset-type", "mooncake_trace", "--fixed-schedule",
                       "--fixed-schedule-start-offset", "0",
                       "--concurrency", "4", "--workers-max", "2", "--random-seed", "42", "--no-gpu-telemetry",
                       "--no-server-metrics",
                       "--export-level", "records", "--output-artifact-dir", str(artifacts)]
        else:
            config = {"schemaVersion": "2.0", "randomSeed": 42, "benchmark": {
                "model": "mock-model", "endpoint": {"url": url + "/v1/chat/completions", "type": "chat",
                                                   "streaming": True, "use_server_token_count": True},
                "dataset": {"type": "file", "path": str(file), "format": "mooncake_trace"},
                "phases": {"type": "fixed_schedule", "autoOffset": False, "concurrency": 4},
                "runtime": {"workers": 2}, "tokenizer": {"name": str(tokenizer)},
                "artifacts": {"dir": str(artifacts), "summary": ["json"], "records": ["jsonl"]}}}
            profile = directory / "profile.json"
            profile.write_bytes(json_bytes(config))
            command = [sys.executable, "-B", "-m", "agentx_cli", "profile", "--config", str(profile)]
        bootstrap = directory / "bootstrap"
        bootstrap.mkdir()
        (bootstrap / "sitecustomize.py").write_text(
            "import os\nfrom experiments.glm_agentx_send_capture import install\n"
            "install(os.environ['DYNO_AGENTX_SCHEDULE_TEST'], os.environ['SLURM_JOB_ID'], "
            f"os.environ.get('DYNO_AGENTX_PRECONNECT_PATH'), rubin={rubin!r}, "
            "phase_mirror=os.environ['DYNO_AGENTX_FIXTURE_PHASE_MIRROR'])\n")
        repo = Path(__file__).resolve().parents[1]
        path = os.pathsep.join((str(bootstrap), str(repo), os.environ.get("PYTHONPATH", "")))
        env = {**os.environ, "PYTHONPATH": path, "DYNO_AGENTX_SCHEDULE_TEST": str(journals), "SLURM_JOB_ID": job,
               "DYNO_AGENTX_FIXTURE_PHASE_MIRROR": str(mirror),
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "AIPERF_DATASET_MMAP_CACHE_DIR": str(directory / "dataset-cache")}
        if rubin:
            if not (tokenizer / "tokenizer.json").is_file():
                raise ValueError("use a local tokenizer for the Rubin replay fixture")
            # This release treats every offline tokenizer path as a Hub repository ID.
            env.pop("HF_HUB_OFFLINE")
            env.pop("TRANSFORMERS_OFFLINE")
        env.pop("DYNO_AGENTX_PRECONNECT_PATH", None)
        if preconnect:
            env["DYNO_AGENTX_PRECONNECT_PATH"] = "/health"
        started = time_ns()
        try:
            with (directory / "run.log").open("wb") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=60, check=True)
        finally:
            server.shutdown()
            worker.join()
        ended = time_ns()
    server_receipt = {"started": started, "ended": ended, "digests": hashes, "preconnectEnabled": preconnect,
                      "firstResponseDelayMs": first_response_delay_ms,
                      "healthConnections": len(health_connections),
                      "requestsOnHealthConnections": sorted(requests_on_health_connections)}
    (directory / "server.json").write_bytes(json_bytes(server_receipt))
    return summarize(directory, rubin=rubin)


def summarize(directory, *, rubin=False):
    plan_path = directory / "fixed-offers.json"
    plan = read_plan(plan_path.read_bytes())
    native_export = directory / "artifacts/profile_export.jsonl"
    client = directory / "client.zip"
    with ZipFile(client, "w") as archive:
        archive.write(native_export, PROFILE)
    server = json.loads((directory / "server.json").read_bytes())
    receipt = normalize_journals(plan, directory / JOURNAL_DIR, client, "789")
    mirror = directory / "phase-clock"
    if mirror.is_dir() and phase_origin(mirror, "789") != receipt["phaseOriginsUnixNs"]["profiling"]:
        raise ValueError("the phase-only profiler mirror disagrees with the HTTP recorder's native phase origin")
    sends = receipt["sends"]
    if {row["requestId"]: row["bodySha256"] for row in sends} != server["digests"]:
        raise ValueError("the independent receiver read a different HTTP body")
    by_request = {row["x_request_id"]: row for row in profile_metadata(client)}
    delays = []
    for row in sends:
        offer = plan[2][row["offerId"]]
        if row["bodySha256"] != offer.body_sha256:
            raise ValueError("the native scheduler sent a different sealed body")
        meta = by_request[row["requestId"]]
        scheduled = receipt["phaseOriginsUnixNs"][offer.phase] + offer.scheduled_ns
        delays.append({"offerId": row["offerId"], "workerId": meta["worker_id"], "turnIndex": offer.turn_index,
                       "creditDeviationNs": meta["credit_issued_ns"] - scheduled,
                       "requestStartDeviationNs": meta["request_start_ns"] - scheduled,
                       "bodySendDeviationNs": row["sentUnixNs"] - scheduled})
    raw = json_bytes(receipt)
    try:
        checked = check_sends(plan, raw, client, "789", (server["started"], server["ended"]))
    except ValueError as error:
        if "missed its sealed arrival tolerance" not in str(error):
            raise
        checked = None
    ordered = sorted(delays, key=lambda row: row["bodySendDeviationNs"])
    misses = [row for row in ordered if abs(row["bodySendDeviationNs"]) > MAX_SEND_TOLERANCE_NS]
    if (checked is None) != bool(misses):
        raise ValueError("the fixed-arrival gate and the recomputed misses disagree")
    first_by_worker = {}
    for row in sorted(delays, key=lambda row: plan[2][row["offerId"]].scheduled_ns):
        first_by_worker.setdefault(row["workerId"], row["offerId"])
    first = [row for row in ordered if row["offerId"] in first_by_worker.values()]
    health_reuse = set(server.get("requestsOnHealthConnections", []))
    warmed_offers = {row["offerId"] for row in sends if row["requestId"] in health_reuse}
    (directory / "observed-sends.json").write_bytes(raw)
    (directory / "send-delays.jsonl").write_bytes(rows_bytes(delays))
    continuation_offers = [row for row in ordered if row["turnIndex"] > 0]
    continuation = ({"continuationOffers": len(continuation_offers),
                     "lateContinuationOffers": sum(row["turnIndex"] > 0 for row in misses),
                     "firstResponseDelayMs": server["firstResponseDelayMs"]} if continuation_offers else {})
    return {"source": "AgentX native fixed scheduler and record exporter on localhost", **continuation,
            "agentxVersion": RUBIN_CLIENT_VERSION if rubin else HARNESS_VERSION,
            "bodyDigestsMatched": len(sends), "plannedToleranceNs": MAX_SEND_TOLERANCE_NS,
            "maxDeviationNs": max(abs(row["bodySendDeviationNs"]) for row in ordered),
            "lateOffers": misses, "lateFirstSends": sum(row["offerId"] in first_by_worker.values() for row in misses),
            "maxFirstSendDeviationNs": max(abs(row["bodySendDeviationNs"]) for row in first),
            "preconnectEnabled": server.get("preconnectEnabled", False),
            "healthConnections": server.get("healthConnections", 0),
            "firstSendsReusingHealthConnection": sum(row["offerId"] in warmed_offers for row in first),
            "sendsReusingHealthConnection": len(health_reuse),
            "fixedArrivalGate": "accepted" if checked is not None else "rejected",
            "planSha256": plan[0], "sendReceiptSha256": sha256(raw).hexdigest(),
            "nativeProfileSha256": sha256(native_export.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--preconnect", action="store_true", help="warm the pooled client per worker with an unmeasured readiness GET")
    parser.add_argument("--rubin-client", action="store_true", help="use the private release's pinned AIPerf client")
    parser.add_argument("--two-turns", action="store_true", help="schedule a second turn 100 ms after each first turn")
    parser.add_argument("--first-response-delay-ms", type=int, default=0, help="response delay injected into first turns")
    parser.add_argument("--archived-client", type=Path, help="also audit continuation gaps in a saved c640 client.zip")
    args = parser.parse_args()
    distribution, pinned_version = ("aiperf", RUBIN_CLIENT_VERSION) if args.rubin_client else ("agentx-harness", HARNESS_VERSION)
    if version(distribution) != pinned_version:
        raise ValueError("use the serving packet's pinned AgentX harness")
    if args.first_response_delay_ms < 0 or (args.first_response_delay_ms and not args.two_turns):
        parser.error("a nonnegative first-response delay requires the two-turn fixture")
    args.directory.mkdir(parents=True, exist_ok=False)
    result = native_replay(args.directory.resolve(), args.tokenizer.resolve(), preconnect=args.preconnect, rubin=args.rubin_client,
                           two_turns=args.two_turns, first_response_delay_ms=args.first_response_delay_ms)
    if args.archived_client is not None:
        result["archivedProfile"] = audit_profile_turns(args.archived_client)
    (args.directory / "result.json").write_bytes(json_bytes(result))
