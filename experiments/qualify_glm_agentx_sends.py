"""Qualify the sealed recorder with the pinned AgentX transport over real loopback HTTP."""

import argparse
import asyncio
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter_ns, time_ns
from zipfile import ZipFile

from dynosim.capture import json_bytes, rows_bytes
from .audit_glm_c640 import PROFILE
from .glm_agentx_send_capture import HARNESS_VERSION, install
from .glm_fixed_offers import check_sends, normalize_journals, read_plan


async def exercise(directory, client, url, server_hashes, bodies, offers, plan, job, *, substitute):
    start = time_ns()
    origin_perf = perf_counter_ns() + 200_000_000
    origin_unix = time_ns() + origin_perf - perf_counter_ns()

    async def send(offer, body):
        await asyncio.sleep(max(0, (origin_perf + offer["scheduledNs"] - perf_counter_ns()) / 1e9))
        request_id = f"job-{job}-{offer['offerId']}"
        response = await client.post_request(url, body, {"X-Request-ID": request_id, "Content-Type": "application/json"})
        if response.status != 200 or response.error is not None:
            raise ValueError("the pinned HTTP client did not complete the loopback request")
        return {"metadata": {"x_request_id": request_id, "conversation_id": offer["offerId"], "turn_index": 0,
                             "benchmark_phase": offer["phase"], "request_start_ns": response.timestamp_ns}}

    if substitute:
        bodies = [*bodies[:-1], json_bytes({"model": "glm-fixture", "messages": [{"role": "user", "content": "short"}]})]
    profiles = await asyncio.gather(*(send(offer, body) for offer, body in zip(offers, bodies, strict=True)))
    client_zip = directory / f"client-{job}.zip"
    with ZipFile(client_zip, "w") as archive:
        archive.writestr(PROFILE, rows_bytes(profiles))
    journal = directory / f"journal-{job}"
    journal.mkdir()
    for path in directory.glob(f"{job}-*.jsonl"):
        path.rename(journal / path.name)
    receipt = normalize_journals(plan, journal, client_zip, job, origin_unix)
    if {row["requestId"]: row["bodySha256"] for row in receipt["sends"]} != server_hashes:
        raise ValueError("the bytes captured by the client disagree with the bytes read by the server")
    return check_sends(plan, json_bytes(receipt), client_zip, job, (start, time_ns()))


def qualify():
    from aiperf.timing.phase import publisher
    from aiperf.transports import aiohttp_client, aiohttp_trace

    server_hashes = {}
    original_publish = publisher.PhasePublisher.publish_phase_start

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            server_hashes[self.headers["X-Request-ID"]] = sha256(body).hexdigest()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *_args):
            pass

    bodies = [json_bytes({"model": "glm-fixture", "max_tokens": 16,
                         "messages": [{"role": "user", "content": "token " * (index + 1)}]}) for index in range(24)]
    offers = [{"offerId": f"offer-{index}", "phase": "warmup" if index < 4 else "profiling",
               "scheduledNs": index * 20_000_000, "bodySha256": sha256(body).hexdigest()}
              for index, body in enumerate(bodies)]
    plan = read_plan(json_bytes({"schemaVersion": 1, "kind": "glm-fixed-offer-plan", "sendToleranceNs": 10_000_000,
                                 "offers": offers}))
    with TemporaryDirectory(prefix="dyno-glm-http-") as directory, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"

        async def run(substitute, job):
            close_journals = install(directory, job)
            client = aiohttp_client.AioHttpClient(timeout=10)
            try:
                return await exercise(Path(directory), client, url, server_hashes, bodies, offers, plan, job,
                                      substitute=substitute)
            finally:
                await client.close()
                close_journals()
                server_hashes.clear()
                aiohttp_client.create_aiohttp_trace_config = aiohttp_trace.create_aiohttp_trace_config
                publisher.PhasePublisher.publish_phase_start = original_publish

        try:
            accepted = asyncio.run(run(False, "501"))
            try:
                asyncio.run(run(True, "502"))
            except ValueError as error:
                if "sent HTTP body differs" not in str(error):
                    raise
            else:
                raise ValueError("changing a sent body passed the sealed plan check")
        finally:
            server.shutdown()
            worker.join()
    return {"scope": "pinned AgentX HTTP client and synthetic single-turn plan against a local HTTP server",
            "agentxVersion": HARNESS_VERSION, "warmupSends": 4, "profileSends": 20,
            "accepted": accepted, "clientAndPeerDigestsMatched": True, "changedSendRejected": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify()))
