"""Record digests of complete request bodies in the pinned AgentX HTTP transport."""

from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
from time import time_ns


HARNESS_VERSION = "1.0.14"
CLIENT_SHA256 = "26a40b95c8cf83eb88381e0d9a676c02aba91abe2624f43367d2143c4270a271"
TRACE_SHA256 = "4bacf972b07ef4ee717760abb018fbb6576b358f7c69afea548272022c058e02"
PHASE_SHA256 = "ba7ceeaf717e0c47d6eb2cd67077563ec55e5f9cea925d1cfff5813a66c38d1b"
KIND = "agentx-aiohttp-send"
PHASE_KIND = "agentx-phase-start"
JOURNAL_DIR = "dyno-lean-http-sends"


def capture_factory(factory, emit):
    """Attach a recorder to each real ClientSession created by AIPerf."""
    def wrapped(trace, **kwargs):
        config = factory(trace, **kwargs)
        expected_bytes = kwargs.get("expected_request_body_size")
        request_id = None
        received = 0
        digest = sha256()

        async def start(_session, _context, params):
            nonlocal request_id
            if params.method == "POST" and params.url.path.endswith("/chat/completions"):
                request_id = params.headers.get("X-Request-ID")
                if not request_id or type(expected_bytes) is not int or expected_bytes <= 0:
                    raise ValueError("profiled AgentX request lacks identity or a declared serialized body size")

        async def chunk(_session, _context, params):
            nonlocal received
            if request_id is not None:
                digest.update(params.chunk)
                received += len(params.chunk)

        async def end(_session, _context, _params):
            if request_id is None:
                return
            if received != expected_bytes or trace.request_send_end_perf_ns is None:
                raise ValueError("AgentX did not observe a single complete HTTP request body")
            sent = trace.reference_time_ns + (trace.request_send_end_perf_ns - trace.reference_perf_ns)
            emit({"requestId": request_id, "bodySha256": digest.hexdigest(), "sentUnixNs": sent})

        config.on_request_start.append(start)
        config.on_request_chunk_sent.append(chunk)
        config.on_request_end.append(end)
        return config

    return wrapped


def install(output, job_id):
    from aiperf.timing.phase import publisher
    from aiperf.transports import aiohttp_client, aiohttp_trace

    if (version("agentx-harness") != HARNESS_VERSION or any(
            sha256(Path(module.__file__).read_bytes()).hexdigest() != expected
            for module, expected in ((aiohttp_client, CLIENT_SHA256), (aiohttp_trace, TRACE_SHA256),
                                     (publisher, PHASE_SHA256)))
            or aiohttp_client.create_aiohttp_trace_config is not aiohttp_trace.create_aiohttp_trace_config):
        raise ValueError("AgentX runtime differs from the pinned uninstrumented HTTP transport")
    if not job_id.isascii() or not job_id.isdecimal():
        raise ValueError("a numeric Slurm job ID is required for HTTP capture")
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    prefix = f"{job_id}-{socket.gethostname()}-{time_ns()}"

    def emit(row):
        path = output / f"{prefix}-{os.getpid()}.jsonl"
        line = json.dumps({"kind": KIND, "jobId": job_id, **row}, separators=(",", ":")).encode() + b"\n"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "wb", buffering=0) as journal:
            journal.write(line)

    aiohttp_client.create_aiohttp_trace_config = capture_factory(aiohttp_trace.create_aiohttp_trace_config, emit)
    original_publish = publisher.PhasePublisher.publish_phase_start

    async def publish_phase_start(self, config, stats):
        if type(stats.start_ns) is not int or stats.start_ns <= 0:
            raise ValueError("AgentX phase did not report its native scheduler clock origin")
        emit({"kind": PHASE_KIND, "phase": config.phase.value, "originUnixNs": stats.start_ns})
        return await original_publish(self, config, stats)

    publisher.PhasePublisher.publish_phase_start = publish_phase_start
