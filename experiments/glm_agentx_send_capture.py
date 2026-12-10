"""Record digests of complete request bodies in the pinned AgentX HTTP transport."""

import atexit
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
from threading import Lock
from time import time_ns
from urllib.parse import urlsplit, urlunsplit


HARNESS_VERSION = "1.0.14"
CLIENT_SHA256 = "26a40b95c8cf83eb88381e0d9a676c02aba91abe2624f43367d2143c4270a271"
TRACE_SHA256 = "4bacf972b07ef4ee717760abb018fbb6576b358f7c69afea548272022c058e02"
PHASE_SHA256 = "ba7ceeaf717e0c47d6eb2cd67077563ec55e5f9cea925d1cfff5813a66c38d1b"
TRANSPORT_SHA256 = "9e95183f3750eda9605653ee31bd7db0bdf2de27b5581e88f46c215400c86760"
RUBIN_TRANSPORT_SHA256 = "6a4f8aa529e6c72780773f2b5a71b4103b2e8b695e68eec14ae67907aba07157"
RUBIN_CLIENT_VERSION = "0.12.0"
KIND = "agentx-aiohttp-send"
PHASE_KIND = "agentx-phase-start"
ATTEMPT_KIND = "agentx-aiohttp-attempt"
ATTEMPTS_DIR = "attempts"
JOURNAL_DIR = "dyno-lean-http-sends"
SENDS_ENV = "DYNO_LEAN_AGENTX_HTTP_SENDS"
SENDS_DIR = f"/logs/agentic/{JOURNAL_DIR}"


def append_journals(job_id, output, *, kind=KIND):
    prefix = f"{job_id}-{socket.gethostname()}-{time_ns()}"
    descriptors = {}
    lock = Lock()

    def close():
        with lock:
            for fd in descriptors.values():
                os.close(fd)
            descriptors.clear()

    def reset_after_fork():
        nonlocal lock
        lock = Lock()
        close()

    def emit(row, destination=output):
        line = json.dumps({"kind": kind, "jobId": job_id, **row}, separators=(",", ":")).encode() + b"\n"
        with lock:
            fd = descriptors.get(destination)
            if fd is None:
                path = destination / f"{prefix}-{os.getpid()}.jsonl"
                fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                descriptors[destination] = fd
            if os.write(fd, line) != len(line):
                raise OSError("short append in the AgentX HTTP journal")

    os.register_at_fork(after_in_child=reset_after_fork)
    atexit.register(close)
    return emit, close


def capture_factory(factory, emit=None, emit_attempt=None):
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
                if emit_attempt is not None:
                    started = trace.reference_time_ns + (trace.request_send_start_perf_ns - trace.reference_perf_ns)
                    emit_attempt({"kind": ATTEMPT_KIND, "requestId": request_id, "startedUnixNs": started})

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
        if emit is not None:
            config.on_request_chunk_sent.append(chunk)
            config.on_request_end.append(end)
        return config

    return wrapped


def install_preconnect(transport, health_path):
    from aiperf.common.enums import ConnectionReuseStrategy

    relative = urlsplit(health_path)
    if not relative.path.startswith("/") or relative.netloc or relative.scheme or relative.query or relative.fragment:
        raise ValueError("AgentX preconnect requires a same-origin health path")
    original = transport._init_aiohttp_client

    @wraps(original)
    async def initialize(self):
        await original(self)
        endpoint = self.model_endpoint.endpoint
        if endpoint.connection_reuse_strategy != ConnectionReuseStrategy.POOLED:
            raise ValueError("AgentX preconnect requires pooled HTTP connections")
        for base in endpoint.base_urls:
            target = urlsplit(base if "://" in base else "http://" + base)
            url = urlunsplit((target.scheme, target.netloc, relative.path, "", ""))
            response = await self.aiohttp_client.get_request(url, self.base_headers, allow_redirects=False)
            if response.error is not None or response.status is None or not 200 <= response.status < 300:
                raise ValueError("AgentX preconnect could not complete its readiness GET")

    transport._init_aiohttp_client = initialize


def install(output, job_id, preconnect_path=None, *, capture_http=True, capture_attempts=False, rubin=False,
            phase_mirror=None):
    from aiperf.timing.phase import publisher
    from aiperf.transports import aiohttp_client, aiohttp_trace

    distribution, pinned_version = ("aiperf", RUBIN_CLIENT_VERSION) if rubin else ("agentx-harness", HARNESS_VERSION)
    if (version(distribution) != pinned_version or any(
            sha256(Path(module.__file__).read_bytes()).hexdigest() != expected
            for module, expected in ((aiohttp_client, CLIENT_SHA256), (aiohttp_trace, TRACE_SHA256),
                                     (publisher, PHASE_SHA256)))
            or aiohttp_client.create_aiohttp_trace_config is not aiohttp_trace.create_aiohttp_trace_config):
        raise ValueError("AgentX runtime differs from the pinned uninstrumented HTTP transport")
    if not job_id.isascii() or not job_id.isdecimal():
        raise ValueError("a numeric Slurm job ID is required for HTTP capture")
    if preconnect_path is not None:
        from aiperf.transports import aiohttp_transport

        transport_digest = RUBIN_TRANSPORT_SHA256 if rubin else TRANSPORT_SHA256
        if sha256(Path(aiohttp_transport.__file__).read_bytes()).hexdigest() != transport_digest:
            raise ValueError("AgentX preconnect needs the pinned HTTP transport source")
        install_preconnect(aiohttp_transport.AioHttpTransport, preconnect_path)
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if phase_mirror is not None:
        phase_mirror = Path(phase_mirror)
        if phase_mirror == output:
            raise ValueError("the phase mirror needs its own directory")
        phase_mirror.mkdir(mode=0o700, parents=True, exist_ok=True)
    emit, close_journals = append_journals(job_id, output)

    attempt_dir = output / ATTEMPTS_DIR
    if capture_attempts:
        attempt_dir.mkdir(mode=0o700, exist_ok=True)

    def emit_attempt(row):
        emit(row, attempt_dir)

    if capture_http or capture_attempts:
        aiohttp_client.create_aiohttp_trace_config = capture_factory(
            aiohttp_trace.create_aiohttp_trace_config, emit if capture_http else None,
            emit_attempt if capture_attempts else None)
    original_publish = publisher.PhasePublisher.publish_phase_start

    async def publish_phase_start(self, config, stats):
        if type(stats.start_ns) is not int or stats.start_ns <= 0:
            raise ValueError("AgentX phase did not report its native scheduler clock origin")
        row = {"kind": PHASE_KIND, "phase": config.phase.value, "originUnixNs": stats.start_ns}
        emit(row)
        if phase_mirror is not None:
            emit(row, phase_mirror)
        return await original_publish(self, config, stats)

    publisher.PhasePublisher.publish_phase_start = publish_phase_start
    return close_journals
