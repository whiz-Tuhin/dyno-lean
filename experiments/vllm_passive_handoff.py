"""Buffered timestamps for the fixed-capacity receive experiment."""

from pathlib import Path
from threading import Thread
from time import monotonic_ns
import os

from dynosim.capture import json_bytes, sha256
from .vllm_nixl_receive_probe import SOURCE_SHA256, clock_domain, patch_source


FILE = "passive-handoff.json"
MAX_ATTEMPTS = 1024


class HandoffTrace:
    def __init__(self, directory: Path | None):
        self.directory = directory
        self.pass_id = 0
        self.contexts = {}
        self.rows = {}
        self.overflow = False
        self.closed = False

    @property
    def enabled(self) -> bool:
        return self.directory is not None and not self.closed

    def start_pass(self):
        if self.pass_id == 0:
            Thread(target=self.flush, daemon=True, name="dyno-lean-handoff-flush").start()
        self.pass_id += 1

    def register(self, attempt: str, context: str):
        if len(self.contexts) >= MAX_ATTEMPTS:
            self.overflow = True
            return
        if attempt and context:
            self.contexts[attempt] = context

    def publish(self, completed, failed):
        if not self.enabled or not completed:
            return
        timestamp = monotonic_ns()
        for attempt in completed:
            if attempt in failed or attempt not in self.contexts:
                continue
            # A repeated completion cannot replace the first visible publication.
            self.rows.setdefault(attempt, {"dynamoId": self.contexts[attempt], "publishedNs": timestamp,
                                           "publishedPass": self.pass_id})

    def consume(self, output, active_requests):
        connector = output.kv_connector_output
        if connector is None or not connector.finished_recving:
            return
        timestamp = monotonic_ns()
        for attempt in connector.finished_recving:
            row = self.rows.get(attempt)
            request = active_requests.get(attempt)
            if (row is not None and "consumedNs" not in row and request is not None
                    and request.status.name == "WAITING_FOR_REMOTE_KVS"
                    and attempt not in (connector.failed_recving or ())):
                row.update(consumedNs=timestamp, consumedPass=self.pass_id)

    def submit(self, tokens):
        if not tokens:
            return
        timestamp = monotonic_ns()
        for attempt in tokens:
            row = self.rows.get(attempt)
            if row is not None and "consumedNs" in row and "submittedNs" not in row:
                row.update(submittedNs=timestamp, submittedPass=self.pass_id)

    def flush(self):
        fifo = self.directory / "handoff.fifo"
        fifo.with_suffix(".armed").touch()
        while True:
            with fifo.open("rb", buffering=0) as stream:
                command = stream.read(1)
            if command == b"F":
                break
            if command:
                return
        self.closed = True
        path = self.directory / FILE
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(json_bytes({"schemaVersion": 1, "kind": "passive-handoff",
                                          "enginePid": os.getpid(), "clockDomain": clock_domain(),
                                          "overflow": self.overflow, "rows": self.rows}))
        temporary.replace(path)


def instrument_worker(source: Path) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != SOURCE_SHA256:
        raise ValueError("NIXL base worker differs from the pinned source")
    imports = "from vllm.logger import init_logger"
    publish = "        return KVConnectorTransferResults(\n            finished_sending=done_sending,"
    return patch_source(raw.decode(), (
        (imports, "from experiments.vllm_passive_handoff import trace as _passive_handoff\n" + imports),
        (publish, "        _passive_handoff.publish(done_recving, failed_recv_reqs)\n" + publish),
    ), source.name)


directory = os.environ.get("DYNO_LEAN_PASSIVE_HANDOFF")
trace = HandoffTrace(Path(directory) if directory else None)
