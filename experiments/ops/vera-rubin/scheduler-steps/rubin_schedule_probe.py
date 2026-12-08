"""Bounded, process-local capture at the pinned Scheduler.schedule return."""
from hashlib import sha256
import inspect
import json
from pathlib import Path
import os
import socket
import threading
import time

def endpoint():
    return os.environ["RUBIN_SCHEDULE_SOCKET"]
MAX_STEPS = 4096


class StepLedger:
    def __init__(self, endpoint):
        self.lock = threading.Lock()
        self.steps = []
        self.sequence = 0
        self.identities = {}
        self.cpu_ns = 0
        self.pid = os.getpid()
        self.class_name = None
        self.loaded = None
        self.owner = None
        self.begin = None
        self.end = None
        self.failure = None
        self.server = socket.socket(socket.AF_UNIX)
        self.server.bind(str(endpoint))
        self.server.listen(1)
        threading.Thread(target=self.serve, name="rubin-schedule-snapshot", daemon=True).start()

    def append(self, scheduler, output):
        started = time.thread_time_ns()
        with self.lock:
            self.sequence += 1
            if self.end is not None:
                return
            if len(self.steps) >= MAX_STEPS:
                self.failure = "step buffer overflow"
                return
            if self.owner is None:
                self.owner = scheduler
                self.loaded = {"schedule": sha256(Path(inspect.getfile(type(scheduler).schedule)).read_bytes()).hexdigest(),
                               "observer": sha256(Path(__file__).read_bytes()).hexdigest()}
                self.class_name = f"{type(scheduler).__module__}.{type(scheduler).__qualname__}"
            if self.owner is not scheduler:
                self.failure = "multiple scheduler instances"
            issued = tuple(output.num_scheduled_tokens.items())
            for name, _ in issued:
                if name not in self.identities:
                    owner = scheduler.requests.get(name)
                    if owner is None:
                        self.failure = "issued request missing from scheduler"
                    self.identities[name] = owner.num_prompt_tokens if owner is not None else None
            self.steps.append((self.sequence, time.monotonic_ns(), scheduler.max_num_scheduled_tokens,
                               scheduler.scheduler_config.max_num_batched_tokens, output.total_num_scheduled_tokens, issued))
            self.cpu_ns += time.thread_time_ns() - started

    def snapshot(self, command):
        with self.lock:
            mark = {"seq": self.sequence, "clockNs": time.monotonic_ns(), "observerThreadCpuNs": self.cpu_ns}
            if command == "begin" and self.begin is None:
                self.begin = mark
                return mark
            if command == "end" and self.begin is not None and self.end is None:
                self.end = mark
                return {"pid": self.pid, "schedulerClass": self.class_name, "loadedSourceSha256": self.loaded, "begin": self.begin, "end": mark,
                        "error": self.failure, "steps": list(self.steps), "requestLengths": dict(self.identities)}
            raise ValueError("invalid snapshot order")

    def serve(self):
        with self.server:
            for command in ("begin", "end"):
                conn, _ = self.server.accept()
                with conn, conn.makefile("rb") as request:
                    if request.readline(16) != (command + "\n").encode():
                        return
                    raw = json.dumps(self.snapshot(command), separators=(",", ":")).encode()
                    conn.sendall(raw + b"\n")


_active = None


def observe(scheduler, output):
    global _active
    if _active is None:
        _active = StepLedger(endpoint())
    _active.append(scheduler, output)


def request(command, address=None):
    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(30)
        conn.connect(str(address or endpoint()))
        conn.sendall((command + "\n").encode())
        with conn.makefile("rb") as stream:
            return json.load(stream)
