"""Join positive scheduler returns to worker output consumed by the same scheduler."""

from hashlib import sha256
from pathlib import Path
from threading import RLock
import time

from rubin_schedule_probe import StepLedger, endpoint


class IssuedLedger(StepLedger):
    def __init__(self, address):
        super().__init__(address)
        self.lock = RLock()
        self.pending = {}
        self.worker_returns = []
        self.audit_digest = sha256(Path(__file__).read_bytes()).hexdigest()

    def append(self, scheduler, output):
        with self.lock:
            super().append(scheduler, output)
            if (self.failure is None and self.begin is not None and self.end is None
                    and output.total_num_scheduled_tokens > 0):
                self.pending[id(output)] = (self.sequence, output)

    def complete(self, scheduler, output, worker_output):
        with self.lock:
            if (self.failure is not None or self.begin is None or self.end is not None
                    or output.total_num_scheduled_tokens <= 0):
                return
            match = self.pending.pop(id(output), None)
            if match is None or scheduler is not self.owner or match[1] is not output:
                self.failure = "worker output did not match a positive scheduler return"
                return
            issued = output.num_scheduled_tokens
            if not issued.keys() <= worker_output.req_id_to_index.keys():
                self.failure = "worker output omitted an issued request"
                return
            self.worker_returns.append((match[0], time.monotonic_ns(), tuple(sorted(issued.items()))))

    def snapshot(self, command):
        with self.lock:
            snapshot = super().snapshot(command)
            if command == "end":
                snapshot["loadedIssueAuditSha256"] = self.audit_digest
                snapshot["workerReturns"] = list(self.worker_returns)
                snapshot["unfinishedIssuedSteps"] = len(self.pending)
            return snapshot


_active = None


def observe(scheduler, output):
    global _active
    if _active is None:
        _active = IssuedLedger(endpoint())
    _active.append(scheduler, output)


def complete(scheduler, output, worker_output):
    if _active is None:
        raise RuntimeError("worker output observed before any scheduler return")
    _active.complete(scheduler, output, worker_output)
