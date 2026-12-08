"""Bounded decode readiness observations for the pinned mixed-length scheduler."""

import os
from pathlib import Path
from threading import Lock
from time import monotonic_ns

from dynosim.capture import sha256
from .vllm_nixl_receive_probe import patch_source


ENV = "DYNO_LEAN_COHORT_READINESS"
VISITS_ENV = "DYNO_LEAN_COHORT_READINESS_VISITS"
MAX_ATTEMPTS = 256
MAX_STEPS = 4096
EARLY_CORE_SHA256 = "2cb0d02714479df8614fb30b8ad2f4764f0246da4bc2d90b1980bb1a4b2b2b0f"
READY_SCHEDULER_OVERLAY_SHA256 = "1a7887cd38eafe2c9114e45e71198f72feb9720882a3149426d7ca61911a126b"


class ReadinessTrace:
    def __init__(self, *, visits=False, attempt_limit=MAX_ATTEMPTS, step_limit=MAX_STEPS, clock=monotonic_ns):
        self.clock = clock
        self.lock = Lock()
        self.visits = visits
        self.attempt_limit = attempt_limit
        self.step_limit = step_limit
        self.attempts = {}
        self.step_rows = []
        self.started = self.ended = None
        self.active = False
        self.drops = {"attemptCapacity": 0, "stepCapacity": 0, "identity": 0, "order": 0}
        self.visit_step = None
        self.visit_ids = set()
        self.visit_counts = [0, 0, 0, 0]
        self.waiting_allocation_blocked = False

    def register(self, request, dynamo_id):
        if not self.active:
            return
        with self.lock:
            if not self.active:
                return
            attempt = request.request_id
            if (not isinstance(attempt, str) or not attempt or not isinstance(dynamo_id, str)
                    or not dynamo_id or attempt in self.attempts):
                self.drops["identity"] += 1
            elif len(self.attempts) >= self.attempt_limit:
                self.drops["attemptCapacity"] += 1
            else:
                self.attempts[attempt] = (id(request), {"dynamoId": dynamo_id, "registeredNs": self.clock(),
                    "promptTokens": request.num_prompt_tokens, "maxTokens": request.max_tokens})

    def _row(self, request):
        state = self.attempts.get(request.request_id)
        if state is None or id(request) != state[0]:
            self.drops["identity"] += 1
            return None
        return state[1]

    def _event(self, request, step, key, requires):
        row = self._row(request)
        if row is None:
            return None
        if key not in row:
            if requires is not None and requires not in row:
                row["failedFence"] = f"{key}-before-{requires}"
            row[key] = [step, self.clock()]
        return row

    def receive(self, request, step, success):
        if not self.active:
            return
        with self.lock:
            if not self.active:
                return
            row = self._row(request)
            if row is None:
                return
            if not success or "kvReceived" in row:
                row["failedFence"] = "failed-or-repeated-kv-receipt"
            elif request.num_preemptions:
                row["failedFence"] = "preempted-at-kv-receipt"
            else:
                row["kvReceived"] = [step, self.clock()]

    def promote(self, request, step):
        if self.active:
            with self.lock:
                if self.active:
                    self._event(request, step, "kvPromoted", "kvReceived")

    def eligible(self, request, step, waiting):
        if not self.active:
            return
        with self.lock:
            if not self.active:
                return
            row = self._event(request, step, "nativeEligible", "kvPromoted")
            if self.visits and row is not None:
                self._begin_visits(step)
                if request.request_id not in self.visit_ids:
                    self.visit_ids.add(request.request_id)
                    short = request.num_prompt_tokens + request.max_tokens <= 272
                    self.visit_counts[2 * waiting + (not short)] += 1
            if row is not None and "eligibleQueue" not in row:
                row["eligibleQueue"] = "waiting" if waiting else "running"

    def _begin_visits(self, step):
        if self.visit_step != step:
            self.visit_step = step
            self.visit_ids.clear()
            self.visit_counts = [0, 0, 0, 0]
            self.waiting_allocation_blocked = False

    def block_waiting_allocation(self, step):
        if self.active and self.visits:
            with self.lock:
                if self.active:
                    self._begin_visits(step)
                    self.waiting_allocation_blocked = True

    def commit(self, scheduler, tokens, budget_stop):
        if not self.active:
            return
        with self.lock:
            if not self.active:
                return
            step = scheduler.current_step
            for attempt, count in tokens.items():
                request = scheduler.requests.get(attempt)
                if request is None or count <= 0:
                    self.drops["order"] += 1
                    continue
                row = self._event(request, step, "firstIssue", "nativeEligible")
                if row is not None and "firstIssueTokens" not in row:
                    row["firstIssueTokens"] = count
                    row["preemptionsAtFirstIssue"] = request.num_preemptions
            if self.visits:
                self._begin_visits(step)
                if len(self.step_rows) >= self.step_limit:
                    self.drops["stepCapacity"] += 1
                else:
                    self.step_rows.append([step, *self.visit_counts, budget_stop, self.waiting_allocation_blocked])

    def snapshot(self):
        """Arm on the existing pre-measurement barrier and seal on the post barrier."""
        with self.lock:
            if self.started is None:
                self.started = self.clock()
                self.active = True
            elif self.ended is None:
                self.ended = self.clock()
                self.active = False
            else:
                self.drops["order"] += 1
            return {"schemaVersion": 1, "kind": "decode-cohort-readiness-observation", "enginePid": os.getpid(),
                    "startedNs": self.started, "endedNs": self.ended, "captureComplete": self.ended is not None,
                    "captureDropped": any(self.drops.values()), "drops": dict(self.drops), "visited": self.visits,
                    "attempts": {attempt: dict(row) for attempt, (_, row) in self.attempts.items()},
                    "eligibleVisits": list(self.step_rows)}


enabled = os.environ.get(ENV) == "1"
trace = ReadinessTrace(visits=os.environ.get(VISITS_ENV) == "1") if enabled else None


def instrument_core(source: Path) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != EARLY_CORE_SHA256:
        raise ValueError("the early-receive core differs from the checked shuffled holdout")
    imports = "import vllm.envs as envs"
    converted = "        if req.use_structured_output:\n"
    return patch_source(raw.decode(), (
        (imports, "from experiments import vllm_cohort_readiness as _cohort_trace\n" + imports),
        (converted, "        if _cohort_trace.enabled:\n"
                    "            _cohort_trace.trace.register(req, request.external_req_id)\n" + converted),
    ), source.name)


def instrument_scheduler(source: Path) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != READY_SCHEDULER_OVERLAY_SHA256:
        raise ValueError("the ready scheduler overlay differs from the checked shuffled holdout")
    imports = "from experiments import vllm_length_batch as _dyno_length_batch"
    received = "                self.finished_recving_kv_req_ids.add(req_id)\n"
    promoted = "            self._update_waiting_for_remote_kv(request)\n"
    running = "            if not _dyno_length_batch.allows_running(request, self.current_step):\n"
    waiting = "                if not load_kv_async and not _dyno_length_batch.allows_admission(request, self):\n"
    alloc_blocked = "                if new_blocks is None:\n                    # The request cannot be scheduled.\n"
    final = "        _dyno_length_batch.record(self, num_scheduled_tokens)\n"
    return patch_source(raw.decode(), (
        (imports, "from experiments import vllm_cohort_readiness as _cohort_trace\n" + imports),
        (received, received + "                if _cohort_trace.enabled:\n"
                   "                    _cohort_trace.trace.receive(req, self.current_step,\n"
                   "                        req_id not in self.failed_recving_kv_req_ids\n"
                   "                        and req_id not in (kv_connector_output.failed_recving or ()))\n"),
        (promoted, promoted + "            if _cohort_trace.enabled:\n"
                   "                _cohort_trace.trace.promote(request, self.current_step)\n"),
        (running, "            if _cohort_trace.enabled:\n"
                  "                _cohort_trace.trace.eligible(request, self.current_step, False)\n" + running),
        (waiting, "                if _cohort_trace.enabled and not load_kv_async:\n"
                  "                    _cohort_trace.trace.eligible(request, self.current_step, True)\n" + waiting),
        (alloc_blocked, alloc_blocked + "                    if _cohort_trace.enabled:\n"
                        "                        _cohort_trace.trace.block_waiting_allocation(self.current_step)\n"),
        (final, "        if _cohort_trace.enabled:\n"
                "            _cohort_trace.trace.commit(self, num_scheduled_tokens,\n"
                "                token_budget <= 0 or input_budget <= draft_slots)\n" + final),
    ), source.name)
