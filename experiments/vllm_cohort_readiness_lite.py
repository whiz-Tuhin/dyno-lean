"""Two-timestamp first-issue observations for the sealed GB300 ready workload."""

from dataclasses import dataclass
import os
from threading import Lock
from time import monotonic_ns

from .vllm_nixl_receive_probe import clock_domain


ENV = "DYNO_LEAN_COHORT_READINESS"
FORMAT = "lite-v1"
PATH_ENV = "DYNO_LEAN_COHORT_FIRST_TOKEN_PATH"
PATH_FORMAT = "lite-first-token-v2"
PATH_INPUT_TOKENS = 1024
KIND = "decode-cohort-readiness-lite"
MAX_ATTEMPTS = 256


@dataclass(slots=True)
class Attempt:
    object_id: int
    dynamo_id: str
    prompt_tokens: int
    max_tokens: int
    kv_step: int | None = None
    eligible: tuple[int, int] | None = None
    issue: tuple[int, int] | None = None
    failed_fence: str | None = None
    path: dict | None = None

    def export(self):
        return {"dynamoId": self.dynamo_id, "promptTokens": self.prompt_tokens, "maxTokens": self.max_tokens,
                "kvReceiptStep": self.kv_step, "waitingEligible": self.eligible,
                "firstIssue": self.issue, "failedFence": self.failed_fence,
                **({"firstTokenPath": dict(self.path)} if self.path is not None else {})}


class LiteReadinessTrace:
    def __init__(self, *, attempt_limit=MAX_ATTEMPTS, clock=monotonic_ns, first_token_path=False):
        self.clock = clock
        self.lock = Lock()
        self.attempt_limit = attempt_limit
        self.attempts = {}
        self.started = self.ended = None
        self.active = False
        self.first_token_path = first_token_path
        self.pending_results = set()
        self.pending_outputs = {"queuedNs": set(), "socketNs": set()}
        self.drops = {"attemptCapacity": 0, "identity": 0, "order": 0}

    def register(self, request, dynamo_id):
        if not self.active:
            return
        with self.lock:
            if not self.active:
                return
            name = request.request_id
            if (not isinstance(name, str) or not name or not isinstance(dynamo_id, str)
                    or not dynamo_id or name in self.attempts):
                self.drops["identity"] += 1
            elif len(self.attempts) >= self.attempt_limit:
                self.drops["attemptCapacity"] += 1
            else:
                capture_path = self.first_token_path and request.num_prompt_tokens == PATH_INPUT_TOKENS
                self.attempts[name] = Attempt(id(request), dynamo_id, request.num_prompt_tokens, request.max_tokens,
                                              path={} if capture_path else None)

    def _matching_attempt(self, request):
        attempt = self.attempts.get(request.request_id)
        if attempt is None or id(request) != attempt.object_id:
            self.drops["identity"] += 1
            return None
        return attempt

    def receive(self, request, step, success):
        if not self.active:
            return
        with self.lock:
            if not self.active:
                return
            attempt = self._matching_attempt(request)
            if attempt is None:
                return
            if not success or request.num_preemptions or attempt.kv_step is not None:
                attempt.failed_fence = "failed-repeated-or-preempted-kv-receipt"
            else:
                attempt.kv_step = step
                if attempt.path is not None:
                    attempt.path["receiptNs"] = self.clock()

    def publish(self, completed, failed):
        if not self.active or not completed:
            return
        with self.lock:
            if not self.active:
                return
            for name in completed:
                attempt = self.attempts.get(name)
                if attempt is None or attempt.path is None:
                    continue
                if name in failed or "publishedNs" in attempt.path:
                    attempt.failed_fence = "failed-or-repeated-native-kv-publication"
                else:
                    attempt.path["publishedNs"] = self.clock()

    def model_result(self, output, scheduled):
        if not self.active or not self.pending_results or not output.sampled_token_ids:
            return
        with self.lock:
            if not self.active:
                return
            for index, name in enumerate(output.req_ids):
                attempt = self.attempts.get(name)
                if name not in self.pending_results:
                    continue
                if index >= len(output.sampled_token_ids):
                    attempt.failed_fence = "unbound-native-result"
                    continue
                tokens = output.sampled_token_ids[index]
                if not tokens:
                    continue
                if scheduled.get(name) != 1 or len(tokens) != 1 or type(tokens[0]) is not int or tokens[0] < 0:
                    attempt.failed_fence = "unexpected-native-first-token"
                    continue
                attempt.path.update(resultNs=self.clock(), tokenId=tokens[0])
                self.pending_results.remove(name)
                self.pending_outputs["queuedNs"].add(name)

    def output_boundary(self, outputs, boundary):
        pending = self.pending_outputs[boundary]
        if not self.active or not pending:
            return
        with self.lock:
            if not self.active:
                return
            for output in outputs.outputs:
                attempt = self.attempts.get(output.request_id)
                if output.request_id not in pending or not output.new_token_ids:
                    continue
                if attempt.path.get("tokenId") != output.new_token_ids[0]:
                    attempt.failed_fence = "native-first-token-changed-at-output"
                    continue
                attempt.path[boundary] = self.clock()
                pending.remove(output.request_id)
                if boundary == "queuedNs":
                    self.pending_outputs["socketNs"].add(output.request_id)

    def waiting_eligible(self, request, step):
        if not self.active:
            return
        attempt = self.attempts.get(request.request_id)
        if attempt is not None and attempt.object_id == id(request) and attempt.eligible is not None:
            return
        with self.lock:
            if not self.active:
                return
            attempt = self._matching_attempt(request)
            if attempt is None or attempt.eligible is not None:
                return
            if attempt.kv_step is None or step <= attempt.kv_step or request.num_preemptions:
                attempt.failed_fence = "waiting-visit-unfenced-by-kv-receipt"
            attempt.eligible = (step, self.clock())

    def commit_new(self, scheduler, admitted, tokens):
        if not self.active:
            return
        with self.lock:
            if not self.active:
                return
            step = scheduler.current_step
            for request in admitted:
                name = request.request_id
                attempt = self._matching_attempt(request)
                if attempt is None:
                    continue
                count = tokens.get(name)
                if (scheduler.requests.get(name) is not request or type(count) is not int or count != 1
                        or request.num_preemptions or attempt.issue is not None):
                    attempt.failed_fence = "invalid-repeated-or-preempted-first-issue"
                    continue
                if attempt.eligible is None or step < attempt.eligible[0]:
                    attempt.failed_fence = "first-issue-without-waiting-eligibility"
                attempt.issue = (step, self.clock())
                if attempt.path is not None:
                    self.pending_results.add(name)

    def snapshot(self):
        with self.lock:
            if self.started is None:
                self.started = self.clock()
                self.active = True
            elif self.ended is None:
                self.ended = self.clock()
                self.active = False
            else:
                self.drops["order"] += 1
            return {"schemaVersion": 1, "kind": KIND, "enginePid": os.getpid(), "startedNs": self.started,
                    "endedNs": self.ended, "captureComplete": self.ended is not None,
                    "captureDropped": any(self.drops.values()), "drops": dict(self.drops), "visited": False,
                    "attempts": {name: row.export() for name, row in self.attempts.items()},
                    **({"clockDomain": clock_domain()} if self.first_token_path else {})}


enabled = os.environ.get(ENV) == "1"
path_enabled = enabled and os.environ.get(PATH_ENV) == "1"
trace = LiteReadinessTrace(first_token_path=path_enabled) if enabled else None


def check_lite_trace(before, after, selected, frontend):
    for row, complete in ((before, False), (after, True)):
        if (row["kind"] != KIND or row["schemaVersion"] != 1 or row["captureComplete"] is not complete
                or row["captureDropped"] is not False or row["visited"] is not False
                or set(row["drops"]) != {"attemptCapacity", "identity", "order"}
                or any(type(value) is not int or value != 0 for value in row["drops"].values())
                or type(row["enginePid"]) is not int or row["enginePid"] <= 0):
            raise ValueError("lite readiness capture was incomplete or dropped an observation")
    if (before["enginePid"] != after["enginePid"] or before["startedNs"] != after["startedNs"]
            or before["endedNs"] is not None or before["attempts"]
            or type(after["startedNs"]) is not int or type(after["endedNs"]) is not int
            or not 0 < after["startedNs"] < after["endedNs"]
            or not 0 < len(after["attempts"]) <= MAX_ATTEMPTS):
        raise ValueError("lite readiness does not identify a single bounded EngineCore capture window")
    attempts = {row["dynamoId"]: row for row in after["attempts"].values()}
    if len(attempts) != len(after["attempts"]) or any(not name for name in after["attempts"]):
        raise ValueError("lite readiness capture does not identify distinct native attempts")
    selected_ids = [frontend[name]["request_id"] for name in selected]
    if len(set(selected_ids)) != len(selected_ids) or any(name not in attempts for name in selected_ids):
        raise ValueError("selected offers do not join to distinct captured Dynamo requests")

    observations = {}
    for name, offer in selected.items():
        row = attempts[frontend[name]["request_id"]]
        if (row["failedFence"] is not None or row["promptTokens"] != len(offer["prompt"])
                or row["maxTokens"] != offer["outputTokens"] or type(row["kvReceiptStep"]) is not int
                or not row["waitingEligible"] or not row["firstIssue"]):
            raise ValueError(f"{name} lacks an unpreempted issued attempt with successful KV and waiting fences")
        eligible_step, eligible_ns = row["waitingEligible"]
        issue_step, issue_ns = row["firstIssue"]
        if (any(type(value) is not int for value in (eligible_step, eligible_ns, issue_step, issue_ns))
                or not 0 <= row["kvReceiptStep"] < eligible_step <= issue_step
                or not after["startedNs"] <= eligible_ns <= issue_ns <= after["endedNs"]):
            raise ValueError(f"{name} has out-of-order or cross-window waiting and issue stamps")
        observations[name] = {"promptTokens": row["promptTokens"], "eligibleStep": eligible_step, "issuedStep": issue_step,
                              "eligibilityToFirstIssueUs": (issue_ns - eligible_ns) / 1000}
    return {"coveredOffers": len(observations), "observations": observations}
