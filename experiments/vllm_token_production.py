"""Record native token production for a pinned single-device vLLM profile."""

from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .vllm_first_output import SOURCE_SHA256 as ASYNC_SOURCE_SHA256
from .vllm_forward_events import SOURCE_SHA256 as RUNNER_SOURCE_SHA256
from .vllm_nixl_receive_probe import CORE_SOURCE_SHA256, patch_source


FILE = "decode-token-production.json"
ENV = "DYNO_LEAN_TOKEN_PRODUCTION_FILE"
MAX_ROWS = 131_072


class TokenProduction:
    def __init__(self, path: Path | None, capacity: int = MAX_ROWS):
        self.path = path
        self.capacity = capacity
        self.active = False
        self.closed = False
        self.error = None
        self.current = ContextVar("dynolean_producing_batch", default=None)
        self.scheduled = {}
        self.materialized = {}
        self.request_ids = {}
        self.last_token = {}
        self.rows = []

    def _invalidate(self, reason: str) -> None:
        if self.error is None:
            self.error = reason

    def start(self, drained: bool) -> None:
        if self.path is None:
            return
        if self.active or self.closed or not drained:
            self._invalidate("profiling did not start with an idle EngineCore")
        self.active = True

    def remember(self, request) -> None:
        if not self.active or self.error:
            return
        attempt, request_id = request.request_id, request.external_req_id
        if (not isinstance(request_id, str) or not request_id or not attempt
                or attempt in self.request_ids or len(self.request_ids) >= self.capacity):
            self._invalidate("missing, duplicate, or excess native attempt IDs")
            return
        self.request_ids[attempt] = request_id

    @contextmanager
    def producing(self, batch: int, scheduler_output):
        if not self.active or self.error:
            yield
            return
        identity = id(scheduler_output)
        if (type(batch) is not int or batch < 1 or self.current.get() is not None or identity in self.scheduled
                or len(self.scheduled) >= self.capacity):
            self._invalidate("nested, duplicate, or excess in-flight model batches")
            yield
            return
        self.scheduled[identity] = scheduler_output, batch
        prior = self.current.set(batch)
        try:
            yield
        finally:
            self.current.reset(prior)

    def materialize(self, batch: int, native) -> None:
        if not self.active or self.error:
            return
        identity = id(native)
        if (identity in self.materialized or len(self.materialized) >= self.capacity
                or len(native.req_ids) != len(native.sampled_token_ids)
                or len(native.req_ids) != len(set(native.req_ids))):
            self._invalidate("ambiguous, malformed, or excess native model output")
            return
        # Snapshot the original Python lists before the scheduler can truncate them.
        tokens = {attempt: tuple(ids) for attempt, ids in zip(native.req_ids, native.sampled_token_ids) if ids}
        self.materialized[identity] = native, batch, tokens

    def consume(self, scheduler_output, native, outputs) -> None:
        if not self.active or self.error:
            return
        scheduled = self.scheduled.pop(id(scheduler_output), None)
        materialized = self.materialized.pop(id(native), None)
        emitted = {}
        for batch_output in outputs.values():
            for output in batch_output.outputs:
                attempt, tokens = output.request_id, output.new_token_ids
                if tokens:
                    if attempt in emitted:
                        self._invalidate("duplicate scheduler emission in one step")
                        return
                    emitted[attempt] = tuple(tokens)

        if materialized is None:
            if emitted or native and any(native.sampled_token_ids):
                self._invalidate("scheduler received tokens without a marked native forward")
            return
        _, batch, tokens = materialized
        if scheduled is None or scheduled[1] != batch or tokens != emitted:
            self._invalidate("native model output disagrees with marked scheduler consumption")
            return
        if len(self.rows) + len(emitted) > self.capacity:
            self._invalidate("native token ledger exceeded capture limit")
            return

        for attempt, token_ids in emitted.items():
            previous_batch, ordinal = self.last_token.get(attempt, (0, 0))
            if (len(token_ids) != 1 or type(token_ids[0]) is not int or not 0 <= token_ids[0] < 2**32
                    or attempt not in self.request_ids or batch <= previous_batch
                    or scheduler_output.num_scheduled_tokens.get(attempt) != 1):
                self._invalidate("unmatched, repeated, or non-single-token native emission")
                return
            self.last_token[attempt] = batch, ordinal + 1
            self.rows.append({"attemptId": attempt, "ordinal": ordinal + 1, "batch": batch,
                              "tokenId": token_ids[0]})

    def stop(self, drained: bool) -> None:
        if self.path is None:
            return
        if not self.active or self.closed or not drained or self.scheduled or self.materialized:
            self._invalidate("profiling ended with unfinished or unmatched model work")
        self.active, self.closed = False, True
        receipt = {"schemaVersion": 1, "kind": "vllm-decode-token-production", "enginePid": os.getpid(),
                   "invalid": self.error is not None, "error": self.error,
                   "dynamoRequestIdsByAttempt": self.request_ids, "produced": self.rows}
        temporary = self.path.with_suffix(".tmp")
        temporary.write_bytes(json_bytes(receipt))
        temporary.replace(self.path)


def join_offer_ids(receipt: dict, offers_by_request: dict[str, str]) -> list[dict]:
    """Resolve native attempt IDs using the verified frontend request-to-offer join."""
    if (receipt.get("schemaVersion") != 1 or receipt.get("kind") != "vllm-decode-token-production"
            or receipt.get("invalid") is not False or receipt.get("error") is not None):
        raise ValueError("invalid native token ledger")
    attempts = receipt["dynamoRequestIdsByAttempt"]
    matched = {attempt: offers_by_request[dynamo] for attempt, dynamo in attempts.items()
               if dynamo in offers_by_request}
    if len(set(matched.values())) != len(matched):
        raise ValueError("multiple native decode attempts match one frontend offer")
    produced = []
    for row in receipt["produced"]:
        attempt = row["attemptId"]
        if attempt not in matched:
            raise ValueError("native produced token lacks a verified frontend offer")
        produced.append({**row, "offerId": matched[attempt]})
    return produced


path = os.environ.get(ENV)
trace = TokenProduction(Path(path) if path else None)
IMPORT = "from experiments.vllm_token_production import trace as _token_production\n"


def _read_pinned(source: Path, digest: str, staged: bytes | None = None) -> str:
    raw = source.read_bytes()
    if sha256(raw) != digest:
        raise ValueError(f"token production requires the pinned {source.name}")
    return (raw if staged is None else staged).decode()


def instrument_runner(source: Path, marked_runner: bytes | None = None) -> bytes:
    code = _read_pinned(source, RUNNER_SOURCE_SHA256, marked_runner)
    imports = "from vllm.logger import init_logger"
    state = "        self.execute_model_state = ExecuteModelState(\n"
    fields = "    num_spec_tokens_to_schedule: int\n\n\nclass BatchReqState"
    sample = "        num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule\n"
    output = "        # Collect KV transfer results now; finalize saves after the drafter runs."
    return patch_source(code, (
        (imports, IMPORT + imports),
        (fields, fields.replace(": int\n", ": int\n    token_production_batch: int | None = None\n", 1)),
        (state, state + "            token_production_batch=_token_production.current.get(),\n"),
        (sample, sample + "        token_production_batch = self.execute_model_state.token_production_batch\n"),
        (output, "        if token_production_batch is not None:\n"
                 "            async_output._dynolean_token_production_batch = token_production_batch\n\n" + output),
    ), source.name)


def instrument_async_output(source: Path) -> bytes:
    code = _read_pinned(source, ASYNC_SOURCE_SHA256)
    start = code.index("class AsyncOutput(")
    end = code.index("    def get_kv_connector_output", start)
    returned = "        return self.model_runner_output"
    patched = patch_source(code[start:end], ((returned,
        "        if (batch := getattr(self, '_dynolean_token_production_batch', None)) is not None:\n"
        "            _token_production.materialize(batch, self.model_runner_output)\n" + returned),), source.name)
    code = code[:start] + patched.decode() + code[end:]
    imports = "from vllm.v1.outputs import ("
    return patch_source(code, ((imports, IMPORT + imports),), source.name)


def instrument_core(source: Path, marked_core: bytes | None = None) -> bytes:
    code = _read_pinned(source, CORE_SOURCE_SHA256, marked_core)
    imports = "import vllm.envs as envs"
    remember = "        frontend_hashes = frontend_block_hashes(request, self.prefix_hash_config)"
    consume = "        self._attach_iteration_details(engine_core_outputs, iteration_details)"
    if code.count(consume) != 2:
        raise ValueError("token production requires both pinned scheduler output paths")
    code = code.replace(consume, "        _token_production.consume(scheduler_output, model_output, engine_core_outputs)\n"
                                 + consume)
    profile = "        self.model_executor.profile(\n"
    after_profile = "\n\n    def reset_mm_cache(self):"
    return patch_source(code, (
        (imports, IMPORT + imports),
        (remember, "        _token_production.remember(request)\n" + remember),
        (profile, "        if _token_production.active and not is_start:\n"
                  "            if (markers := getattr(self, '_decode_markers', None)) is not None:\n"
                  "                markers.clock_anchor()\n" + profile),
        (after_profile, "\n        if _token_production.path is not None:\n"
                        "            drained = not self.scheduler.has_unfinished_requests() and not self.batch_queue\n"
                        "            if is_start:\n"
                        "                _token_production.start(drained)\n"
                        "                if (markers := getattr(self, '_decode_markers', None)) is not None:\n"
                        "                    markers.clock_anchor()\n"
                        "            else:\n"
                        "                _token_production.stop(drained)" + after_profile),
    ), source.name)
