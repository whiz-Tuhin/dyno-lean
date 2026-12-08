"""Length-homogeneous decode batching for the pinned single-rank vLLM experiment."""

import os
from pathlib import Path

from dynosim.capture import sha256

from .vllm_nixl_receive_probe import patch_source


SCHEDULER_SHA256 = "8f5bd5d0a4ee344d23466fdb842716042673f6c9a081d5c80bae565a9d514b41"
BOUND_ENV = "DYNO_LEAN_LENGTH_BATCH_BOUND"
MODE_ENV = "DYNO_LEAN_LENGTH_BATCH_MODE"
ACTIVE_LIMIT = 16
SERVICE_CONTEXT_TOKENS = 4096


def read_settings() -> tuple[int | None, str]:
    bound, mode = os.environ.get(BOUND_ENV), os.environ.get(MODE_ENV)
    if bound is None and mode is None:
        return None, "0"
    if (bound is None or not bound.isascii() or not bound.isdecimal()
            or not 0 < int(bound) < SERVICE_CONTEXT_TOKENS or mode not in ("0", "1", "strict", "ready")):
        raise ValueError("invalid decode length batching settings")
    return int(bound), mode


bound, policy = read_settings()
enabled = policy != "0"
rows = []
ready_groups = set()
selected_short = False
ready_attempts = empty_ready_attempts = fallback_attempts = 0


def check_scheduler(scheduler) -> None:
    if bound is None:
        return
    parallel = scheduler.parallel_config
    config = scheduler.vllm_config
    if (scheduler.max_num_active_reqs != ACTIVE_LIMIT or scheduler.max_model_len != SERVICE_CONTEXT_TOKENS
            or parallel.tensor_parallel_size != 1 or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1 or scheduler.dcp_world_size != 1 or scheduler.pcp_world_size != 1
            or config.model_config.supports_multimodal_inputs or scheduler.is_encoder_decoder
            or config.speculative_config is not None or scheduler.lora_config is not None):
        raise ValueError("decode length batching requires the sealed single-rank text decoder with 16 active slots")


def is_short(request) -> bool:
    if request.resumable:
        raise ValueError("the decode length batching experiment requires a fixed prompt and output budget")
    return request.num_prompt_tokens + request.max_tokens <= bound


def begin_step(scheduler) -> None:
    if policy not in {"strict", "ready"}:
        return
    global ready_groups, selected_short, ready_attempts, fallback_attempts
    ready_groups = set()
    for request in scheduler.running:
        computed, placeholders = request.num_computed_tokens, request.num_output_placeholders
        if (scheduler.current_step >= request.next_decode_eligible_step
                and request.num_tokens_with_spec + placeholders > computed
                and (not placeholders or computed + 2 - placeholders < request.num_prompt_tokens + request.max_tokens)):
            ready_groups.add(is_short(request))
    if len(scheduler.running) < ACTIVE_LIMIT and len(ready_groups) < 2:
        short_active = sum(is_short(request) for request in scheduler.running)
        active = {True: short_active, False: len(scheduler.running) - short_active}
        for request in scheduler.kv_holding_waiting:
            if request.num_stale_output_tokens and not request.drop_stale_output:
                continue
            status = request.status.name
            if (status in {"WAITING", "PREEMPTED"}
                    or (status == "WAITING_FOR_REMOTE_KVS"
                        and request.request_id in scheduler.finished_recving_kv_req_ids
                        and request.request_id not in scheduler.failed_recving_kv_req_ids)):
                short = is_short(request)
                if active[short] < ACTIVE_LIMIT - 1:
                    ready_groups.add(short)
            if len(ready_groups) == 2:
                break
    selected_short = scheduler.current_step % 2 == 0
    if ready_groups:
        ready_attempts += 1
    if policy == "ready" and len(ready_groups) == 1 and selected_short not in ready_groups:
        selected_short = not selected_short
        fallback_attempts += 1


def allows_running(request, step: int) -> bool:
    return not enabled or is_short(request) == (selected_short if policy in {"strict", "ready"} else step % 2 == 0)


def allows_admission(request, scheduler) -> bool:
    if not enabled:
        return True
    short = is_short(request)
    if not allows_running(request, scheduler.current_step):
        return False
    same_cohort = sum(is_short(active) == short for active in scheduler.running)
    return same_cohort < ACTIVE_LIMIT - 1


def record(scheduler, num_scheduled_tokens: dict[str, int]) -> None:
    global empty_ready_attempts
    if bound is None:
        return
    measured = policy in {"strict", "ready"}
    if not num_scheduled_tokens:
        if measured and ready_groups:
            empty_ready_attempts += 1
        return
    short_scheduled = sum(is_short(scheduler.requests[req_id]) for req_id in num_scheduled_tokens)
    short_active = sum(is_short(request) for request in scheduler.running)
    row = {"step": scheduler.current_step,
           "shortScheduled": short_scheduled, "longScheduled": len(num_scheduled_tokens) - short_scheduled,
           "shortActive": short_active, "longActive": len(scheduler.running) - short_active}
    if measured:
        row.update(readyShort=True in ready_groups, readyLong=False in ready_groups)
    rows.append(row)


def snapshot() -> dict | None:
    if bound is None:
        return None
    evidence = {"bound": bound, "enabled": enabled, "rows": list(rows)}
    if policy in {"strict", "ready"}:
        evidence.update(policy=policy, readyAttempts=ready_attempts, emptyReadyAttempts=empty_ready_attempts,
                        fallbackAttempts=fallback_attempts)
    if os.environ.get("DYNO_LEAN_COHORT_READINESS") == "1":
        from .vllm_cohort_readiness import trace

        evidence["readinessObservation"] = trace.snapshot()
    return evidence


def instrument_scheduler(source: Path) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != SCHEDULER_SHA256:
        raise ValueError("the scheduler differs from the pinned vLLM decode length batching source")
    setup = "        self.num_executed_steps = 0\n"
    running = "            # Schedule newly needed KV blocks for the request."
    waiting = "                # During async KV load, no forward pass is run yet."
    finish = '        with record_function_or_nullcontext("schedule: update_after_schedule"):'
    return patch_source(raw.decode(), (
        ("import time\n", "import time\n\nfrom experiments import vllm_length_batch as _dyno_length_batch\n"),
        (setup, setup + "        _dyno_length_batch.check_scheduler(self)\n"),
        ("        self.current_step += 1\n", "        self.current_step += 1\n        _dyno_length_batch.begin_step(self)\n"),
        (running, "            if not _dyno_length_batch.allows_running(request, self.current_step):\n"
                  "                req_index += 1\n"
                  "                continue\n\n" + running),
        (waiting, "                if not load_kv_async and not _dyno_length_batch.allows_admission(request, self):\n"
                  "                    skip_request(request_queue)\n"
                  "                    continue\n\n" + waiting),
        (finish, "        _dyno_length_batch.record(self, num_scheduled_tokens)\n" + finish),
    ), source.name)
