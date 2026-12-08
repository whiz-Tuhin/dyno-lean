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


def read_settings() -> tuple[int | None, bool]:
    bound, mode = os.environ.get(BOUND_ENV), os.environ.get(MODE_ENV)
    if bound is None and mode is None:
        return None, False
    if (bound is None or not bound.isascii() or not bound.isdecimal()
            or not 0 < int(bound) < SERVICE_CONTEXT_TOKENS or mode not in ("0", "1")):
        raise ValueError("invalid decode length batching settings")
    return int(bound), mode == "1"


bound, enabled = read_settings()
rows = []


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


def allows_running(request, step: int) -> bool:
    return not enabled or is_short(request) == (step % 2 == 0)


def allows_admission(request, scheduler) -> bool:
    if not enabled:
        return True
    short = is_short(request)
    if short != (scheduler.current_step % 2 == 0):
        return False
    same_cohort = sum(is_short(active) == short for active in scheduler.running)
    return same_cohort < ACTIVE_LIMIT - 1


def record(scheduler, num_scheduled_tokens: dict[str, int]) -> None:
    if bound is None or not num_scheduled_tokens:
        return
    short_scheduled = sum(is_short(scheduler.requests[req_id]) for req_id in num_scheduled_tokens)
    short_active = sum(is_short(request) for request in scheduler.running)
    rows.append({"step": scheduler.current_step,
                 "shortScheduled": short_scheduled, "longScheduled": len(num_scheduled_tokens) - short_scheduled,
                 "shortActive": short_active, "longActive": len(scheduler.running) - short_active})


def snapshot() -> dict | None:
    if bound is None:
        return None
    return {"bound": bound, "enabled": enabled, "rows": list(rows)}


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
        (running, "            if not _dyno_length_batch.allows_running(request, self.current_step):\n"
                  "                req_index += 1\n"
                  "                continue\n\n" + running),
        (waiting, "                if not load_kv_async and not _dyno_length_batch.allows_admission(request, self):\n"
                  "                    skip_request(request_queue)\n"
                  "                    continue\n\n" + waiting),
        (finish, "        _dyno_length_batch.record(self, num_scheduled_tokens)\n" + finish),
    ), source.name)
