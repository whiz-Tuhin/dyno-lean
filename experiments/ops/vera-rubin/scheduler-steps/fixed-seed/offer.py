"""Run one isolated seed-42 completion and capture the matching counters."""

from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import random
import sys
from time import monotonic_ns

from prometheus_client import CollectorRegistry, generate_latest, multiprocess
from transformers import AutoTokenizer
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from rubin_schedule_probe import endpoint, request
from trials import capture


def write(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def snapshot(path, metrics):
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=metrics)
    path.write_bytes(generate_latest(registry))


def main():
    model_path, model, metrics, url = sys.argv[1:]
    out, runner = Path("/output"), Path("/runner")
    mode = os.environ["RUBIN_DIAG_MODE"]
    plan = json.loads((runner / "diagnostic.json").read_bytes())
    observed = mode == "on" or mode in plan.get("armBudgets", {})
    expected = {**plan["imageSources"], "core/sched/scheduler.py": plan["schedulerSha256"][mode]}
    root = Path(inspect.getfile(Scheduler)).parents[2]
    sources = {name: sha256((root / name).read_bytes()).hexdigest() for name in expected}
    if (sources != expected or AsyncScheduler.schedule is not Scheduler.schedule
            or AsyncScheduler.update_from_output is not Scheduler.update_from_output):
        raise ValueError("runtime image source or async implementation differs from the sealed diagnostic")
    write(out / "imports.json", sources)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    vocabulary = tokenizer.encode(
        "A request arrives with ordinary text about scheduling, history, reasoning, "
        "memory, workers, messages, books, maps, numbers, documents and calendars. "
        "Measure the response while several other readers use the application.", add_special_tokens=False)
    prompt = random.Random(9173).choices(vocabulary, k=plan["promptTokens"])
    prompt_digest = sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
    if prompt_digest != plan["promptSha256"]:
        raise ValueError("the tokenizer did not reconstruct the frozen long prompt")

    snapshot(out / "before.prom", metrics)
    if observed:
        before = request("begin")
    elif Path(endpoint()).exists():
        raise ValueError("the tap-off arm unexpectedly loaded the issued-step observer")
    started = monotonic_ns()
    row = capture(url, model, prompt, f"rubin-fixed-seed-{mode}", plan["seed"])
    finished = monotonic_ns()
    if observed:
        ledger = request("end")
        if before != ledger["begin"]:
            raise ValueError("different scheduler processes supplied the two snapshot marks")
        write(out / "schedule.json", ledger)
    snapshot(out / "after.prom", metrics)
    write(out / "offer.json", {**row, "promptSha256": prompt_digest, "startNs": started, "finishNs": finished})


if __name__ == "__main__":
    main()
