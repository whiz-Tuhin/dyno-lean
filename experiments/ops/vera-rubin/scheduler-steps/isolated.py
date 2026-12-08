"""One fixed isolated request per cold start, with one whole-window native ledger when enabled."""
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import random
import sys

from long_context import completion
from rubin_schedule_probe import endpoint, request
from prometheus_client import CollectorRegistry, generate_latest, multiprocess
from transformers import AutoTokenizer
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def main():
    model_path, model, metrics, url = sys.argv[1:]
    out, runner = Path("/output"), Path("/runner")
    mode = os.environ["RUBIN_DIAG_MODE"]
    plan = json.loads((runner / "diagnostic.json").read_bytes())
    workload = json.loads((runner / "workload.json").read_bytes())
    root = Path(inspect.getfile(Scheduler)).parents[2]
    sources = {name: sha256((root / name).read_bytes()).hexdigest() for name in plan["imageSources"]}
    expected = dict(plan["imageSources"])
    if mode == "on":
        expected["core/sched/scheduler.py"] = plan["instrumentedSchedulerSha256"]
    if sources != expected or AsyncScheduler.schedule is not Scheduler.schedule:
        raise ValueError("unrecognized scheduler/async-handler source or async scheduling override")
    save(out / "imports.json", {"moduleDigests": sources, "asyncInheritsSchedule": True, "mode": mode})
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    text = ("A request arrives with ordinary text about scheduling, history, reasoning, "
            "memory, workers, messages, books, maps, numbers, documents and calendars. "
            "Measure the response while several other readers use the application.")
    spec = workload["requests"][0]
    prompt = random.Random(9173).choices(tokenizer.encode(text, add_special_tokens=False), k=spec["promptTokens"])
    if sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest() != spec["promptSha256"]:
        raise ValueError("historical token prompt changed")
    def snapshot(name):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry, path=metrics)
        (out / name).write_bytes(generate_latest(registry))
    snapshot("before.prom")
    if mode == "on":
        before = request("begin")
    elif Path(endpoint()).exists():
        raise ValueError("untapped control unexpectedly loaded an observer")
    row = completion(url, model, prompt, spec["id"], 480)
    if mode == "on":
        ledger = request("end")
        if before != ledger["begin"]:
            raise ValueError("different scheduler processes supplied snapshots")
        save(out / "schedule.json", ledger)
    snapshot("after.prom")
    save(out / "offer.json", row)


if __name__ == "__main__":
    main()
