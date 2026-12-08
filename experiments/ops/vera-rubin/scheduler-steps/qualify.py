"""Run the instrumented return/cap expressions with synthetic steps, plus a real archived log join."""
import argparse
import ast
import copy
from hashlib import sha256
import json
import os
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import rubin_schedule_probe as tap
from verify import check_ledger, joined_native, visible_check


def run(stage, archived):
    source = stage / "runner/scheduler.py"
    tree = ast.parse(source.read_bytes())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "schedule")
    tail = [ast.unparse(x) for x in method.body[-2:]]
    if tail != ["_rubin_observe(self, scheduler_output)", "return scheduler_output"]:
        raise ValueError("wrong patched return boundary")
    constructor = next(n for n in ast.walk(method) if isinstance(n, ast.Call) and ast.unparse(n.func) == "SchedulerOutput")
    kwargs = {k.arg: ast.unparse(k.value) for k in constructor.keywords}
    if any(kwargs[k] != k for k in ("num_scheduled_tokens", "total_num_scheduled_tokens")):
        raise ValueError("scheduler output does not carry the asserted native counts")
    targets = ["total_num_scheduled_tokens = sum(num_scheduled_tokens.values())",
               "assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens"]
    native_checks = [ast.unparse(n) for n in method.body if ast.unparse(n) in targets]
    if native_checks != targets:
        raise ValueError("pinned native assertion changed")
    body = ["def schedule(self, scheduler_output):", "    num_scheduled_tokens = scheduler_output.num_scheduled_tokens",
            *["    " + s for s in native_checks], "    scheduler_output.total_num_scheduled_tokens = total_num_scheduled_tokens",
            *["    " + s for s in tail]]
    ns = {"_rubin_observe": tap.observe}
    exec(compile("\n".join(body), str(source), "exec"), ns)
    fake = type("Scheduler", (), {"__module__": "vllm.v1.core.sched.scheduler", "schedule": ns["schedule"]})()
    native = joined_native((archived / "frontend.log").read_text(), (archived / "worker.log").read_text(), "rubin-near-limit")
    name = native + "-a1b2c3d4"
    fake.requests = {name: SimpleNamespace(num_prompt_tokens=983040)}
    fake.max_num_scheduled_tokens = 8192
    fake.scheduler_config = SimpleNamespace(max_num_batched_tokens=8192)
    plan = json.loads((stage / "runner/diagnostic.json").read_bytes())
    real = json.loads((archived / "long-context.json").read_bytes())["nearLimit"]
    if not visible_check(real, plan, json.loads((stage / "runner/workload.json").read_bytes())):
        raise ValueError("historical same-setting visible gate failed")
    with TemporaryDirectory() as tmp:
        os.environ["RUBIN_SCHEDULE_SOCKET"] = str(Path(tmp) / "control")
        def step(num):
            output = SimpleNamespace(num_scheduled_tokens={name: num} if num else {})
            if fake.schedule(output) is not output:
                raise ValueError("hook substituted a scheduler output")
        step(0)
        tap.request("begin")
        start = time.monotonic_ns()
        for num in [8192] * 120 + [0, 4, 4, 0]:
            step(num)
        finish = time.monotonic_ns()
        ledger = tap.request("end")
    offer = {**real, "startNs": start, "finishNs": finish}
    hashes = {"schedule": sha256(source.read_bytes()).hexdigest(), "observer": sha256(Path(tap.__file__).read_bytes()).hexdigest()}
    def check(value):
        return check_ledger(value, offer, native, 8192, hashes)
    result = check(ledger)
    if (result["returnedSteps"], result["issuedTokens"], result["zeroSteps"]) != (124, 983048, 2):
        raise ValueError("missing a zero/chunk or token in the synthetic window")
    def reject(value):
        try:
            check(value)
        except ValueError:
            return
        raise ValueError("tampered ledger accepted")
    missing = copy.deepcopy(ledger)
    del missing["steps"][2]
    reject(missing)
    swapped = copy.deepcopy(ledger)
    swapped["steps"][3][-1][0][0] = "another-request"
    reject(swapped)
    reject({**ledger, "error": "overflow"})
    reject({**ledger, "loadedSourceSha256": {"schedule": "unmatched"}})
    smaller = copy.deepcopy(ledger)
    for row in smaller["steps"]:
        row[2] = 4096
    if check(smaller)["stepsAboveNativeCap"] != 120:
        raise ValueError("different native cap was hidden")
    prometheus = runpy.run_path(str(stage / "histogram.py"))
    before = prometheus["histogram"](archived / "before.prom")
    after = prometheus["histogram"](archived / "after-near-limit.prom")
    observed = prometheus["interval"](before, after)
    return {"stageManifestSha256": sha256((stage / "inputs.sha256").read_bytes()).hexdigest(),
            "imageSha256": (stage / "image.sha256").read_text().strip(),
            "originalSchedulerSha256": plan["imageSources"]["core/sched/scheduler.py"],
            "instrumentedSchedulerSha256": plan["instrumentedSchedulerSha256"],
            "archivedPrometheusSampleCount": observed["steps"], "fixtureSha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "scope": "local synthetic queue data at the exact extracted native summation/assertion and return boundary",
            "retainedArchivedVisibleControl": True, "archivedRequestJoin": True, "syntheticSteps": result["returnedSteps"],
            "syntheticIssuedTokens": result["issuedTokens"], "syntheticZeroSteps": result["zeroSteps"],
            "rejectedMissingStepSwappedRequestOverflowChangedSource": True, "distinctNativeCapMeasured": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("archived", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.stage, args.archived), indent=2, sort_keys=True))
