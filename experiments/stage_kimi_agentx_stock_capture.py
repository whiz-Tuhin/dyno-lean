"""Prepare the pinned Kimi AgentX observer, client bootstrap and sealed profiling window."""

import argparse
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .check_kimi_agentx_stock_prefill import KIND
from .glm_agentx_send_capture import HARNESS_VERSION, SENDS_ENV
from .stage_kimi_prefill_reuse import stage


MODEL = "moonshotai/Kimi-K3.1-Pro"
CONCURRENCY = 56


def prepare(source, output, duration_seconds, burst_offset_us):
    if duration_seconds < 120 or not 0 <= burst_offset_us <= (duration_seconds - 120) * 1_000_000:
        raise ValueError("the profiling phase must contain the full predeclared 120-second burst window")
    overlay = stage(source, output / "prefill-overlay", store_load_timing=True, agentx_stock=True)
    client = output / "client-bootstrap"
    client.mkdir()
    recorder = Path(__file__).with_name("glm_agentx_send_capture.py")
    (client / recorder.name).write_bytes(recorder.read_bytes())
    startup = f"""import os

if destination := os.environ.get({SENDS_ENV!r}):
    try:
        from glm_agentx_send_capture import install
        install(destination, os.environ["SLURM_JOB_ID"], capture_http=True, capture_attempts=True)
    except Exception as error:
        raise SystemExit(f"Could not initialize the pinned AgentX HTTP observer: {{error}}") from error
"""
    compile(startup, "sitecustomize.py", "exec")
    (client / "sitecustomize.py").write_text(startup)
    plan = json_bytes({"schemaVersion": 1, "kind": KIND, "model": MODEL, "concurrency": CONCURRENCY,
                       "durationSeconds": duration_seconds, "burstOffsetNs": burst_offset_us * 1000})
    (output / "window-plan.json").write_bytes(plan)
    files = {path.relative_to(output).as_posix(): sha256(path.read_bytes())
             for path in sorted(output.rglob("*")) if path.is_file()}
    manifest = {"schemaVersion": 1, "kind": KIND + "-capture-packet", "engineRevision": overlay["engineRevision"],
                "clientVersion": HARNESS_VERSION, "referenceSlurmJobId": "45687",
                "windowPlanSha256": sha256(plan), "filesSha256": files}
    (output / "capture-manifest.json").write_bytes(json_bytes(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--duration-seconds", type=int, default=3600)
    parser.add_argument("--burst-offset-us", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output directory")
    result = prepare(args.source, args.output, args.duration_seconds, args.burst_offset_us)
    print(result["windowPlanSha256"])


if __name__ == "__main__":
    main()
