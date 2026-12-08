"""Render the live Dyno-Lean campaign and serve its benchmark evidence locally."""

from __future__ import annotations

import argparse
import fcntl
import html
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median
from string import Template
from threading import Thread
from time import sleep
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from . import agentx_dashboard, campaign_loop, campaign_portfolio, campaign_serving


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = ROOT / ".lake/agent-campaign"
RESULTS = ROOT / "experiments/results"
TEMPLATE = Path(__file__).with_suffix(".html")
ARCHIVE = "https://github.com/whiz-Tuhin/dyno-lean/blob/2ab2479/experiments/results"
BENCHMARK_FILES = frozenset({
    "kv-transfer-cpu.json", "request-hash-cpu.json", "slot-tracker-active-sequences.json",
    "live-http-serving.json", "live-picker-tmpfs.json", "engine-queue-budget.json",
    "live-kv-transfer-ab-500.json", "live-kv-transfer-aa-500.json",
    "vllm-handoff-scheduler-probe.json", "engine-codesign-replay.json", "queue-threshold-sweep.json",
    "sglang-queue-engagement.json", "vllm-kv-readmissions.json",
})
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6,12}Z")
STATUS_TIMEZONE = ZoneInfo("America/Los_Angeles")
ROLES = ("designer", "executor", "reviewer")
WORKSTREAM_EVIDENCE = {
    "admission-actor.json": RESULTS / "admission-actor-boundary.json",
    "engine-scheduler-fixture.json": RESULTS / "vllm-scheduler-fixture.json",
}


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def timer_status() -> tuple[str, str]:
    try:
        result = subprocess.run(
            ["systemctl", "--user", "show", "dyno-lean-campaign.timer",
             "-p", "ActiveState", "-p", "NextElapseUSecRealtime"],
            text=True, capture_output=True, timeout=2,
            env={**os.environ, "TZ": "America/Los_Angeles"},
        )
    except (OSError, subprocess.TimeoutExpired):
        return "Timer unavailable", ""
    if result.returncode:
        return "Timer unavailable", ""
    values = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if values.get("ActiveState") == "active":
        return "Timer enabled", values.get("NextElapseUSecRealtime", "")
    return "Timer paused", ""


def local_time(value: str) -> str:
    return datetime.fromisoformat(value).astimezone(STATUS_TIMEZONE).strftime("%b %d, %-I:%M %p %Z") if value else ""


def result_link(filename: str, served: bool) -> str:
    return f"data/{filename}" if served else f"{ARCHIVE}/{filename}"


def round_is_active(state: Path) -> bool:
    try:
        with (state / "round.lock").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def role_steps(current: Path | None, active_role: str) -> str:
    items = []
    for role in ROLES:
        report = read_json(current / f"{role}.execution.json") if current else {}
        state = "done" if report.get("exitCode") == 0 else "active" if role == active_role else ""
        items.append(f'<li class="{state}">{role.title()}</li>')
    return "".join(items)


def render_workstreams(state: Path, served: bool) -> str:
    articles = []
    snapshot = read_json(state / "workstreams.json") or read_json(RESULTS / "dashboard-workstreams.json")
    for item in snapshot.get("workstreams", []):
        name = item.get("evidence")
        evidence = WORKSTREAM_EVIDENCE.get(name)
        link = ""
        if evidence and evidence.is_file():
            href = f"data/{name}" if served else os.path.relpath(evidence, state)
            link = f'<a href="{html.escape(href)}" target="_blank" rel="noopener">Evidence</a>'
        articles.append(f'<article><div class="result-heading"><h3>{html.escape(item["title"])}</h3>'
                        f'<span>{html.escape(item["state"])}</span></div><p>{html.escape(item["summary"])}</p>{link}</article>')
    return "".join(articles)


def render_serving(state: Path) -> str:
    rows = []
    config = read_json(state / "serving.json")
    for job in config.get("jobs", []):
        name = job["id"]
        if not campaign_serving.JOB_ID.fullmatch(name):
            continue
        directory = state / "serving" / name
        result = read_json(directory / "results.json")
        if result:
            arms = [pair[arm] for pair in result["pairs"] for arm in ("baseline", "candidate")]
            requests = sum(arm["requests"] for arm in arms)
            qualified = sum(arm["offeredLoad"]["qualifiedRequests"] for arm in arms)
            detail = f"{qualified:,} of {requests:,} offers within SLO"
            if result.get("kind", "").startswith("dynamo-cpu-transfer-fixture-http-"):
                baseline_counts = [pair["baseline"] for pair in result["pairs"]]
                candidate_counts = [pair["candidate"] for pair in result["pairs"]]
                cpu_base = 1000 * median(arm["frontendCpuMsPerRequest"] for arm in baseline_counts)
                cpu_candidate = 1000 * median(arm["frontendCpuMsPerRequest"] for arm in candidate_counts)
                time_base = median(arm["ttftMs"]["p95"] for arm in baseline_counts)
                time_candidate = median(arm["ttftMs"]["p95"] for arm in candidate_counts)
                detail += (f" · Baseline to candidate · frontend CPU {cpu_base:.1f} to {cpu_candidate:.1f} µs/request"
                           f" · TTFT p95 {time_base:.2f} to {time_candidate:.2f} ms"
                           " · Synthetic residency and CPU test workers")
            if all(arm.get("leanVerdict", {}).get("status") == "accepted" for arm in arms):
                detail += " · Lean checked"
            link = f"serving/{name}/results.json"
            detail += f' · <a href="{link}">Paired data</a>'
        elif (directory / "running").is_file():
            detail = "Running" if round_is_active(state) else "Interrupted"
        elif (directory / "error.json").is_file():
            detail = "Failed"
        elif job.get("manual"):
            detail = "Queued"
        else:
            gate = campaign_serving.control_status(state, config, job)
            detail = "Queued" if gate == "Ready" else gate
        rows.append(f'<article><h3>{name} · {int(job["rate"]):,} req/s</h3><p>{detail}</p></article>')
    return "".join(rows)


def render_portfolio(state: Path, active: bool) -> str:
    rows = []
    for item in campaign_portfolio.cards(state, active):
        track = item["id"]
        status = html.escape(item["status"].capitalize())
        caption = html.escape(item.get("summary", ""))
        scope = html.escape(item.get("scope", ""))
        evidence = (f'<a href="portfolio/{track}/result.json">Check receipt</a>'
                    if item["status"] in ("completed", "blocked") else "")
        rows.append(f'<article><div class="result-heading"><h3>{html.escape(item["title"])}</h3>'
                    f'<span>{status}</span></div><small>{scope}</small><p>{caption}</p>{evidence}</article>')
    return "".join(rows)


def percent_change(ratio: float, places: int = 0) -> str:
    return f"{(ratio - 1) * 100:+.{places}f}%".replace("-", "−")


def measurements() -> list[tuple[str, str, str, str, str]]:
    transfer_report = read_json(RESULTS / "kv-transfer-cpu.json")
    transfer = next(item["report"]["cases"] for item in transfer_report["comparisons"]
                    if item["candidate"] == "sort-kv-transfer-suffix")
    transfer_changes = sorted(round(100 * (1 - case["medianPairedRatio"])) for case in transfer
                              if case["shape"] == "roots-first" and case["sources"] in (64, 256))
    hashes = read_json(RESULTS / "request-hash-cpu.json")["cases"]
    hash_ratio = min(case["medianPairedRatio"] for case in hashes
                     if case["shape"] in ("text", "keyed") and case["tokens"] == 16)
    slot = read_json(RESULTS / "slot-tracker-active-sequences.json")["summary"]
    picker = read_json(RESULTS / "live-picker-tmpfs.json")
    live = read_json(RESULTS / "live-http-serving.json")["totals"]
    return [
        ("KV-transfer summary", "Component CPU", f"{transfer_changes[0]}–{transfer_changes[-1]}% lower",
         "Median construction time, 64 and 256 mixed sources", "kv-transfer-cpu.json"),
        ("Short text hashing", "Component CPU", percent_change(hash_ratio),
         "Best median time change, 16-token text and keyed paths", "request-hash-cpu.json"),
        ("Slot-tracker projection", "CPU replay", percent_change(slot["projectionP99"]["medianPairedRatio"]),
         f"Projection p99; add p99 {percent_change(slot['addP99']['medianPairedRatio'])}", "slot-tracker-active-sequences.json"),
        ("HTTP picker throughput", "Live CPU Mocker", percent_change(picker["medianPairedRatios"]["requestsPerSecond"], 2),
         f"Essentially flat; {live['requests'] + picker['requests']:,} requests across both rounds", "live-picker-tmpfs.json"),
    ]


def render(state: Path, *, served: bool) -> str:
    paths = sorted((path for path in (state / "runs").glob("*") if RUN_ID.fullmatch(path.name)), reverse=True)
    current = paths[0] if paths else None
    result = read_json(current / "result.json") if current else {}
    details = read_json(current / "designer.json") if current else {}
    phase = "Waiting for first round"
    active_role = ""
    for role in ROLES:
        if current and (current / f"{role}.prompt.txt").is_file():
            active_role = role
    if result:
        phase = f"Round {result['outcome']}"
    elif current and round_is_active(state):
        recorded_phase = read_json(current / "phase.json").get("phase")
        if recorded_phase in campaign_loop.COMPONENT_PHASES:
            phase = campaign_loop.COMPONENT_PHASES[recorded_phase]
            active_role = recorded_phase
        elif active_role == "executor" and (current / "benchmark.started").is_file():
            phase = "Paired CPU benchmark active"
        else:
            phase = f"{active_role.capitalize()} active" if active_role else "Round starting"
    elif current:
        phase = "Round interrupted"
        active_role = ""
    if (state / "BLOCKED").is_file():
        phase = "Campaign blocked"
    timer_label, next_run = timer_status()
    activity = result.get("summary") or details.get("summary") or "The campaign runner will record the experiment here."
    stamp = result.get("finishedAt") or (read_json(current / "started.json").get("startedAt") if current else "")
    evidence_rows = []
    for title, scope, value, explanation, filename in measurements():
        evidence_rows.append(f'<tr><th scope="row">{html.escape(title)}<small>{html.escape(scope)}</small></th>'
                             f'<td class="measure">{value}</td><td>{html.escape(explanation)}</td>'
                             f'<td><a href="{result_link(filename, served)}" target="_blank" rel="noopener">Run data</a></td></tr>')
    reviewed = []
    for run in paths:
        record = read_json(run / "result.json")
        if not record:
            continue
        scope = record.get("measurementScope", "none")
        heading = record["outcome"].capitalize()
        if scope != "none":
            heading += f" · {scope}"
        elif record["outcome"] == "verified":
            heading += " · Correctness"
        raw_benchmark = ""
        if (run / "benchmark/results.json").is_file():
            raw_benchmark = f' · <a href="runs/{run.name}/benchmark/results.json" target="_blank" rel="noopener">Paired timings</a>'
        reviewed.append(f'<article><div class="result-heading"><h3>{html.escape(heading)}</h3><time>{local_time(record.get("finishedAt", ""))}</time></div>'
                        f'<p>{html.escape(record["summary"])}</p><a href="runs/{run.name}/result.json" target="_blank" rel="noopener">Round record</a>{raw_benchmark}</article>')
    return Template(TEMPLATE.read_text()).substitute(
        phase=html.escape(phase), timer=html.escape(timer_label), next_run=html.escape(next_run or "Unavailable"),
        activity=html.escape(activity), stamp=html.escape(local_time(stamp or "")), steps=role_steps(current, active_role),
        workstreams=render_workstreams(state, served), agentx=agentx_dashboard.render(state),
        serving=render_serving(state),
        portfolio=render_portfolio(state, round_is_active(state)),
        measurements="".join(evidence_rows), reviewed="".join(reviewed) or '<p class="secondary">No reviewed rounds yet.</p>',
        replay_link=result_link("engine-queue-budget.json", served), pilot_link=result_link("live-http-serving.json", served),
        codesign_link="data/engine-codesign-replay.json" if served else
        os.path.relpath(RESULTS / "engine-codesign-replay.json", state),
        threshold_link="data/queue-threshold-sweep.json" if served else
        os.path.relpath(RESULTS / "queue-threshold-sweep.json", state),
        sglang_link="data/sglang-queue-engagement.json" if served else
        os.path.relpath(RESULTS / "sglang-queue-engagement.json", state),
        readmissions_link="data/vllm-kv-readmissions.json" if served else
        os.path.relpath(RESULTS / "vllm-kv-readmissions.json", state),
    )


def publish(state: Path) -> None:
    output = state / "DASHBOARD.html"
    while True:
        try:
            content = render(state, served=False)
            if not output.exists() or output.read_text() != content:
                with tempfile.NamedTemporaryFile(mode="w", dir=state, delete=False) as file:
                    file.write(content)
                    temporary = Path(file.name)
                temporary.replace(output)
        except (OSError, ValueError, KeyError) as error:
            print(f"Dashboard snapshot update failed: {error}", flush=True)
        sleep(5)


def handler_for(state: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
                self.send_error(403)
                return
            try:
                if path == "/":
                    content, kind = render(state, served=True).encode(), "text/html; charset=utf-8"
                elif path == "/SHOWCASE.md":
                    content, kind = (state / "SHOWCASE.md").read_bytes(), "text/plain; charset=utf-8"
                elif path.startswith("/agentx/"):
                    content = agentx_dashboard.evidence(state, path).read_bytes()
                    kind = "application/json"
                else:
                    match = re.fullmatch(r"/runs/([0-9]{8}T[0-9]{6,12}Z)/(result\.json|benchmark/results\.json)", path)
                    serving = re.fullmatch(r"/serving/([a-z0-9][a-z0-9-]{0,63})/results\.json", path)
                    portfolio = re.fullmatch(r"/portfolio/([a-z]+)/result\.json", path)
                    filename = path.removeprefix("/data/")
                    if match:
                        source = state / "runs" / match[1] / match[2]
                        evidence_root = state / "runs"
                    elif serving:
                        evidence_root = state / "serving"
                        source = evidence_root / serving[1] / "results.json"
                    elif portfolio and portfolio[1] in campaign_portfolio.TRACKS:
                        evidence_root = state / "portfolio"
                        source = evidence_root / portfolio[1] / "result.json"
                    elif path.startswith("/data/") and filename in WORKSTREAM_EVIDENCE:
                        source = WORKSTREAM_EVIDENCE[filename]
                        evidence_root = RESULTS
                    elif path.startswith("/data/") and filename in BENCHMARK_FILES:
                        source = RESULTS / filename
                        evidence_root = RESULTS
                    else:
                        self.send_error(404)
                        return
                    if not source.resolve().is_relative_to(evidence_root.resolve()):
                        self.send_error(404)
                        return
                    content, kind = source.read_bytes(), "application/json"
            except FileNotFoundError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(content)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--port", type=int, default=8769)
    args = parser.parse_args()
    os.umask(0o077)
    state = args.state.resolve()
    state.mkdir(parents=True, exist_ok=True)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(state)) as server:
        Thread(target=publish, args=(state,), daemon=True).start()
        print(f"Local: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
