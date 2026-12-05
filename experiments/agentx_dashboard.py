"""Render GB300 AgentX status from the paired runner's local receipts."""

import hashlib
import html
import json
import math
from pathlib import Path
import re


JOB_ID = re.compile(r"[0-9]+")
ARMS = ("baseline", "candidate")
METRICS = (
    ("requests", "Measured requests", 0),
    ("total_tokens_per_second_per_gpu", "Total tokens/s/GPU", 2),
    ("output_tokens_per_second_per_gpu", "Output tokens/s/GPU", 2),
    ("ttft_ms_p90", "TTFT p90 (ms)", 2),
    ("full_response_itl_ms_p90", "Full-response ITL p90 (ms)", 2),
)


def load(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected an object in {path.name}")
    return data


def evidence(state: Path, route: str) -> Path:
    match = re.fullmatch(r"/agentx/([0-9]+)/(run|pair-result)\.json", route)
    if not match:
        raise FileNotFoundError(route)
    root = state / "agentx"
    path = root / match[1] / f"{match[2]}.json"
    if not path.resolve().is_relative_to(root.resolve()):
        raise FileNotFoundError(route)
    return path


def comparison(job: Path, run: dict, pair: dict) -> list[tuple[str, str, str, str]]:
    if run["phase"] != "profile" or pair["phase"] != "profile" or pair["pair_valid"] is not True:
        raise ValueError("Both AgentX profiles must pass submission validity")
    hardware = run["hardware"]
    if len(hardware) != 4 or len(set(hardware)) != 4 or any("GB300" not in gpu for gpu in hardware):
        raise ValueError("Expected four distinct GB300 GPUs")
    if str(run["slurm_job"]) != job.name or sorted(run["order"]) != list(ARMS):
        raise ValueError("Job ID or arm order did not match")
    lock_bytes = (job / "input-lock.json").read_bytes()
    if hashlib.sha256(lock_bytes).hexdigest() != run["lock_sha256"]:
        raise ValueError("Input lock did not match the run receipt")
    lock = json.loads(lock_bytes)
    if lock["model"] != run["model"] or lock["source"]["arch"] != "aarch64":
        raise ValueError("Model or build architecture did not match")
    cores = set()
    results = pair["results"]
    for arm in ARMS:
        imports = load(job / f"{arm}-imports.json")
        core = imports["core_sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", core) or core != lock["arms"][arm]["core_sha256"]:
            raise ValueError(f"Imported {arm} runtime did not match the seal")
        cores.add(core)
        if results[arm]["submission_valid"] is not True:
            raise ValueError(f"The {arm} profile is invalid")
    if len(cores) != 2:
        raise ValueError("Baseline and candidate loaded identical runtimes")

    rows = []
    for field, title, digits in METRICS:
        baseline, candidate = (results[arm][field] for arm in ARMS)
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
               for value in (baseline, candidate)):
            raise ValueError(f"Invalid measurement for {title}")
        change = "—" if field == "requests" else f"{(candidate / baseline - 1) * 100:+.2f}%"
        rows.append((title, f"{baseline:,.{digits}f}", f"{candidate:,.{digits}f}", change))
    return rows


def verified_pairs(state: Path):
    root = state / "agentx"
    for job in sorted(root.glob("*"), key=lambda path: int(path.name) if JOB_ID.fullmatch(path.name) else 0, reverse=True):
        if not JOB_ID.fullmatch(job.name):
            continue
        try:
            run = load(evidence(state, f"/agentx/{job.name}/run.json"))
            pair = load(evidence(state, f"/agentx/{job.name}/pair-result.json"))
            rows = comparison(job, run, pair)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            continue
        yield job.name, run, pair, rows


def showcase(state: Path) -> list[str]:
    lines = []
    for job_id, run, _pair, rows in verified_pairs(state):
        lines.extend([
            "", "## GB300 AgentX A/B", "",
            f"Matched four-GPU pair for `{run['model']}`, {run['order'][0]} first. "
            "Both profiles passed AgentX submission validity.", "",
            "| Metric | Baseline | Dyno-Lean | Change |",
            "| --- | ---: | ---: | ---: |",
            *(f"| {title} | {baseline} | {candidate} | {delta} |" for title, baseline, candidate, delta in rows),
            "", f"[Slurm job {job_id} and paired evidence](agentx/{job_id}/pair-result.json)",
        ])
    return lines


def render(state: Path) -> str:
    root = state / "agentx"
    try:
        status = load(root / "status.json")
    except (OSError, ValueError):
        status = {}
    phase = html.escape(str(status.get("state", "Awaiting submission")))
    summary = html.escape(str(status.get("summary", "Waiting for a matched GB300 job and sealed inputs.")))
    job_id = str(status.get("job_id", ""))
    details = ""
    table = ""
    if JOB_ID.fullmatch(job_id):
        job = root / job_id
        details = f'<p class="secondary">Slurm job {job_id}</p>'
        try:
            run = load(evidence(state, f"/agentx/{job_id}/run.json"))
            model = html.escape(run["model"])
            order = " → ".join(html.escape(arm) for arm in run["order"])
            details = (f'<p class="secondary">{model} · Slurm job {job_id} · {order} · '
                       f'<a href="agentx/{job_id}/run.json" target="_blank" rel="noopener">Run receipt</a></p>')
            pair = load(evidence(state, f"/agentx/{job_id}/pair-result.json"))
            details = (f'{details}<p><a href="agentx/{job_id}/pair-result.json" target="_blank" '
                       'rel="noopener">Paired AgentX results</a></p>')
            if run.get("phase") == pair.get("phase") == "smoke" and pair.get("smoke_passed") is True:
                phase = "Smoke passed"
                summary = "Both arms completed the short startup check. A timed profile is pending."
            else:
                rows = comparison(job, run, pair)
                phase = "Valid profile · one pair"
                summary = "Observed changes for this measured pair."
                body = "".join(f'<tr><th scope="row">{title}</th><td data-label="Baseline">{base}</td>'
                               f'<td data-label="Dyno-Lean">{cand}</td><td data-label="Change">{delta}</td></tr>'
                               for title, base, cand, delta in rows)
                table = ('<div class="table-wrap agentx-table"><table><thead><tr><th scope="col">Metric</th>'
                         '<th scope="col">Baseline</th><th scope="col">Dyno-Lean</th><th scope="col">Change</th>'
                         f'</tr></thead><tbody>{body}</tbody></table></div>')
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            phase = "Awaiting valid paired evidence"
            summary = f"The comparison is unavailable. {html.escape(str(error))}"
    for previous, run, _pair, _rows in verified_pairs(state):
        if previous != job_id:
            details += (f'<p><a href="agentx/{previous}/pair-result.json" target="_blank" rel="noopener">'
                        f'Verified comparison {previous}, {html.escape(run["order"][0])} first</a></p>')
    return (f'<div class="activity"><div class="activity-head"><span class="phase">{phase}</span></div>'
            f'<p>{summary}</p>{details}{table}</div>')
