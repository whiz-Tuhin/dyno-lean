"""Read-only evidence adapters for the Sandbox and ARX workstreams."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any


SHOWCASE = Path("submissions-context/tasks/benchmarks/cross-benchmark/dynamo-agent-showcase")
ROOT = Path(__file__).resolve().parents[1]
SANDBOX_REPO = Path("submissions-context/repos/dynamo-sandbox")
ARX_RUN = SANDBOX_REPO / "results/arx/tachyon-firecracker-20261126-1953"
EXPECTED_TESTS = {
    "test_duplicate_local_requests_share_one_verdict",
    "test_evaluator_exception_leaves_the_run_available_for_retry",
    "test_failed_verification_is_preserved_and_changed_inputs_are_refused",
    "test_response_loss_recovers_verdict_without_repeating_evaluator",
}


def _result(status: str, scope: str, summary: str, metrics=None, sources=None, revisions=None):
    return {
        "status": status,
        "scope": scope,
        "summary": summary,
        "metrics": metrics or {},
        "sources": sources or [],
        "revisions": revisions or {},
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_arx_report(output: str) -> tuple[dict[int, dict[str, dict[str, Any]]], dict[int, dict[str, int]]]:
    lines = output.splitlines()
    header_at = next(i for i, line in enumerate(lines) if line.startswith("| Layer | Backend |"))
    headers = [cell.strip() for cell in lines[header_at].strip("|").split("|")]
    column = {name: i for i, name in enumerate(headers)}
    points: dict[int, dict[str, dict[str, Any]]] = {}
    for line in lines[header_at + 1 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != len(headers) or all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells):
            continue
        layer, backend = cells[column["Layer"]], cells[column["Backend"]]
        if layer not in {"dynamo.sandbox", "Shed"} or "ARX, microVM" not in backend:
            continue
        concurrency = int(re.search(r"\(c(\d+)\)", cells[column["Sessions in flight"]]).group(1))
        name = "dynamo_sandbox" if layer == "dynamo.sandbox" else "shed"
        tool_p50, tool_p99 = map(float, cells[column["Tool call p50 / p99 (s)"]].split("/"))
        stretch_p50, stretch_p90 = map(float, cells[column["Stretch p50 / p90"]].split("/"))
        failed, started = map(int, re.search(r"(\d+) of (\d+)", cells[column["Failed sessions"]]).groups())
        points.setdefault(concurrency, {})[name] = {
            "sessions_per_hour": int(cells[column["Completed per hour"]]),
            "tool_p50_p99_ms": [round(tool_p50 * 1000, 1), round(tool_p99 * 1000, 1)],
            "create_p50_ms": round(float(cells[column["Create p50 (s)"]]) * 1000, 1),
            "stretch_p50_p90": [stretch_p50, stretch_p90],
            "failed_sessions": failed,
            "sessions_started": started,
            "tools_ran_percent": round(float(cells[column["Tools ran"]].rstrip("%")), 2),
        }

    differences = {}
    for concurrency, different, total in re.findall(
        r"^- c(\d+), .*?: (\d+) of (\d+) calls differ$", output, re.MULTILINE
    ):
        differences[int(concurrency)] = {"different_calls": int(different), "matched_calls": int(total)}
    return points, differences


def run_sandbox(workspace: Path) -> dict[str, Any]:
    """Run only the named local CPU receipt tests and fingerprint their inputs."""
    root = Path(workspace)
    fixture = root / SHOWCASE
    test_file = fixture / "test_verify_receipt.py"
    evidence_file = fixture / "evidence/verifier-recovery.json"
    input_files = {
        "verify_fixture_sha256": fixture / "verify_fixture.py",
        "verify_receipt_sha256": fixture / "verify_receipt.py",
        "test_verify_receipt_sha256": test_file,
    }
    sources = [
        (SHOWCASE / "test_verify_receipt.py").as_posix(),
        (SHOWCASE / "verify_receipt.py").as_posix(),
        (SHOWCASE / "verify_fixture.py").as_posix(),
        (SHOWCASE / "evidence/verifier-recovery.json").as_posix(),
        "dyno-lean/DynamoVerification/SandboxReceipt.lean",
        "dyno-lean/experiments/sandbox_receipt_capture.py",
    ]
    if any(not path.is_file() for path in input_files.values()):
        return _result("blocked", "CPU fixture", "The local receipt fixture is incomplete.", sources=sources)

    try:
        test = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "-v", "test_verify_receipt"],
            cwd=fixture,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return _result(
            "blocked",
            "CPU fixture",
            "The bounded local receipt test run could not complete.",
            metrics={"timeout_seconds": 45},
            sources=sources,
        )

    output = test.stdout + "\n" + test.stderr
    outcomes = re.findall(
        r"^(test_[A-Za-z0-9_]+) \(test_verify_receipt\.ReceiptTest\.[^)]+\) \.\.\. (ok|FAIL|ERROR|skipped[^\n]*)$",
        output,
        re.MULTILINE,
    )
    observed = {name for name, _ in outcomes}
    skipped = sum(result.startswith("skipped") for _, result in outcomes)
    metrics: dict[str, Any] = {
        "tests_run": sorted(observed),
        "tests_passed": sum(result == "ok" for _, result in outcomes),
        "tests_skipped": skipped,
        "expected_tests": len(EXPECTED_TESTS),
    }
    if test.returncode != 0 or observed != EXPECTED_TESTS or skipped:
        return _result(
            "blocked",
            "CPU fixture",
            "The exact receipt test set did not pass without skips.",
            metrics=metrics,
            sources=sources,
        )

    revisions = {name: _sha256(path) for name, path in input_files.items()}
    if evidence_file.is_file():
        revisions["verifier_recovery_evidence_sha256"] = _sha256(evidence_file)
    captured_starts = None
    try:
        evidence = json.loads(evidence_file.read_text(encoding="utf-8"))
        cases = evidence["cases"]
        expected_starts = {"response_only": 2, "durable_file": 1, "receipt_store": 1}
        expected_verdicts = {"fix": "verified", "unchanged": "failed"}
        by_candidate = {case["candidate"]: case for case in cases}
        if set(by_candidate) == set(expected_verdicts) and all(
            by_candidate[candidate]["verdict"] == verdict
            and by_candidate[candidate]["verifier_starts"] == expected_starts
            for candidate, verdict in expected_verdicts.items()
        ):
            captured_starts = expected_starts
            metrics["captured_verifier_starts_after_response_loss"] = expected_starts
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass

    checker = ROOT / ".lake/build/bin/dyno-lean"
    runner = ROOT / "experiments/sandbox_receipt_capture.py"
    try:
        capture = subprocess.check_output(
            [sys.executable, "-B", str(runner), str(checker), str(fixture)], text=True, timeout=45,
        )
        with TemporaryDirectory(prefix="dyno-lean-sandbox-portfolio-") as directory:
            path = Path(directory) / "capture.json"
            path.write_text(capture, encoding="utf-8")
            checked = subprocess.run([checker, "check-sandbox-receipt", path], capture_output=True,
                                     text=True, timeout=15)
        verdict = json.loads(checked.stdout)
        proof = {"capture": json.loads(capture), "verdict": verdict, "checkerSha256": _sha256(checker)}
    except (OSError, subprocess.SubprocessError, ValueError):
        return _result("blocked", "CPU fixture", "The generated sandbox receipt replay could not complete.",
                       metrics=metrics, sources=sources, revisions=revisions)
    if checked.returncode or verdict.get("status") != "accepted":
        return {**_result("blocked", "CPU fixture", "Lean rejected the generated sandbox receipt replay.",
                          metrics=metrics, sources=sources, revisions=revisions), "proof": proof}

    metrics["receipt_retry_reuses_committed_verdict"] = True
    metrics["production_integration_measured"] = False
    metrics["lean_receipt_replay"] = verdict["details"]
    summary = (f"Four local tests passed. Lean matched {verdict['details']['operations']} receipt operations, "
               "including reply loss after commit and retry with changed inputs.")
    if captured_starts:
        summary += (
            f" The captured comparison reports {captured_starts['response_only']} verifier starts "
            f"for response-only retry and {captured_starts['receipt_store']} for the receipt store."
        )
    return {**_result(
        "completed",
        "CPU fixture",
        summary,
        metrics=metrics,
        sources=sources,
        revisions=revisions,
    ), "proof": proof}


def run_arx(workspace: Path) -> dict[str, Any]:
    """Summarize archived ARX receipts; never launch an ARX runtime or benchmark."""
    root = Path(workspace)
    repo = root / SANDBOX_REPO
    run_dir = root / ARX_RUN
    script = repo / "scripts/arx_report.py"
    probe = run_dir / "probe.txt"
    sources = [
        (SANDBOX_REPO / "scripts/arx_report.py").as_posix(),
        (ARX_RUN / "report.md").as_posix(),
        (ARX_RUN / "sessions.json").as_posix(),
        (ARX_RUN / "probe.txt").as_posix(),
        (SANDBOX_REPO / "results/arx/README.md").as_posix(),
    ]
    if not script.is_file() or not probe.is_file() or not (run_dir / "sessions.json").is_file():
        return _result(
            "blocked", "Archived runtime receipts", "The archived ARX receipt is incomplete.", sources=sources
        )

    try:
        report = subprocess.run(
            [sys.executable, "-B", str(script), str(run_dir)],
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return _result(
            "blocked",
            "Archived runtime receipts",
            "The bounded read-only ARX report could not complete.",
            metrics={"timeout_seconds": 90},
            sources=sources,
        )
    if report.returncode:
        return _result(
            "blocked",
            "Archived runtime receipts",
            "The archived ARX report failed to parse.",
            sources=sources,
        )

    try:
        points, differences = _parse_arx_report(report.stdout)
    except (StopIteration, ValueError, KeyError, AttributeError):
        return _result(
            "blocked",
            "Archived runtime receipts",
            "The archived ARX report did not contain the expected summary table.",
            sources=sources,
        )
    if (
        set(points) != {4, 8, 16}
        or any(set(layers) != {"dynamo_sandbox", "shed"} for layers in points.values())
        or set(differences) != {4, 8, 16}
    ):
        return _result(
            "blocked",
            "Archived runtime receipts",
            "The archived ARX report lacks a matched c4/c8/c16 comparison.",
            sources=sources,
        )

    summary_points = []
    for concurrency in (4, 8, 16):
        summary_points.append(
            {
                "concurrency": concurrency,
                "layers": points[concurrency],
                "matched_call_outcome_differences": differences.get(concurrency, {}),
            }
        )
    probe_text = probe.read_text(encoding="utf-8")
    revisions = {}
    for label, pattern in {
        "arx_runtime": r"^ARX ([0-9a-f]{7,40})\b",
        "dynamo_sandbox_archive": r"^dynamo-sandbox ([0-9a-f]{7,40})\b",
        "aiperf": r"^AIPerf ([0-9a-f]{7,40})\b",
    }.items():
        match = re.search(pattern, probe_text, re.MULTILINE)
        if match:
            revisions[label] = match.group(1)

    metrics = {
        "points": summary_points,
        "failed_sessions_total": sum(
            row["failed_sessions"] for point in points.values() for row in point.values()
        ),
        "helper_load_sweep_measured": False,
        "fresh_runtime_execution": False,
    }
    failed_total = metrics["failed_sessions_total"]
    differing = ", ".join(
        f"{differences[c]['different_calls']} at c{c}" for c in (4, 8, 16)
    )
    sandbox_p50 = [points[c]["dynamo_sandbox"]["tool_p50_p99_ms"][0] for c in (4, 8, 16)]
    shed_p50 = [points[c]["shed"]["tool_p50_p99_ms"][0] for c in (4, 8, 16)]
    fmt_range = lambda values: str(int(min(values))) if min(values) == max(values) else f"{int(min(values))}–{int(max(values))}"
    summary = (
        f"The archived Firecracker run used a mock model and had {failed_total} failed sessions. "
        f"The layers differed in matched call outcomes ({differing}); Dynamo Sandbox p50 tool latency "
        f"was {fmt_range(sandbox_p50)} ms versus {fmt_range(shed_p50)} ms for Shed. The helper-enabled "
        "load sweep was not measured, so this receipt does not establish performance for the current stack."
    )
    return _result(
        "completed",
        "Archived runtime receipts",
        summary,
        metrics=metrics,
        sources=sources,
        revisions=revisions,
    )
