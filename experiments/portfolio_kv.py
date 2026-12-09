"""Bounded local CPU evidence for KVCR and Atrium portfolio lanes."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

from . import (archive_kvcr_g2_demand, archive_kvcr_sglang_g3, generated_kvcr_journal, kvcr_active_wake_native, kvcr_g2_single_slot,
               kvcr_g3_posix_coalesce,
               kvcr_serving_pressure, kvcr_vllm_deposit_pressure)
from .collect_kvcr_engine_calibration import check_archive as check_native_engine_calibration
from .collect_kvcr_rubin_staged import verify_archive as verify_staged_gpu_archive
from .collect_kvcr_sglang_graph import verify_archive as verify_sglang_graph_archive
from .collect_kvcr_g3_returning import verify_archive as verify_g3_returning_archive
from .collect_kvcr_g3_loaded import verify_archive as verify_g3_loaded_archive


def _result(status: str, scope: str, summary: str, metrics: dict, sources: list[str], revisions: dict):
    return {
        "status": status,
        "scope": scope,
        "summary": summary,
        "metrics": metrics,
        "sources": sources,
        "revisions": revisions,
    }


def _revision(repo: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _project_root(workspace: Path) -> Path:
    """The portfolio controller passes the Inference workspace; direct callers may pass dyno-lean."""
    workspace = Path(workspace).resolve()
    if (workspace / "vendor/dynamo").is_dir():
        return workspace
    return workspace / "dyno-lean"


def _kvcr_journal_check(root: Path) -> dict:
    paths = (generated_kvcr_journal.DEFAULT_KVCR_SOURCE, generated_kvcr_journal.DEFAULT_KVCR_PYTHON,
             generated_kvcr_journal.DEFAULT_LEAN)
    if not all(path.exists() for path in paths):
        return {"status": "unavailable", "reason": "Pinned KVCR checkout, dependencies, or Lean binary missing"}
    with tempfile.TemporaryDirectory(prefix="dyno-lean-portfolio-kvcr-") as directory:
        output = Path(directory) / "replay"
        command = [sys.executable, "-B", "-m", "experiments.generated_kvcr_journal", "--output", str(output)]
        try:
            trial = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=130)
            receipt = json.loads((output / "receipt.json").read_text())
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            return {"status": "failed", "reason": str(error)}
        return {"status": "completed" if trial.returncode == 0 else "failed", "receipt": receipt}


def _kvcr_peer_claims_check(root: Path) -> dict:
    build = root / ".lake"
    stock = build / "kvcr-lean-campaign"
    python = build / "kvcr-venv/bin/python"
    lean = build / "build/bin/dyno-lean"
    candidate = build / "kvcr-peer-single-piece"
    if not all(path.exists() for path in (stock, candidate, python, lean)):
        return {"status": "unavailable", "reason": "KVCR stock or candidate checkout, dependencies, or Lean missing"}
    with tempfile.TemporaryDirectory(prefix="dyno-lean-portfolio-peer-claims-") as directory:
        output = Path(directory) / "claims.json"
        try:
            subprocess.run([str(python), "-B", "experiments/kvcr_peer_partial_claims.py", str(stock), str(output),
                            "--candidate", str(candidate)], cwd=root, capture_output=True, check=True, timeout=65)
            trial = subprocess.run([str(lean), "check-kvcr-peer-partial-claims", str(output)],
                                   capture_output=True, timeout=10)
            verdict = json.loads(trial.stdout)
            receipt = json.loads(output.read_bytes())
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            return {"status": "failed", "reason": type(error).__name__}
        return {"status": "completed" if trial.returncode == 0 and verdict.get("status") == "accepted" else "failed",
                "verdict": verdict, "receipt": receipt}


def _kvcr_nvme_depth_check(root: Path, stem="kvcr-g3-nvme-depth", kind="kvcr-g3-nvme-concurrency") -> dict:
    lean = root / ".lake/build/bin/dyno-lean"
    if not lean.is_file():
        return {"status": "unavailable", "reason": "Lean checker is missing"}
    results = root / "experiments/results"
    try:
        summary = json.loads((results / f"{stem}.json").read_bytes())
        if summary.get("kind") != kind or not summary.get("verified"):
            raise ValueError("Unqualified NVMe summary")
        archive = (results / f"{stem}-ledgers.jsonl.gz").read_bytes()
        if hashlib.sha256(archive).hexdigest() != summary["rawLedgerSha256"]:
            raise ValueError("NVMe archive digest changed")
        lines = gzip.decompress(archive).splitlines()
        crossovers = summary["crossovers"]
        if not lines or len(lines) != len(crossovers):
            raise ValueError("NVMe archive and summary disagree on count")
        deliveries = physical_bytes = 0
        with tempfile.TemporaryDirectory(prefix="dyno-lean-portfolio-nvme-") as directory:
            output = Path(directory) / "depth.json"
            for number, (line, crossover) in enumerate(zip(lines, crossovers, strict=True), start=1):
                if crossover["ledgerLine"] != number or hashlib.sha256(line).hexdigest() != crossover["ledgerSha256"]:
                    raise ValueError("NVMe ledger digest or position changed")
                if "summary" in crossover and json.loads(line)["summary"] != crossover["summary"]:
                    raise ValueError("Published NVMe timing differs from the sealed ledger")
                output.write_bytes(line)
                trial = subprocess.run([str(lean), "check-kvcr-nvme-depth", str(output)],
                                       capture_output=True, check=True, timeout=10)
                verdict = json.loads(trial.stdout)
                if verdict.get("status") != "accepted" or verdict != crossover["leanVerdict"]:
                    raise ValueError("Lean NVMe verdict changed")
                deliveries += verdict["details"]["deliveries"]
                physical_bytes += verdict["details"]["physicalReadBytes"]
        if (deliveries, physical_bytes) != (summary["verifiedDeliveries"], summary["physicalReadBytes"]):
            raise ValueError("NVMe verified totals changed")
    except (OSError, EOFError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "completed", "crossovers": len(crossovers), "verifiedDeliveries": deliveries,
            "physicalReadBytes": physical_bytes}


def _kvcr_g3_query_check(root: Path, stem="kvcr-g3-query-admission") -> dict:
    lean = root / ".lake/build/bin/dyno-lean"
    if not lean.is_file():
        return {"status": "unavailable", "reason": "Lean checker is missing"}
    path = root / "experiments/results" / f"{stem}.json"
    try:
        recorded = json.loads(path.read_bytes())["leanVerdict"]
        verdict = json.loads(subprocess.check_output(
            [lean, f"check-{stem}", path], timeout=10))
        if verdict != recorded or verdict["status"] != "accepted":
            raise ValueError(f"Archived {stem} verdict changed")
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "completed", **verdict["details"]}


def _kvcr_posix_coalesce_check(root: Path) -> dict:
    if not kvcr_g3_posix_coalesce.DEFAULT_LEAN.is_file():
        return {"status": "unavailable", "reason": "Lean checker is missing"}
    results = root / "experiments/results"
    verified = {}
    try:
        for run in ("experimental", "one-file", "mixed"):
            stem = f"kvcr-g3-posix-coalesce-{run}"
            receipt = kvcr_g3_posix_coalesce.verify_archive(results / f"{stem}.json", results / f"{stem}-raw.json.gz")
            verified[run] = receipt["leanVerdict"]["details"]
    except (OSError, EOFError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "completed", "runs": verified}


def _kvcr_g3_loaded_check(root: Path, stem="kvcr-g3-loaded-272112") -> dict:
    if not (root / ".lake/build/bin/dyno-lean").is_file():
        return {"status": "unavailable", "reason": "Lean checker is missing"}
    results = root / "experiments/results"
    try:
        runtime = json.loads((results / "kvcr-serving-arm64-preflight-268790.json").read_bytes())
        receipt = json.loads((results / f"{stem}.json").read_bytes())
        verified = verify_g3_loaded_archive(results / f"{stem}-raw.tar.gz", receipt, runtime)
    except (OSError, EOFError, KeyError, TypeError, ValueError, tarfile.TarError, subprocess.SubprocessError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "completed", "qualification": verified["status"], "verdict": verified["leanVerdict"]}


def _kvcr_guard_wake_check(root: Path) -> dict:
    lean = root / ".lake/build/bin/dyno-lean"
    python = root / ".lake/kvcr-venv/bin/python"
    source = root / ".lake/kvcr-lean-campaign"
    if not all(path.exists() for path in (lean, python, source)):
        return {"status": "unavailable", "reason": "Pinned KVCR source, dependencies, or Lean checker missing"}
    try:
        with tempfile.TemporaryDirectory(prefix="dyno-lean-portfolio-kvcr-wake-") as directory:
            trial = subprocess.run([str(python), "-B", "-m", "experiments.generated_kvcr_guard_wake",
                                    "--kvcr-source", str(source), "--lean", str(lean),
                                    "--output", str(Path(directory) / "wake.json")], cwd=root,
                                   capture_output=True, text=True, timeout=45, check=True)
            verdict = json.loads(trial.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {"status": "failed", "reason": type(error).__name__}
    return {"status": "completed" if verdict.get("status") == "accepted" else "failed", "verdict": verdict}


def _kvcr_active_wake_check(root: Path) -> dict:
    lean = root / ".lake/build/bin/dyno-lean"
    receipts = root / "experiments/results"
    if not lean.is_file():
        return {"status": "unavailable", "reason": "Lean checker is missing"}
    try:
        path = receipts / "kvcr-active-wake-replay.json"
        replay = json.loads(path.read_bytes())
        result = subprocess.run([str(lean), "check-kvcr-active-wake", str(path)],
                                capture_output=True, check=True, timeout=10)
        verdict = json.loads(result.stdout)
        if verdict["status"] != "accepted" or verdict != replay["leanVerdict"]:
            raise ValueError("Lean rejected the active-wait source replay")
        archive = receipts / "kvcr-active-wake-native.json.gz"
        timing = kvcr_active_wake_native.check_archive(archive)
        if (timing != replay["timing"] or hashlib.sha256(archive.read_bytes()).hexdigest() != replay["timingArchiveSha256"]
                or any({key: replay["sources"][name][key] for key in source} != source
                       for name, source in timing["sources"].items())):
            raise ValueError("The timing archive and Lean replay use different traces or sources")
    except (OSError, KeyError, ValueError, ZeroDivisionError, subprocess.SubprocessError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "completed", "verdict": verdict, **timing}


def _kvcr_sglang_g3_check(root: Path) -> dict:
    lean = root / ".lake/build/bin/dyno-lean"
    receipts = root / "experiments/results"
    if not lean.is_file():
        return {"status": "unavailable", "reason": "Lean checker is missing"}
    try:
        report = archive_kvcr_sglang_g3.check_archive(receipts / "kvcr-sglang-g3-reachability.json",
                                                     receipts / "kvcr-sglang-g3-depth-ledgers.jsonl.gz", lean)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "completed", "verifiedDeliveries": report["verifiedDeliveries"],
            "linkerVerdict": report["leanVerdict"]}


def _kvcr_rubin_staging_check(root: Path) -> dict:
    if not (root / ".lake/build/bin/dyno-lean").is_file():
        return {"status": "unavailable", "reason": "Lean checker is missing"}
    results = root / "experiments/results"
    checked = {}
    try:
        runtime = json.loads((results / "kvcr-serving-arm64-preflight-268790.json").read_bytes())
        for stem in ("kvcr-rubin-g3-staged-271133", "kvcr-rubin-g3-batched-271291", "kvcr-rubin-g3-batched-271359"):
            receipt = json.loads((results / f"{stem}.json").read_bytes())
            compressed = (results / f"{stem}-raw.tar.gz").read_bytes()
            checked[receipt["jobId"]] = verify_staged_gpu_archive(receipt, compressed, runtime)
        graph = json.loads((results / "kvcr-sglang-graph-g3-271461.json").read_bytes())
        checked[graph["jobId"]] = verify_sglang_graph_archive(results / "kvcr-sglang-graph-g3-271461-raw.tar.gz", graph, runtime)
        serving = json.loads((results / "kvcr-g3-returning-turn-271604.json").read_bytes())
        checked[serving["jobId"]] = verify_g3_returning_archive(results / "kvcr-g3-returning-turn-271604-raw.tar.gz", serving, runtime)
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, subprocess.SubprocessError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "completed", "checkedJobs": checked}


def _kvcr_g2_check(root: Path) -> dict:
    lean = root / ".lake/build/bin/dyno-lean"
    if not lean.is_file():
        return {"status": "unavailable", "reason": "Lean checker is missing"}
    results = root / "experiments/results"
    try:
        receipt = json.loads((results / "kvcr-g2-single-slot.json").read_bytes())
        archive = (results / "kvcr-g2-single-slot-raw.json.gz").read_bytes()
        if receipt["kind"] != "kvcr-g2-single-slot" or hashlib.sha256(archive).hexdigest() != receipt["rawSha256"]:
            raise ValueError("KVCR G2 receipt kind or archive digest changed")
        raw = json.loads(gzip.decompress(archive))
        counts = {}
        with tempfile.TemporaryDirectory(prefix="dyno-lean-portfolio-g2-") as directory:
            replay = Path(directory) / "replay.json"
            for name, run in raw.items():
                crossover = receipt["crossovers"][name]
                if run["sources"] != receipt["sources"] or run["cpus"] != crossover["cpus"]:
                    raise ValueError("KVCR G2 source or CPU pin changed")
                if any(len(pairs) != crossover["pairsPerGroup"] for pairs in run["runs"].values()):
                    raise ValueError("KVCR G2 pair count changed")
                summary = {
                    kind: kvcr_g2_single_slot.summarize(pairs, run["allocationCallsPerSample"], run["keysPerBatch"])
                    for kind, pairs in run["runs"].items()
                }
                if summary != crossover["summary"]:
                    raise ValueError("KVCR G2 summaries disagree with raw timings")
                replay.write_text(json.dumps(run["replay"]))
                trial = subprocess.run([str(lean), "check-kvcr-g2-allocation", str(replay)],
                                       capture_output=True, check=True, timeout=10)
                verdict = json.loads(trial.stdout)
                if verdict["status"] != "accepted" or verdict != receipt["leanVerdict"]:
                    raise ValueError("KVCR G2 Lean replay changed")
                counts[name] = verdict["details"]["casesPerArm"]
        if set(counts) != set(receipt["crossovers"]) or set(counts) != {"primary", "repeat"}:
            raise ValueError("KVCR G2 crossover missing")
    except (OSError, EOFError, KeyError, TypeError, ValueError, ZeroDivisionError, subprocess.SubprocessError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "completed", "casesPerArm": counts}


def _kvcr_vllm_pressure_check(root: Path) -> dict:
    lean = root / ".lake/build/bin/dyno-lean"
    if not lean.is_file():
        return {"status": "unavailable", "reason": "Lean checker is missing"}
    results = root / "experiments/results"
    try:
        receipt = json.loads((results / "kvcr-vllm-deposit-pressure.json").read_bytes())
        archive = (results / "kvcr-vllm-deposit-pressure-raw.json.gz").read_bytes()
        if (receipt["kind"] != "kvcr-vllm-deposit-pressure" or hashlib.sha256(archive).hexdigest() != receipt["rawSha256"]
                or receipt["adapter"]["sha256"] != kvcr_vllm_deposit_pressure.VLLM_SHA256):
            raise ValueError("KVCR vLLM pressure archive changed")
        raw = json.loads(gzip.decompress(archive))
        if set(raw["pressure"]) != {"primary", "repeat"}:
            raise ValueError("KVCR vLLM pressure crossover missing")
        allocations = evictions = 0
        with tempfile.TemporaryDirectory(prefix="dyno-lean-portfolio-vllm-pressure-") as directory:
            replay = Path(directory) / "pressure.json"
            for name, trial in raw["pressure"].items():
                if trial["sources"] != receipt["sources"] or trial["adapter"] != receipt["adapter"]:
                    raise ValueError("KVCR vLLM comparison did not use the sealed source")
                crossover = receipt["crossovers"][name]
                if (trial["cpus"] != crossover["cpus"] or set(trial["witnesses"]) != {"stock", "candidate"}
                        or any(len(pairs) != crossover["pairsPerGroup"] for pairs in trial["runs"].values())):
                    raise ValueError("KVCR vLLM topology, arm or pair count changed")
                summaries = {k: kvcr_vllm_deposit_pressure.summarize(v, trial["keysPerBatch"])
                             for k, v in trial["runs"].items()}
                if summaries != crossover["summary"]:
                    raise ValueError("KVCR vLLM summaries disagree with raw timings")
                for witness in trial["witnesses"].values():
                    replay.write_text(json.dumps(witness["observations"]))
                    checked = subprocess.run([str(lean), "check-kvcr-vllm-pressure", str(replay)],
                                             capture_output=True, check=True, timeout=10)
                    verdict = json.loads(checked.stdout)
                    if verdict["status"] != "accepted" or verdict != witness["leanVerdict"]:
                        raise ValueError("KVCR vLLM pressure verdict changed")
                    allocations += verdict["details"]["checkedAllocations"]
                    evictions += verdict["details"]["checkedEvictions"]
        if (allocations, evictions) != (receipt["checkedAllocations"], receipt["checkedEvictions"]):
            raise ValueError("KVCR vLLM pressure witness totals changed")
    except (OSError, EOFError, KeyError, TypeError, ValueError, ZeroDivisionError, subprocess.SubprocessError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "completed", "checkedAllocations": allocations, "checkedEvictions": evictions}


def _kvcr_eviction_claim_check(root: Path) -> dict:
    lean = root / ".lake/build/bin/dyno-lean"
    if not lean.is_file():
        return {"status": "unavailable", "reason": "Lean checker is missing"}
    results = root / "experiments/results"
    try:
        receipt = json.loads((results / "kvcr-eviction-claim.json").read_bytes())
        archive = (results / "kvcr-eviction-claim-raw-timings.json.gz").read_bytes()
        if receipt["kind"] != "kvcr-eviction-claim" or hashlib.sha256(archive).hexdigest() != receipt["rawTimingSha256"]:
            raise ValueError("KVCR eviction claim receipt or timing archive changed")
        timings = json.loads(gzip.decompress(archive))
        for lane in ("candidateTiming", "refreshScreen", "costFollowup"):
            for name in ("primary", "repeat"):
                trial = timings[lane][name]
                crossover = receipt[lane]["crossovers"][name]
                measured = {kind: kvcr_vllm_deposit_pressure.summarize(pairs, trial["keysPerBatch"])
                            for kind, pairs in trial["runs"].items()}
                if (trial["sources"] != receipt[lane]["sources"] or trial["cpus"] != crossover["cpus"]
                        or measured != crossover["summary"]):
                    raise ValueError("KVCR eviction timings disagree with raw comparison")
        with tempfile.TemporaryDirectory(prefix="dyno-lean-portfolio-eviction-claim-") as directory:
            witness = Path(directory) / "claim.json"
            followup = receipt["costFollowup"]
            replays = (
                ("stock", receipt["observations"]["stock"], receipt["leanVerdicts"]["stock"], 1),
                ("candidate", receipt["observations"]["candidate"], receipt["leanVerdicts"]["candidate"], 0),
                ("cost follow-up", followup["nativeClaimWitness"], followup["leanClaimVerdict"], 0),
            )
            for arm, observations, expected, code in replays:
                witness.write_text(json.dumps(observations))
                result = subprocess.run([str(lean), "check-kvcr-eviction-claim", str(witness)],
                                        capture_output=True, check=False, timeout=10)
                verdict = json.loads(result.stdout)
                if result.returncode != code or verdict != expected:
                    raise ValueError(f"KVCR eviction claim verdict changed for {arm}")
        stock_violations = len(receipt["leanVerdicts"]["stock"]["details"]["claimedBytesChanged"])
        candidate_cases = receipt["leanVerdicts"]["candidate"]["details"]["cases"]
    except (OSError, EOFError, KeyError, TypeError, ValueError, ZeroDivisionError, subprocess.SubprocessError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "completed", "stockClaimByteViolations": stock_violations, "checkedCandidateCases": candidate_cases}


def _kvcr_tier_metadata_check(root: Path) -> dict:
    lean = root / ".lake/build/bin/dyno-lean"
    if not lean.is_file():
        return {"status": "unavailable", "reason": "Lean checker is missing"}
    results = root / "experiments/results"
    try:
        receipt = json.loads((results / "kvcr-tier-metadata.json").read_bytes())
        archive = (results / "kvcr-tier-metadata-raw.json.gz").read_bytes()
        if receipt["kind"] != "kvcr-tier-metadata" or hashlib.sha256(archive).hexdigest() != receipt["rawSha256"]:
            raise ValueError("KVCR tier metadata receipt or archive changed")
        timing = json.loads(gzip.decompress(archive))
        checked_states = 0
        with tempfile.TemporaryDirectory(prefix="dyno-lean-portfolio-kvcr-metadata-") as directory:
            witness = Path(directory) / "states.json"
            for name in ("stock", "candidate"):
                arm = receipt["metadata"][name]
                witness.write_text(json.dumps(arm["states"]))
                result = subprocess.run([str(lean), "check-kvcr-tier-metadata", str(witness)],
                                        capture_output=True, check=True, timeout=10)
                verdict = json.loads(result.stdout)
                if verdict["status"] != "accepted" or verdict != arm["leanVerdict"]:
                    raise ValueError("KVCR policy metadata verdict changed")
                checked_states += verdict["details"]["states"]
            witness.write_text(json.dumps(receipt["claimWitness"]["observations"]["candidate"]))
            result = subprocess.run([str(lean), "check-kvcr-eviction-claim", str(witness)],
                                    capture_output=True, check=True, timeout=10)
            verdict = json.loads(result.stdout)
            if verdict["status"] != "accepted" or verdict != receipt["claimWitness"]["leanVerdicts"]["candidate"]:
                raise ValueError("KVCR metadata change broke an eviction claim schedule")
        for baseline in ("parent", "stock"):
            for name in ("primary", "repeat"):
                trial = timing[baseline][name]
                crossover = receipt["crossovers"][baseline][name]
                summary = {key: kvcr_vllm_deposit_pressure.summarize(pairs, trial["keysPerBatch"])
                           for key, pairs in trial["runs"].items()}
                if (trial["sources"] != crossover["sources"] or trial["cpus"] != crossover["cpus"]
                        or trial["adapter"]["sha256"] != kvcr_vllm_deposit_pressure.VLLM_SHA256
                        or trial["sources"]["candidate"] != receipt["metadata"]["candidate"]["source"]
                        or trial["sources"]["candidate"]["revision"] != receipt["claimWitness"]["sources"]["candidate"]["revision"]
                        or summary != crossover["summary"]):
                    raise ValueError("KVCR metadata timing or source readback changed")
    except (OSError, EOFError, KeyError, TypeError, ValueError, ZeroDivisionError, subprocess.SubprocessError) as error:
        return {"status": "failed", "reason": str(error)}
    return {"status": "completed", "checkedMetadataStates": checked_states,
            "checkedClaimCases": verdict["details"]["cases"]}


def run_kvcr(workspace: Path) -> dict[str, Any]:
    """Run Mocker KVCR ownership replays and the native journal witness when available."""
    root = _project_root(workspace)
    dynamo = root / "vendor/dynamo"
    offline = dynamo / "lib/mocker/src/replay/offline/entrypoints.rs"
    router = dynamo / "lib/mocker/src/replay/offline/extensions/kv_router/mod.rs"
    replay = dynamo / "lib/mocker/src/replay/entrypoints.rs"
    source_paths = [offline, router, replay]
    sources = [str(path) for path in source_paths]
    revisions = {"dynamo": _revision(dynamo)} if dynamo.is_dir() else {}
    if not dynamo.is_dir() or any(not path.is_file() for path in source_paths):
        return _result(
            "blocked",
            "CPU replay tests",
            "The local Dynamo Mocker source needed for the KVCR replays is unavailable.",
            {"blocker": "missing local Dynamo Mocker source"},
            sources,
            revisions,
        )

    offline_text, router_text, replay_text = (path.read_text() for path in source_paths)
    guard_present = (
        "fn validate_agentic_host_offload(" in offline_text
        and "agentic host offload requires one aggregated worker" in offline_text
        and "fn native_execution_entrypoints_apply_the_agentic_g2_guard()" in offline_text
    )
    replay_cases_present = (
        "fn cache_owners_are_the_kv_fetch_sources_of_their_ranks()" in router_text
        and "fn kvcr_disk_residency_routes_repeat_to_the_owning_worker()" in replay_text
    )
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")
    if not Path(cargo).is_file():
        return _result(
            "blocked",
            "Source audit",
            "The KVCR replay cases and AgentX G2 guard are present, but Cargo is unavailable.",
            {
                "kvcr_replay_cases_present": replay_cases_present,
                "agentic_g2_guard_present": guard_present,
                "blocker": "Cargo executable not found",
            },
            sources,
            revisions,
        )

    checks = (
        ("kvcr_router", "kvcr"),
        ("owner_lifecycle", "cache_owners_are_the_kv_fetch_sources_of_their_ranks"),
        ("agentic_g2_guard", "native_execution_entrypoints_apply_the_agentic_g2_guard"),
    )
    passed: dict[str, int | None] = {}
    failures: list[str] = []
    for name, filter_text in checks:
        try:
            run = subprocess.run(
                [cargo, "test", "--offline", "--locked", "-p", "dynamo-mocker", "--lib", filter_text, "--", "--nocapture"],
                cwd=dynamo,
                capture_output=True,
                text=True,
                timeout=80,
                check=False,
            )
        except subprocess.TimeoutExpired:
            passed[name] = None
            failures.append(f"{name} timed out at 80 seconds")
            continue
        except OSError as error:
            passed[name] = None
            failures.append(f"{name} could not start ({type(error).__name__})")
            continue

        match = re.search(r"test result: ok\. (\d+) passed;", run.stdout + run.stderr)
        count = int(match.group(1)) if match and run.returncode == 0 else None
        passed[name] = count
        expected = 2 if name == "kvcr_router" else 1
        if count != expected:
            failures.append(f"{name} expected {expected} passing tests, got {count}")

    kvcr_ok = passed.get("kvcr_router") == 2
    owner_ok = passed.get("owner_lifecycle") == 1
    guard_ok = passed.get("agentic_g2_guard") == 1
    journal = _kvcr_journal_check(root)
    if journal["status"] == "failed":
        failures.append("Native KVCR journal witness failed")
    peer_claims = _kvcr_peer_claims_check(root)
    if peer_claims["status"] == "failed":
        failures.append("Native KVCR peer claims witness failed")
    nvme = _kvcr_nvme_depth_check(root)
    if nvme["status"] == "failed":
        failures.append("Archived KVCR NVMe depth crossover check failed")
    batched_nvme = _kvcr_nvme_depth_check(root, "kvcr-g3-batched-nvme", "kvcr-g3-batched-nvme")
    if batched_nvme["status"] == "failed":
        failures.append("Archived KVCR multi-piece NVMe crossover check failed")
    query_admission = _kvcr_g3_query_check(root)
    if query_admission["status"] == "failed":
        failures.append("Archived KVCR disk bypass query check failed")
    vllm_read_policy = _kvcr_g3_query_check(root, "kvcr-vllm-g3-read-policy")
    if vllm_read_policy["status"] == "failed":
        failures.append("Archived vLLM KVCR disk exclusion check failed")
    hicache = _kvcr_g3_query_check(root, "kvcr-hicache-g3-checkpoints")
    if hicache["status"] == "failed":
        failures.append("Archived SGLang HiCache disk checkpoint check failed")
    coalesce = _kvcr_posix_coalesce_check(root)
    if coalesce["status"] == "failed":
        failures.append("Archived KVCR POSIX coalescing crossover check failed")
    loaded_g3 = _kvcr_g3_loaded_check(root)
    if loaded_g3["status"] == "failed":
        failures.append("Archived KVCR loaded disk comparison check failed")
    loaded_invariant = _kvcr_g3_loaded_check(root, "kvcr-g3-loaded-batch-invariant-272277")
    if loaded_invariant["status"] == "failed":
        failures.append("Archived batch-invariant KVCR comparison check failed")
    holdout_rates = {32: "272429", 192: "272431"}
    loaded_holdouts = {
        rate: _kvcr_g3_loaded_check(root, f"kvcr-g3-loaded-batch-invariant-{rate}-{job}")
        for rate, job in holdout_rates.items()
    }
    if any(result["status"] == "failed" for result in loaded_holdouts.values()):
        failures.append("An archived fixed-load KVCR holdout check failed")
    sglang_g3 = _kvcr_sglang_g3_check(root)
    if sglang_g3["status"] == "failed":
        failures.append("SGLang G3 reachability or 64-delivery crossover check failed")
    rubin_staging = _kvcr_rubin_staging_check(root)
    if rubin_staging["status"] == "failed":
        failures.append("Archived Rubin GPU staging crossover check failed")
    wake = _kvcr_guard_wake_check(root)
    if wake["status"] == "failed":
        failures.append("Native KVCR Guard wake witness failed")
    active_wake = _kvcr_active_wake_check(root)
    if active_wake["status"] == "failed":
        failures.append("Native KVCR active-wait replay or timing archive failed")
    g2_allocation = _kvcr_g2_check(root)
    if g2_allocation["status"] == "failed":
        failures.append("Archived KVCR G2 allocation comparison failed")
    vllm_pressure = _kvcr_vllm_pressure_check(root)
    if vllm_pressure["status"] == "failed":
        failures.append("Archived KVCR vLLM pressure comparison failed")
    eviction_claim = _kvcr_eviction_claim_check(root)
    if eviction_claim["status"] == "failed":
        failures.append("Archived KVCR eviction claim witness failed")
    tier_metadata = _kvcr_tier_metadata_check(root)
    if tier_metadata["status"] == "failed":
        failures.append("Archived KVCR tier metadata comparison failed")
    g2_demand = {"status": "unavailable", "reason": "Lean checker is missing"}
    mixed_pressure = g2_demand.copy()
    serving_pressure = g2_demand.copy()
    native_engine_pressure = g2_demand.copy()
    if (root / ".lake/build/bin/dyno-lean").is_file():
        try:
            receipt = archive_kvcr_g2_demand.check_archive(root)
            g2_demand = {"status": "completed", **{key: receipt[key] for key in
                         ("checkedAllocations", "checkedEvictions", "claimCases")}}
        except (OSError, EOFError, KeyError, TypeError, ValueError, ZeroDivisionError, subprocess.SubprocessError) as error:
            g2_demand = {"status": "failed", "reason": str(error)}
            failures.append("Archived KVCR G2 allocation and claim comparison failed")
        try:
            receipt = archive_kvcr_g2_demand.check_group_archive(root)
            mixed_pressure = {"status": "completed", **{key: receipt[key] for key in
                               ("checkedAllocations", "checkedEvictions", "verifiedKeys", "verifiedBytes")}}
        except (OSError, EOFError, KeyError, TypeError, ValueError, ZeroDivisionError, subprocess.SubprocessError) as error:
            mixed_pressure = {"status": "failed", "reason": str(error)}
            failures.append("Archived KVCR G2 mixed pressure comparison failed")
        try:
            calibration = kvcr_serving_pressure.check_archive(root)
            serving_pressure = {"status": "completed", "profiles": calibration["profiles"],
                                "negativeControls": calibration["negativeControls"]}
        except (OSError, EOFError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as error:
            serving_pressure = {"status": "failed", "reason": str(error)}
            failures.append("Archived KVCR serving pressure calibration failed")
        try:
            calibration = check_native_engine_calibration(root / "experiments/results", "269310")
            native_engine_pressure = {"status": "completed", "slurmJobId": calibration["slurmJobId"],
                                      "profiles": calibration["profiles"]}
        except (OSError, EOFError, KeyError, TypeError, ValueError, tarfile.TarError, subprocess.SubprocessError) as error:
            native_engine_pressure = {"status": "failed", "reason": str(error)}
            failures.append("Archived Rubin KVCR serving pressure replay failed")
    completed = replay_cases_present and guard_present and kvcr_ok and owner_ok and guard_ok and not failures
    metrics = {
        "kvcr_router_tests_passed": passed.get("kvcr_router") or 0,
        "owner_lifecycle_tests_passed": passed.get("owner_lifecycle") or 0,
        "agentic_g2_guard_tests_passed": passed.get("agentic_g2_guard") or 0,
        "disk_repeat_completed_requests": 4 if kvcr_ok else None,
        "disk_repeat_selected_overlap_blocks": 2 if kvcr_ok else None,
        "disk_repeat_routed_to_cache_owner": kvcr_ok,
        "cache_owner_fetch_hint_targets_owner_rank": owner_ok,
        "draining_owner_remains_fetch_source": False if owner_ok else None,
        "finalized_and_readded_worker_keeps_old_owner_blocks": False if owner_ok else None,
        "agentic_g2_guard_present": guard_present,
        "native_journal": journal,
        "native_peer_claims": peer_claims,
        "checked_nvme_depth_archive": nvme,
        "checked_batched_nvme_archive": batched_nvme,
        "checked_g3_query_admission": query_admission,
        "checked_vllm_g3_read_policy": vllm_read_policy,
        "checked_hicache_g3_checkpoint_archive": hicache,
        "checked_posix_coalescing": coalesce,
        "checked_g3_loaded_archive": loaded_g3,
        "checked_g3_batch_invariant_archive": loaded_invariant,
        "checked_g3_load_holdouts": loaded_holdouts,
        "checked_sglang_g3_archive": sglang_g3,
        "checked_rubin_staging_archive": rubin_staging,
        "native_guard_wake": wake,
        "native_active_wake": active_wake,
        "checked_g2_allocation_archive": g2_allocation,
        "checked_vllm_pressure_archive": vllm_pressure,
        "checked_eviction_claim_archive": eviction_claim,
        "checked_tier_metadata_archive": tier_metadata,
        "checked_g2_demand_archive": g2_demand,
        "checked_g2_mixed_pressure_archive": mixed_pressure,
        "checked_g2_serving_pressure_archive": serving_pressure,
        "checked_rubin_engine_pressure_archive": native_engine_pressure,
        "test_failures": failures,
    }
    summary = ("The KVCR disk replay completed 4 requests and routed its repeat to the cache owner with 2 matching blocks. "
               "Owner drain/finalize and the agentic-G2 guard checks passed."
               if completed else "The focused KVCR checks did not all pass.")
    if active_wake["status"] == "completed":
        count = active_wake["verdict"]["details"]["armCount"]
        timing = "passed" if active_wake["advances"] else "missed"
        summary += f" Lean accepted {count} native active-wait traces. The wake candidate {timing} the timing gate."
    return _result(
        "completed" if completed else "blocked",
        "Dynamo CPU replays and native KVCR checks",
        summary,
        metrics,
        sources,
        revisions,
    )


def _numpy_site() -> Path | None:
    """Use an already-cached NumPy build matching this Python; never install dependencies."""
    cache = Path.home() / ".cache/uv/archive-v0"
    abi = sys.implementation.cache_tag
    if not cache.is_dir() or not abi:
        return None
    matches = sorted(cache.glob(f"*/numpy/_core/_multiarray_umath.{abi}*.so"))
    return matches[0].parents[2] if matches else None


def _atrium_run(repo: Path, output: Path, env: dict[str, str]) -> tuple[dict, dict]:
    # Ask the pinned checkout for its own committed reference arguments; no Atrium config or
    # implementation source is copied into the Dynamo workspace.
    probe = (
        "import hashlib,json; from pathlib import Path; from atrium.sim import synth; "
        "p=Path(synth.FIXTURE_DIR); "
        "print(json.dumps({'args':synth.FIXTURE_REFS['dep'],'dir':synth.FIXTURE_DIR,'hashes':"
        "{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in synth.FILES}}))"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", probe], cwd=repo, env=env, capture_output=True, text=True, timeout=10
    )
    if loaded.returncode:
        raise RuntimeError("could not load Atrium's synthetic fixture")
    fixture = json.loads(loaded.stdout)
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "atrium.sim.run",
            *fixture["args"].split(),
            "--out",
            str(output),
            "--label",
            "portfolio-kv",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=50,
    )
    if run.returncode or not output.is_file():
        raise RuntimeError(f"Atrium simulator exited with status {run.returncode}")
    return fixture, json.loads(output.read_text())


def _paths(output: dict) -> dict[str, float]:
    pg, drops = output.get("paths_gib", {}), output.get("drops_gib", {})
    calls = output.get("dir_calls", {})

    def total(mapping: dict, prefixes: tuple[str, ...]) -> float:
        return float(sum(value for key, value in mapping.items() if key.startswith(prefixes)))

    return {
        "snapshot_hits": float(output.get("snapshots", {}).get("hits", 0)),
        "ctx_hbm_landings_gib": total(pg, ("nvl_gpu_read",)),
        "host_landings_gib": total(pg, ("c2c_in", "nic_from_ctx_host", "nic_from_gen_host", "fabric_from_")),
        "gen_hbm_landings_gib": total(pg, ("nic_from_gen_hbm", "gen_nvl_read")),
        "host_demotions_gib": total(
            pg,
            ("ctx_c2c_out", "gen_c2c_out", "ctx_nic_to", "gen_nic_to", "ctx_fabric_write", "gen_fabric_write"),
        ),
        "capacity_evictions_gib": total(drops, ("capacity/", "local/", "rest_cap/", "unoffered/")),
        "main_copy_handoffs": float(calls.get("transfer_main", 0)),
        "fork_snapshot_hits": float(output.get("fork", {}).get("fork_hits", 0)),
    }


def run_atrium(workspace: Path) -> dict[str, Any]:
    """Run Atrium's committed synthetic DEP fixture twice through the real directory core."""
    workspace = Path(workspace).resolve()
    candidates = (
        workspace / "dyno-lean/.lake/agent-campaign/sources/atrium",
        workspace / ".lake/agent-campaign/sources/atrium",
        Path("/tmp/atrium"),
    )
    repo = next((path for path in candidates if (path / "atrium/core/directory.py").is_file()), candidates[-1])
    fixture_files = (repo / "tests/fixtures/sim/rows.npz", repo / "tests/fixtures/sim/keys.npz")
    sources = [
        str(repo / path)
        for path in (
            "atrium/sim/synth.py",
            "atrium/sim/run.py",
            "atrium/sim/sim.py",
            "atrium/core/directory.py",
            "tests/sim/test_fixture.py",
            "tests/fixtures/sim/MANIFEST.json",
        )
    ]
    revisions = {"atrium": _revision(repo)} if repo.is_dir() else {}
    if not repo.is_dir() or any(not path.is_file() for path in fixture_files) or any(
        not Path(source).is_file() for source in sources
    ):
        return _result(
            "blocked",
            "CPU simulator fixture",
            "The local Atrium source or committed synthetic fixture is unavailable.",
            {"blocker": "missing Atrium source or fixture"},
            sources,
            revisions,
        )

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("ATRIUM_", "TRTLLM_ATRIUM_"))
    }
    numpy_site = _numpy_site()
    env["PYTHONPATH"] = str(numpy_site) if numpy_site else ""
    try:
        with tempfile.TemporaryDirectory(prefix="dyno-lean-atrium-") as temp_dir:
            temp = Path(temp_dir)
            fixture, output = _atrium_run(repo, temp / "dep-0.json", env)
            _, repeated = _atrium_run(repo, temp / "dep-1.json", env)
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as error:
        return _result(
            "blocked",
            "CPU simulator fixture",
            "Atrium's synthetic CPU fixture could not be completed locally.",
            {"blocker": type(error).__name__},
            sources,
            revisions,
        )

    manifest = json.loads((repo / "tests/fixtures/sim/MANIFEST.json").read_text())
    hashes_match = all(fixture["hashes"].get(name) == digest for name, digest in manifest["sha256"].items())
    stable = {"wall_s", "load_s", "py_us_per_req", "py_us_per_call", "summary", "fast", "source"}
    deterministic = (
        {key: value for key, value in output.items() if key not in stable}
        == {key: value for key, value in repeated.items() if key not in stable}
        and output["summary"].split(" | py ", 1)[0] == repeated["summary"].split(" | py ", 1)[0]
    )
    paths = _paths(output)
    reached = all(value > 0 for value in paths.values())
    completed = hashes_match and deterministic and reached
    metrics = {
        "synthetic_fixture": True,
        "fixture_reference": "dep",
        "fixture_hashes_match_manifest": hashes_match,
        "deterministic_repeated_run": deterministic,
        "runs": 2,
        "gpus": int(output["gpus"]),
        "lanes": int(output["lanes"]),
        "requests_done": int(output["done"]),
        "tps_per_gpu": round(float(output["tps"]), 2),
        "ttft_p50_s": round(float(output["ttft50"]), 3),
        "ttft_p90_s": round(float(output["ttft90"]), 3),
        "recomputed_prompt_tokens_per_request": round(float(output["U"]), 2),
        "ideal_recomputed_prompt_tokens_per_request": round(float(output["U_ideal"]), 2),
        "paths_reached": paths,
    }
    return _result(
        "completed" if completed else "blocked",
        "CPU simulator fixture",
        (
            "Atrium's committed synthetic DEP reference ran twice through the real directory core and reproduced "
            "its stable output. These fixture values are not serving-performance measurements."
            if completed
            else "Atrium's synthetic fixture ran, but its manifest, identity, or path-coverage check failed."
        ),
        metrics,
        sources,
        revisions,
    )
