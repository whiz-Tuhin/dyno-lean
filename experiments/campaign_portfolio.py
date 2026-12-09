"""Run the registered, bounded non-GPU checks for the wider Dynamo campaign."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
TRACKS = {
    "scala": ("SCALA", "campaign_portfolio", "run_scala"),
    "kvcr": ("KVCR", "portfolio_kv", "run_kvcr"),
    "atrium": ("Atrium", "portfolio_kv", "run_atrium"),
    "sandbox": ("Dynamo Sandbox", "portfolio_tools", "run_sandbox"),
    "arx": ("ARX", "portfolio_tools", "run_arx"),
}


def run_scala(workspace: Path) -> dict:
    research = workspace / "submissions-context/tasks/research"
    model_path = research / "sol/scala_sol.py"
    run = research / "runs/2026-11-19-scala-gb300"
    traced = run / "outputs/k3/k3-scala-rank0.summary.json"
    untraced = run / "outputs/k3-3769473/k3-result-scala.json"
    outline = run / "RUN.md"
    source_paths = (model_path, traced, untraced, outline)
    digests = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    model = runpy.run_path(str(model_path))
    point = {"batch": 55, "ctx": 114_968, "tp": 16, "dcp": 16, "kv_bytes_tok_layer": 1152}
    gb300 = model["HW"]["GB300"]
    bound = model["k3_step"](point, gb300)
    trace = json.loads(traced.read_text())
    client = json.loads(untraced.read_text())
    if (client.get("mode"), client.get("C"), client.get("ISL"), client.get("OSL"), client.get("outputs_complete")) != (
            "scala", 55, 114_688, 1024, True):
        raise ValueError("SCALA client receipt did not match the fixed workload")
    client_ms = 1000 * client["C"] * client["decode_window_s"] / client["decode_tokens"]
    if abs(client_ms - client["step_ms_est"]) > .01:
        raise ValueError("SCALA client step estimate does not conserve the observed time and tokens")
    if trace["steps"] != 420 or trace["max_abs_check_ms"] != 0:
        raise ValueError("SCALA trace does not match the archived steady-state slice")
    if bound["bound"] != "shared Grace memory" or abs(trace["mean_GB"]["h2d_GB"] / bound["h2d_GB"] - 1) > .02:
        raise ValueError("SCALA trace and model do not agree on the binding resource and bytes")
    bytes_per_grace = round((bound["h2d_GB"] + bound["kda_state_GB"]) * 1e9 * gb300["gpus_per_grace"])
    check = {"schemaVersion": 1, "kind": "resource-floor", "bytes": bytes_per_grace,
             "peakBytesPerSecond": int(gb300["grace_total"]),
             "claimedFloorNs": int(bound["SOL_scala_ms"] * 1e6), "elapsedNs": round(client["step_ms_est"] * 1e6)}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as artifact:
        json.dump(check, artifact)
        artifact.flush()
        checker = ROOT / ".lake/build/bin/dyno-lean"
        checked = subprocess.run([checker, "check-resource-floor", artifact.name],
                                 capture_output=True, text=True, check=True, timeout=10)
    verdict = json.loads(checked.stdout)
    if verdict.get("status") != "accepted":
        raise ValueError("Lean did not accept the shared-Grace floor")
    return {
        "status": "completed", "scope": "Model + archived GPU trace",
        "summary": f"Recomputed a {bound['SOL_scala_ms']:.2f} ms floor at a 345 GB/s shared-Grace budget. The archived client "
                   f"estimate is {client_ms:.2f} ms. The separate trace averages {trace['period_ms']['mean']:.2f} ms "
                   "and its client did not complete.",
        "metrics": {"modeledFloorMs": bound["SOL_scala_ms"], "archivedClientStepMs": client["step_ms_est"],
                    "archivedTraceStepMs": trace["period_ms"]["mean"], "tracedSteps": trace["steps"],
                    "archivedH2DGB": trace["mean_GB"]["h2d_GB"], "modeledH2DGB": bound["h2d_GB"],
                    "archivedTraceCopyIdleMs": trace["mean_ms"]["idle_h2d_inflight_ms"]},
        "sources": [str(path) for path in source_paths], "revisions": digests,
        "proof": {"input": check, "verdict": verdict, "checkerSha256": hashlib.sha256(checker.read_bytes()).hexdigest()},
    }


def check_digest(track: str) -> str:
    module = ROOT / "experiments" / (TRACKS[track][1] + ".py")
    digest = hashlib.sha256(Path(__file__).read_bytes())
    if module.is_file() and module != Path(__file__):
        digest.update(module.read_bytes())
    if track == "scala":
        for source in ("DynamoVerification/ResourceFloor.lean", "DynamoVerification/Artifact.lean", "Main.lean"):
            digest.update((ROOT / source).read_bytes())
    if track == "sandbox":
        from experiments.portfolio_tools import SHOWCASE

        for source in ("DynamoVerification/SandboxReceipt.lean", "DynamoVerification/Artifact.lean",
                       "Main.lean", "experiments/sandbox_receipt_capture.py"):
            digest.update((ROOT / source).read_bytes())
        for name in ("verify_fixture.py", "verify_receipt.py", "test_verify_receipt.py",
                     "evidence/verifier-recovery.json"):
            source = ROOT.parent / SHOWCASE / name
            try:
                digest.update(source.read_bytes())
            except FileNotFoundError:
                digest.update(f"missing:{name}".encode())
    if track == "kvcr":
        for source in ("experiments/generated_kvcr_journal.py", "DynamoVerification/GeneratedKvcrJournal.lean",
                       "experiments/kvcr_peer_partial_claims.py", "DynamoVerification/KvcrPeerPartialClaims.lean",
                       "DynamoVerification/KvcrG2Allocation.lean", "experiments/kvcr_g2_single_slot.py",
                       "experiments/results/kvcr-g2-single-slot.json", "experiments/results/kvcr-g2-single-slot-raw.json.gz",
                       "experiments/kvcr_vllm_deposit_pressure.py", "experiments/results/kvcr-vllm-deposit-pressure.json",
                       "experiments/results/kvcr-vllm-deposit-pressure-raw.json.gz",
                       "experiments/kvcr_eviction_claim.py", "experiments/results/kvcr-eviction-claim.json",
                       "experiments/results/kvcr-eviction-claim-raw-timings.json.gz",
                       "experiments/kvcr_tier_metadata.py", "experiments/results/kvcr-tier-metadata.json",
                       "experiments/results/kvcr-tier-metadata-raw.json.gz",
                       "experiments/archive_kvcr_g2_demand.py", "experiments/results/kvcr-g2-single-pool-demand.json",
                       "experiments/results/kvcr-g2-single-pool-demand-raw.json.gz",
                       "experiments/results/kvcr-g2-mixed-pressure.json", "experiments/results/kvcr-g2-mixed-pressure-raw.json.gz",
                       "experiments/kvcr_serving_pressure.py", "experiments/results/kvcr-serving-pressure-qualification.json",
                       "experiments/results/kvcr-serving-pressure-qualification-raw.json.gz",
                       "experiments/collect_kvcr_engine_calibration.py", "experiments/kvcr_engine_calibration.py",
                       "experiments/results/kvcr-serving-arm64-preflight-268790.json",
                       "experiments/results/kvcr-engine-calibration-269310.json",
                       "experiments/results/kvcr-engine-calibration-269310-raw.tar.gz",
                       "DynamoVerification/KvcrNvmeQueueDepth.lean", "experiments/results/kvcr-g3-nvme-depth.json",
                       "experiments/results/kvcr-g3-batched-nvme.json", "experiments/results/kvcr-g3-batched-nvme-ledgers.jsonl.gz",
                       "DynamoVerification/KvcrG3QueryAdmission.lean", "experiments/kvcr_g3_query_admission.py",
                       "experiments/patches/kvcr-g3-query-admission.patch", "experiments/results/kvcr-g3-query-admission.json",
                       "DynamoVerification/KvcrVllmReadPolicy.lean", "experiments/kvcr_vllm_g3_read_policy.py",
                       "experiments/patches/kvcr-g3-read-policy.patch", "experiments/patches/vllm-kvcr-g3-read-policy.patch",
                       "experiments/results/kvcr-vllm-g3-read-policy.json",
                       "DynamoVerification/KvcrPosixCoalesce.lean", "experiments/kvcr_g3_posix_coalesce.py",
                       "experiments/kvcr_g3_posix_coalesce_trial.py",
                       "experiments/patches/kvcr-g3-posix-coalesce.patch",
                       "experiments/patches/kvcr-g3-posix-coalesce-experimental.patch",
                       "experiments/results/kvcr-g3-posix-coalesce-one-file.json",
                       "experiments/results/kvcr-g3-posix-coalesce-one-file-raw.json.gz",
                       "experiments/results/kvcr-g3-posix-coalesce-experimental.json",
                       "experiments/results/kvcr-g3-posix-coalesce-experimental-raw.json.gz",
                       "experiments/results/kvcr-g3-posix-coalesce-mixed.json",
                       "experiments/results/kvcr-g3-posix-coalesce-mixed-raw.json.gz",
                       "DynamoVerification/KvcrHiCacheCheckpoint.lean", "experiments/kvcr_hicache_g3_checkpoints.py",
                       "experiments/patches/sglang-kvcr-hicache-g3-checkpoints.patch",
                       "experiments/results/kvcr-hicache-g3-checkpoints.json",
                       "experiments/results/kvcr-g3-nvme-depth-ledgers.jsonl.gz", "DynamoVerification/KvcrActiveWake.lean",
                       "experiments/kvcr_active_wake_replay.py", "experiments/kvcr_active_wake_native.py",
                       "experiments/results/kvcr-active-wake-replay.json", "experiments/results/kvcr-active-wake-native.json.gz",
                       "DynamoVerification/KvcrSglangG3.lean", "experiments/kvcr_sglang_g3_reachability.py",
                       "experiments/archive_kvcr_sglang_g3.py", "experiments/results/kvcr-sglang-g3-reachability.json",
                       "experiments/results/kvcr-sglang-g3-depth-ledgers.jsonl.gz", "DynamoVerification/KvcrStagedGpu.lean",
                       "experiments/collect_kvcr_rubin_staged.py", "experiments/results/kvcr-rubin-g3-staged-271133.json",
                       "experiments/results/kvcr-rubin-g3-staged-271133-raw.tar.gz", "experiments/results/kvcr-rubin-g3-batched-271291.json",
                       "experiments/results/kvcr-rubin-g3-batched-271291-raw.tar.gz", "experiments/results/kvcr-rubin-g3-batched-271359.json",
                       "experiments/results/kvcr-rubin-g3-batched-271359-raw.tar.gz", "DynamoVerification/KvcrSglangGraph.lean",
                       "experiments/collect_kvcr_sglang_graph.py", "experiments/results/kvcr-sglang-graph-g3-271461.json",
                       "experiments/results/kvcr-sglang-graph-g3-271461-raw.tar.gz", "DynamoVerification/KvcrG3Returning.lean",
                       "experiments/kvcr_g3_returning_turn.py", "experiments/collect_kvcr_g3_returning.py",
                       "experiments/results/kvcr-g3-returning-turn-271604.json", "experiments/results/kvcr-g3-returning-turn-271604-raw.tar.gz",
                       "experiments/results/kvcr-g3-loaded-272112.json", "experiments/results/kvcr-g3-loaded-272112-raw.tar.gz",
                       "experiments/results/kvcr-g3-loaded-batch-invariant-272277.json",
                       "experiments/results/kvcr-g3-loaded-batch-invariant-272277-raw.tar.gz",
                       "experiments/results/kvcr-g3-loaded-batch-invariant-32-272429.json",
                       "experiments/results/kvcr-g3-loaded-batch-invariant-32-272429-raw.tar.gz",
                       "experiments/results/kvcr-g3-loaded-batch-invariant-192-272431.json",
                       "experiments/results/kvcr-g3-loaded-batch-invariant-192-272431-raw.tar.gz"):
            digest.update((ROOT / source).read_bytes())
    return digest.hexdigest()


def read_receipt(state: Path, track: str) -> dict:
    path = state / "portfolio" / track / "result.json"
    try:
        result = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if (isinstance(result, dict) and result.get("schemaVersion") == 1 and result.get("track") == track
            and result.get("checkDigest") == check_digest(track) and result.get("status") in ("completed", "blocked")):
        return result
    return {}


def next_track(state: Path) -> str | None:
    if (state / "portfolio.enabled").is_file():
        receipts = {track: read_receipt(state, track) for track in TRACKS}
        ready = next((track for track, result in receipts.items() if not result or
                      (state / "portfolio" / track / "refresh").is_file()), None)
        return ready or next((track for track, result in receipts.items() if result.get("retry")), None)
    return None


def cards(state: Path, active: bool) -> list[dict]:
    if not (state / "portfolio.enabled").is_file():
        return []
    rows = []
    for track, (title, _, _) in TRACKS.items():
        directory = state / "portfolio" / track
        result = read_receipt(state, track)
        if active and (directory / "running").is_file():
            rows.append({"id": track, "title": title, "status": "running"})
        elif (directory / "refresh").is_file():
            rows.append({"id": track, "title": title, "status": "queued"})
        elif result:
            rows.append({**result, "id": track, "title": title})
        else:
            rows.append({"id": track, "title": title, "status": "queued"})
    return rows


def run_track(track: str, state: Path) -> dict:
    directory = state / "portfolio" / track
    directory.mkdir(parents=True, exist_ok=True)
    previous = read_receipt(state, track)
    digest = check_digest(track)
    attempt = previous.get("attempt", 0) + 1
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = directory / "attempts" / run_id
    archive.mkdir(parents=True)
    (directory / "refresh").unlink(missing_ok=True)
    marker = directory / "running"
    marker.touch()
    path = directory / "result.json"
    retry = False
    try:
        with (archive / "check.log").open("w") as errors:
            command = [sys.executable, "-B", "-m", "experiments.campaign_portfolio", "--check", track]
            completed = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=errors,
                                       text=True, check=True, timeout=300)
        result = json.loads(completed.stdout)
        if check_digest(track) != digest:
            raise ValueError("Portfolio runner changed during the check")
        if (not isinstance(result, dict) or result.get("status") not in ("completed", "blocked")
                or not isinstance(result.get("metrics"), dict)
                or not isinstance(result.get("scope"), str) or not isinstance(result.get("summary"), str)):
            raise ValueError("Invalid portfolio receipt")
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        result = {"status": "blocked", "scope": "Unverified",
                  "summary": f"The local check did not finish ({type(error).__name__}).", "metrics": {}}
        retry = attempt == 1 and isinstance(error, subprocess.SubprocessError)
    finally:
        marker.unlink()
    result.update(schemaVersion=1, track=track, checkDigest=digest, runId=run_id,
                  attempt=attempt, retry=retry)
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (archive / "result.json").write_text(content)
    pending = path.with_suffix(".new")
    pending.write_text(content)
    pending.replace(path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--check", choices=TRACKS)
    operation.add_argument("--refresh", choices=TRACKS, help="queue a new recorded check")
    parser.add_argument("--state", type=Path, default=ROOT / ".lake/agent-campaign")
    args = parser.parse_args()
    if args.refresh:
        directory = args.state / "portfolio" / args.refresh
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "refresh").touch()
        return
    _, module_name, check_name = TRACKS[args.check]
    check = getattr(importlib.import_module(f"experiments.{module_name}"), check_name)
    print(json.dumps(check(ROOT.parent), allow_nan=False))


if __name__ == "__main__":
    main()
