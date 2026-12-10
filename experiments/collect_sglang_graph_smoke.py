"""Collect and independently recheck the submitted GB300 SGLang decode graph jobs."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from time import sleep

from dynosim.capture import json_bytes, sha256
from .campaign_loop import DEFAULT_STATE, ROOT, now, write_json
from .check_sglang_graph_padding import check as check_graph_padding
from .check_sglang_loaded_step_trace import STEP_MANIFEST, TRACE_INPUTS, check as check_loaded_step, pair as loaded_pair
from .check_sglang_peer_replay import check as check_peer_replay
from .check_sglang_step_trace import FILES as STEP_TRACE_FILES, check as check_step
from .check_sglang_qwen8b_reference import TRIAL_FILES as QWEN8B_REFERENCE_FILES, verify as check_qwen8b_reference
from .collect_conditional_length_holdout import RUNTIME, SSH, TERMINAL
from .prepare_sglang_qwen8b_comparison import stage as stage_qwen8b_pair
from .sglang_compact_serving import check as check_compact_serving, combine as combine_compact_serving
from .sglang_graph_smoke import ORDERS, TRIAL_FILES, combine, readback
from .sglang_qwen8b_comparison import check as check_qwen8b_order, combine as combine_qwen8b
from .sglang_qwen8b_holdout_contract import KIND as QWEN8B_KIND


PREFIX = "gb300-sglang-decode-graph-"
STEP_TRACE_PREFIX = "gb300-sglang-step-trace-"
LOADED_STEP_TRACE_PREFIX = "gb300-sglang-loaded-step-trace-"
PEER_REPLAY_PREFIX = "gb300-sglang-peer-replay-"
GRAPH_PADDING_PREFIX = "gb300-sglang-graph-padding-"
COMPACT_SERVING_PREFIX = "gb300-sglang-compact-serving-"
QWEN8B_PREFIX = QWEN8B_KIND + "-"
TARGETED_CHECKERS = {STEP_TRACE_PREFIX: check_step, PEER_REPLAY_PREFIX: check_peer_replay,
                     GRAPH_PADDING_PREFIX: check_graph_padding}
CHECKER = ROOT / ".lake/build/bin/dyno-lean"


def collect_order(state: Path, sequence: str, *, prefix: str = PREFIX) -> dict | None:
    tracker = state / f"{prefix}{sequence}.json"
    if not tracker.is_file():
        return None
    job = json.loads(tracker.read_bytes())
    identifier = job["jobId"]
    if not isinstance(identifier, str) or not identifier.isascii() or not identifier.isdecimal() or job["sequence"] != sequence:
        raise ValueError("invalid SGLang allocation tracker")
    target = state / f"{prefix}{sequence}" / identifier
    target.mkdir(parents=True, exist_ok=True)
    with (target / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        job = json.loads(tracker.read_bytes())
        if job["jobId"] != identifier or job["collection"] in {"job_failed", "check_failed"}:
            return None
        saved = target / "checked/results.json"
        if saved.is_file() and job["collection"] == "checked":
            raw = saved.read_bytes()
            if sha256(raw) != job["resultSha256"]:
                raise ValueError("checked SGLang result changed after publication")
            return json.loads(raw)
        stage = Path(job["staging"]).resolve(strict=True)
        if (sha256((stage / "inputs.sha256").read_bytes()) != job["inputsManifestSha256"]
                or sha256((stage / "plan.json").read_bytes()) != job["planSha256"]):
            raise ValueError("tracked SGLang packet changed")
        response = subprocess.run([*SSH, f"sacct -X -j {identifier} -n -P -o JobIDRaw,State,ExitCode,NodeList"],
                                  capture_output=True, check=True, text=True, timeout=90).stdout
        lines = [line.split("|") for line in response.splitlines() if line.startswith(identifier + "|")]
        if len(lines) != 1:
            return None
        _, status, exit_code, node = lines[0]
        status = status.split()[0].rstrip("+")
        job.update(state=status, node=node, exitCode=exit_code, updatedAt=now())
        if status in TERMINAL and (status, exit_code) != ("COMPLETED", "0:0"):
            job["collection"] = "job_failed"
        write_json(tracker, job)
        if (status, exit_code) != ("COMPLETED", "0:0"):
            return None
        captures = target / "captures"
        with TemporaryDirectory(dir=target) as temporary:
            work = Path(temporary)
            if not captures.exists():
                archive = work / "capture.tar.gz"
                # The four sealed allocation/launch files are already under arms.
                names = STEP_TRACE_FILES if prefix in TARGETED_CHECKERS else TRIAL_FILES
                if prefix == QWEN8B_PREFIX:
                    names = QWEN8B_REFERENCE_FILES if sequence == "reference" else TRIAL_FILES | {"model-inputs.sha256"}
                files = {name for name in names if not name.startswith("arms/")}
                check_supplement = ""
                if prefix == LOADED_STEP_TRACE_PREFIX:
                    files.update((STEP_MANIFEST, TRACE_INPUTS))
                    check_supplement = f" && sha256sum --strict -c {STEP_MANIFEST} >/dev/null"
                with archive.open("wb") as stream:
                    subprocess.run([*SSH, f"cd {RUNTIME}/codesign-{identifier} && sha256sum --strict -c trial.sha256 "
                                    f">/dev/null{check_supplement} && tar -czf - trial.sha256 {' '.join(sorted(files))} arms"],
                                   stdout=stream, stderr=subprocess.PIPE, check=True, timeout=240)
                with tarfile.open(archive) as bundle:
                    bundle.extractall(work / "captures", filter="data")
                (work / "captures").rename(captures)
            try:
                if prefix in TARGETED_CHECKERS:
                    result = TARGETED_CHECKERS[prefix](captures, stage, job["inputsManifestSha256"], identifier)
                    if result["sequence"] != sequence:
                        raise ValueError("SGLang diagnostic order differs from its tracker")
                    result.update(slurmJobId=identifier, planSha256=job["planSha256"])
                    (work / "checked").mkdir()
                elif prefix == LOADED_STEP_TRACE_PREFIX:
                    folder = work / "checked"
                    try:
                        result = check_loaded_step(captures, stage, job["inputsManifestSha256"], identifier, CHECKER, folder)
                    except (OSError, ValueError, KeyError) as error:
                        original = folder / "original-quality/results.json"
                        if not original.is_file():
                            raise
                        result = {"kind": "gb300-sglang-loaded-step-diagnostic-order", "status": "inconclusive",
                                  "sequence": sequence, "slurmJobId": identifier,
                                  "originalServingQuality": json.loads(original.read_bytes()), "reason": str(error)}
                    if result["sequence"] != sequence:
                        raise ValueError("loaded SGLang step trace differs from its tracked order")
                    result["planSha256"] = job["planSha256"]
                elif prefix == COMPACT_SERVING_PREFIX:
                    result = check_compact_serving(captures, stage, job["inputsManifestSha256"], identifier,
                                                   work / "checked", CHECKER, sequence)
                elif prefix == QWEN8B_PREFIX:
                    if sequence == "reference":
                        result = check_qwen8b_reference(captures, stage, job["inputsManifestSha256"],
                                                         work / "checked", CHECKER, identifier)
                        result["planSha256"] = result["referencePlanSha256"]
                    else:
                        result = check_qwen8b_order(captures, stage, job["inputsManifestSha256"], identifier,
                                                     work / "checked", CHECKER, sequence)
                else:
                    result = readback(captures, stage, work / "checked", CHECKER, identifier, sequence)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                write_json(target / "error.json", {"message": str(error)})
                job.update(collection="check_failed", updatedAt=now())
                write_json(tracker, job)
                return None
            raw = json_bytes(result)
            (work / "checked/results.json").write_bytes(raw)
            (work / "checked").rename(saved.parent)
            job.update(collection="checked", updatedAt=now(), result=str(saved), resultSha256=sha256(raw))
            write_json(tracker, job)
            return result


def combine_step_traces(rows: list[dict]) -> dict:
    findings = {}
    totals = {mode: {"offers": 0, "completedOffers": 0, "changedCompletedOffers": 0, "targets": 0, "changedTargets": 0}
              for mode in ("NONE", "FULL")}
    for row in rows:
        cells = {}
        for name, arm in row["arms"].items():
            targets = arm["targetOffers"]
            mismatches = [target for target in targets if target["firstDifferentGeneratedToken"] is not None]
            cells[name] = {key: arm[key] for key in ("gpuUuid", "requestedMode", "offers", "completedOffers",
                                                    "changedCompletedOffers", "modeStepCounts")}
            cells[name].update(targetOffers=len(targets),
                               completedTargets=sum(target["offerStatus"] == "completed" for target in targets),
                               targetMismatches=mismatches)
            total = totals[arm["requestedMode"]]
            for metric in ("offers", "completedOffers", "changedCompletedOffers"):
                total[metric] += arm[metric]
            total["targets"] += len(targets)
            total["changedTargets"] += len(mismatches)
        findings[row["sequence"]] = cells
    return {"schemaVersion": 1, "kind": "gb300-sglang-step-diagnostic-pair",
            "status": "checked_device_diagnostic", "slurmJobIds": [row["slurmJobId"] for row in rows],
            "servingQualityVerdict": None, "totalsByMode": totals, "orders": findings}


def combine_graph_padding(rows: list[dict]) -> dict:
    first, second = rows
    if (first["programSha256"] != second["programSha256"]
            or set(first["allocatedGpuUuids"]) & set(second["allocatedGpuUuids"])):
        raise ValueError("padding comparison requires the same program on distinct GB300 allocations")
    counts = Counter()
    exclusions = Counter()
    scheduled = 0
    all_cells_matched = True
    for row in rows:
        for panel in row["matchedContrasts"]:
            scheduled += panel["scheduledPairs"]
            exclusions.update(panel["exclusions"])
            all_cells_matched &= bool(panel["matchedFullPrefixPairs"])
            for cell in panel["matchedFullPrefixPairs"]:
                counts[(cell["twelveSlots"], cell["nineSlots"])] += cell["pairs"]
    matched = sum(counts.values())
    if scheduled != matched + sum(exclusions.values()):
        raise ValueError("padding comparison does not account for every scheduled pair")
    return {"schemaVersion": 1, "kind": "gb300-sglang-graph-padding-pair",
            "status": "checked_device_diagnostic" if matched and all_cells_matched else "inconclusive",
            "slurmJobIds": [row["slurmJobId"] for row in rows], "programSha256": first["programSha256"],
            "scheduledPairs": scheduled, "matchedPairs": matched, "exclusions": dict(exclusions),
            "matchedFullPrefixPairs": [{"twelveSlots": old, "nineSlots": new, "pairs": number}
                                       for (old, new), number in sorted(counts.items())],
            "servingQualityVerdict": None, "originalServingGate": first["originalServingGate"],
            "priorServingGate": first["priorServingGate"],
            "orders": {row["sequence"]: row["matchedContrasts"] for row in rows}}


def collect(state: Path, *, prefix: str = PREFIX) -> dict | None:
    if prefix == QWEN8B_PREFIX:
        prepare_qwen8b_orders(state)
    rows = [collect_order(state, sequence, prefix=prefix) for sequence in ORDERS]
    if not all(rows):
        return None
    if prefix == STEP_TRACE_PREFIX:
        result = combine_step_traces(rows)
    elif prefix == GRAPH_PADDING_PREFIX:
        result = combine_graph_padding(rows)
    elif prefix == COMPACT_SERVING_PREFIX:
        result = combine_compact_serving(rows)
    elif prefix == QWEN8B_PREFIX:
        result = combine_qwen8b(rows)
    elif prefix == PEER_REPLAY_PREFIX:
        first, second = rows
        if (first["programSha256"] != second["programSha256"]
                or set(first["allocatedGpuUuids"]) & set(second["allocatedGpuUuids"])):
            raise ValueError("peer replay requires the same program on distinct GB300 allocations")
        totals = Counter()
        for row in rows:
            for contrast in row["contrasts"]:
                for cell in contrast["matchedPrefixContrasts"]:
                    totals[(contrast["mode"], cell["original"], cell["substitute"])] += cell["pairs"]
        result = {"kind": "gb300-sglang-peer-replay-pair", "schemaVersion": 1,
                  "status": "checked_device_diagnostic" if totals else "inconclusive",
                  "slurmJobIds": [row["slurmJobId"] for row in rows],
                  "programSha256": first["programSha256"], "servingQualityVerdict": None,
                  "priorServingGate": first["priorServingGate"], "originalServingGate": first["originalServingGate"],
                  "matchedPrefixContrasts": [{"mode": mode, "original": old, "substitute": new, "pairs": n}
                                             for (mode, old, new), n in sorted(totals.items())],
                  "orders": {row["sequence"]: row["contrasts"] for row in rows}}
    elif prefix == LOADED_STEP_TRACE_PREFIX:
        if any(row.get("status") == "inconclusive" for row in rows):
            result = {"kind": "gb300-sglang-loaded-step-diagnostic-pair", "status": "inconclusive",
                      "slurmJobIds": [row["slurmJobId"] for row in rows],
                      "originalServingQuality": combine([row["originalServingQuality"] for row in rows]),
                      "traceErrors": {row["sequence"]: row["reason"] for row in rows if "reason" in row}}
        else:
            paths = [state / f"{prefix}{row['sequence']}" / row["slurmJobId"] / "checked/results.json" for row in rows]
            result = {**loaded_pair(*paths), "status": "checked_device_diagnostic"}
    else:
        result = combine(rows)
    path = state / f"{prefix}pair.json"
    if not path.is_file() or json.loads(path.read_bytes()) != result:
        write_json(path, result)
    return result


def prepare_qwen8b_orders(state: Path) -> None:
    reference = collect_order(state, "reference", prefix=QWEN8B_PREFIX)
    if not reference or reference["status"] != "qualified":
        return
    job = json.loads((state / f"{QWEN8B_PREFIX}reference.json").read_bytes())
    if job["jobId"] != reference["slurmJobId"]:
        return
    target = state / f"{QWEN8B_PREFIX}reference" / job["jobId"]
    with (target / "comparison-stage.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if not (target / "comparison/comparison-stage.json").is_file():
            stage_qwen8b_pair(ROOT / ".lake/gb300-sglang-compact-serving-v2", Path(job["staging"]),
                              target / "captures", job["inputsManifestSha256"], job["jobId"],
                              target / "comparison", CHECKER)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--watch", action="store_true", help="poll only the two already-tracked experiments")
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument("--step-trace", dest="prefix", action="store_const", const=STEP_TRACE_PREFIX,
                            default=PREFIX, help="collect the targeted graph-token diagnostic")
    diagnostic.add_argument("--loaded-step-trace", dest="prefix", action="store_const", const=LOADED_STEP_TRACE_PREFIX,
                            help="collect the original-load graph-token diagnostic")
    diagnostic.add_argument("--peer-replay", dest="prefix", action="store_const", const=PEER_REPLAY_PREFIX,
                            help="collect the controlled peer-swap diagnostic")
    diagnostic.add_argument("--graph-padding", dest="prefix", action="store_const", const=GRAPH_PADDING_PREFIX,
                            help="collect the matched nine-versus-twelve-slot graph diagnostic")
    diagnostic.add_argument("--compact-serving", dest="prefix", action="store_const", const=COMPACT_SERVING_PREFIX,
                            help="collect the full-load compact CUDA graph crossover")
    diagnostic.add_argument("--qwen8b-holdout", dest="prefix", action="store_const", const=QWEN8B_PREFIX,
                            help="collect the Qwen3-8B eager reference and matched graph experiment")
    args = parser.parse_args()
    while True:
        try:
            pair = collect(args.state, prefix=args.prefix)
            if pair is not None:
                print(pair["status"], pair["slurmJobIds"], flush=True)
                return 0
        except (OSError, subprocess.SubprocessError) as error:
            if not args.watch:
                raise
            print(f"SGLang evidence collection deferred ({type(error).__name__}).", flush=True)
        if not args.watch:
            return 0
        sequences = ("reference", *ORDERS) if args.prefix == QWEN8B_PREFIX else ORDERS
        for sequence in sequences:
            path = args.state / f"{args.prefix}{sequence}.json"
            if args.prefix == QWEN8B_PREFIX and sequence in ORDERS and not path.is_file():
                continue
            if not path.is_file():
                raise ValueError(f"missing tracker {path}")
            status = json.loads(path.read_bytes())["collection"]
            if status in {"job_failed", "check_failed"}:
                print(f"{sequence}: {status}", flush=True)
                return 1
            if sequence == "reference" and status == "checked":
                tracker = json.loads(path.read_bytes())
                checked = Path(tracker["result"])
                if json.loads(checked.read_bytes())["status"] != "qualified":
                    print("The eager reference did not qualify for the matched graph trial.", flush=True)
                    return 1
        sleep(25)


if __name__ == "__main__":
    raise SystemExit(main())
