"""Compare KVCR's active wake change with public G2 delivery and real NIXL UCX."""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from experiments.kvcr_g2_single_slot import git
from experiments.kvcr_journal_bench import STOCK_REVISION

SOURCE = Path("src/kvcr/runtime/progress.py")
UNIT_TEST = "tests/unit/test_kvcr_remote_source.py"
PREFIX = "DYNO_KVCR_WAKE="
ROW_BYTES = 7 * 1024 * 1024


def identity(repo):
    if git(repo, "status", "--porcelain", "--", "src", "uv.lock", "pyproject.toml"):
        raise ValueError(f"Dirty KVCR source: {repo}")
    return {"revision": git(repo, "rev-parse", "HEAD"),
            "progressSha256": hashlib.sha256((repo / SOURCE).read_bytes()).hexdigest()}


def workload(repo, cpus, rows, waves):
    sys.path[:0] = [str(repo / "src"), str(repo / "tests/unit")]
    from _kvcr_test_utils import _router_hint, free_port
    from kvcr import KVCR, KVCRBindings
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions, RemoteFWDramOptions
    from kvcr.runtime import progress as progress_module
    from kvcr.runtime.control_channels import ZmqPeerControlChannel
    from kvcr.types import BlockKey, CacheTier, MemoryRef, QueryStatus, RegionDescriptor

    if Path(progress_module.__file__).resolve() != repo / SOURCE:
        raise ValueError("Imported a different KVCR revision")
    source_name, target_name = "dynolean-wake-source", "dynolean-wake-target"
    width = rows * ROW_BYTES
    depth = 4
    pool = ctypes.create_string_buffer(width)
    memory = ctypes.create_string_buffer(width * (depth + 1))
    start = ctypes.addressof(memory)
    keys = tuple(BlockKey((i + 1).to_bytes(8, "big")) for i in range(rows))
    for i in range(rows):
        ctypes.memset(start + i * ROW_BYTES, i + 1, ROW_BYTES)
    expected = hashlib.sha256(memoryview(memory)[:width]).hexdigest()

    def worker(name, source, cpu):
        os.sched_setaffinity(0, {cpu})
        control = ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1")
        address, count = (start, rows) if source else (start + width, rows * depth)
        return KVCR(KVCRConfig(nixl_agent_name=name, pool_layouts=[("", ROW_BYTES)], nixl_listen_port=0,
                               operation_timeout_ms=4000, abandon_timeout_ms=8000),
                    KVCRBindings(key_adapter=SimpleNamespace(encode_to_router=lambda k: int.from_bytes(k, "big")),
                                 framework_control=control),
                    KVCRBackendConfigs(framework_regions=[RegionDescriptor(addr=address, size=ROW_BYTES, count=count)],
                                       local_dram=(LocalDramOptions([("", ctypes.addressof(pool), width)], backend="UCX")
                                                   if source else None),
                                       remote_fw_dram=RemoteFWDramOptions(eager_ctrl_connect=False))), control

    source, control = worker(source_name, True, cpus[1])
    try:
        api, _ = worker(target_name, False, cpus[2])
    except BaseException:
        source.close()
        raise
    os.sched_setaffinity(0, {cpus[0]})
    progress = api._core._progress
    source_progress = source._core._progress
    clocks = [time.pthread_getcpuclockid(worker._thread.ident) for worker in (source_progress, progress)]
    offers = [{key: [MemoryRef(end_point_name=target_name, element_index=slot * rows + i)]
               for i, key in enumerate(keys)} for slot in range(depth)]
    hint = _router_hint(control.endpoint, tuple(int.from_bytes(key, "big") for key in keys))
    request_ids = [f"dynolean-wake-{slot}" for slot in range(depth)]

    def completed(expected_handles):
        finished = list(api.poll_completed())
        now = time.monotonic_ns()
        for handle, results in finished:
            if handle not in expected_handles or set(results) != set(keys) or not all(r.success for r in results.values()):
                raise ValueError("A native completion had the wrong handle, keys, or status")
        return now, finished

    # Verify and poison outside the timing interval. Every outstanding operation has its own destination.
    def run_wave(gaps):
        ctypes.memset(start + width, 255, width * len(gaps))
        outstanding = {}
        latencies = [0] * len(gaps)
        submits = []
        peak = 0
        first_transfer = source_progress._next_transfer_id
        cpu_start = sum(time.clock_gettime_ns(clock) for clock in clocks)
        begin = time.monotonic_ns()
        while outstanding or len(submits) < len(gaps):
            now = time.monotonic_ns()
            if now - begin > 3_000_000_000:
                raise TimeoutError("Native G2 wave failed to complete")
            if len(submits) < len(gaps) and now >= begin + gaps[len(submits)]:
                slot = len(submits)
                submits.append(now)
                api.submit_hint(hint, request_ids[slot])
                handle = api.deliver(offers[slot], request_id=request_ids[slot])
                if handle in outstanding:
                    raise ValueError("Reused an outstanding handle")
                outstanding[handle] = slot
                peak = max(peak, len(outstanding))
            observed, finished = completed(outstanding)
            for handle, _ in finished:
                slot = outstanding.pop(handle)
                latencies[slot] = observed - submits[slot]
            if not finished:
                time.sleep(.000020)
        cpu_ns = sum(time.clock_gettime_ns(clock) for clock in clocks) - cpu_start
        transfers = source_progress._next_transfer_id - first_transfer
        if transfers != len(gaps):
            raise ValueError(f"Expected {len(gaps)} peer transfers, saw {transfers}")
        for slot in range(1, len(gaps) + 1):
            actual = memoryview(memory)[slot * width:(slot + 1) * width]
            if hashlib.sha256(actual).hexdigest() != expected:
                raise ValueError("A successful G2 delivery returned unexpected bytes")
        return {"completionNs": latencies, "progressCpuNs": cpu_ns, "outstandingPeak": peak,
                "peerTransfers": transfers, "offerOffsetsNs": [stamp - begin for stamp in submits]}, submits

    try:
        seeded = source.deposit({key: [MemoryRef(end_point_name=source_name, element_index=i)]
                                 for i, key in enumerate(keys)})
        deadline = time.monotonic() + 5
        while True:
            seeded_results = dict(source.poll_completed())
            if seeded in seeded_results:
                if set(seeded_results[seeded]) != set(keys) or not all(r.success for r in seeded_results[seeded].values()):
                    raise ValueError("Native source deposit failed")
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Could not seed G2 through native KVCR deposit")
            time.sleep(.000020)
        if source.query(keys) != [(QueryStatus.HIT, CacheTier.LOCAL_G2)] * rows:
            raise ValueError("The requests would miss the G2 pool")
        gaps = (0, 140_000, 310_000, 520_000)
        run_wave(gaps)
        measurements = {name: [run_wave(schedule)[0] for _ in range(waves)]
                        for name, schedule in (("isolated", (0,)), ("staggered", gaps))}

        # Keep observability out of the sampled arms. A separate witness measures actual active waits.
        waits = []
        wake_wait, normal_time = progress._wait_for_work, progress_module.time

        def observe(wait, timeout):
            if (threading.get_ident() != progress._thread.ident
                    or (not progress._active_transfers and not progress._in_flight_ops)):
                return wait(timeout)
            first = time.monotonic_ns()
            result = wait(timeout)
            waits.append((first, time.monotonic_ns()))
            return result

        progress._wait_for_work = lambda timeout: observe(wake_wait, timeout)
        progress_module.time = SimpleNamespace(**{**vars(time), "sleep": lambda timeout: observe(time.sleep, timeout)})
        try:
            later_submits = [offer for _ in range(waves) for offer in run_wave(gaps)[1][1:]]
        finally:
            progress._wait_for_work, progress_module.time = wake_wait, normal_time
        return {"samples": measurements, "witness": {"targetActiveWaits": len(waits),
                "laterOffers": len(later_submits),
                "laterOffersDuringActiveWait": sum(any(a <= offer < b for a, b in waits) for offer in later_submits)},
                "nixlVersion": version("nixl"), "verifiedPayloadSha256": expected}
    finally:
        try:
            api.close()
        finally:
            source.close()


def summarize(treatments):
    def p95(samples):
        later = sorted(value for wave in samples for value in wave["completionNs"][1:] or wave["completionNs"])
        return later[math.ceil(.95 * len(later)) - 1]

    result = {}
    for profile in ("isolated", "staggered"):
        for constraint, reducer in (("laterCompletionP95Ns", p95),
                                    ("progressCpuNsPerWave", lambda waves: median(w["progressCpuNs"] for w in waves))):
            pairs = [[reducer(entry["stock"]["samples"][profile]), reducer(entry["other"]["samples"][profile])]
                     for entry in treatments]
            result.setdefault(profile, {})[constraint] = {
                "stock": median(a for a, _ in pairs), "other": median(b for _, b in pairs),
                "medianPairedPercent": median((b / a - 1) * 100 for a, b in pairs),
                "pairs": pairs,
            }
    return result


def check_archive(path):
    """Recalculate the claim from the saved pairs and confirm native path engagement."""
    runs = json.loads(gzip.decompress(path.read_bytes()))
    if set(runs) != {"primary", "repeat"} or set(runs["primary"]["cpus"]) & set(runs["repeat"]["cpus"]):
        raise ValueError("Expected primary and repeat on distinct cores")
    first = runs["primary"]
    checked = {}
    payloads = set()
    for name, run in runs.items():
        if (run["schemaVersion"] != 1 or run["kind"] != "kvcr-active-wake-native"
                or run["sources"] != first["sources"] or run["sources"]["stock"]["revision"] != STOCK_REVISION
                or (run["rowBytes"], run["rows"], run["waves"], run["pairsPerComparison"])
                != (ROW_BYTES, first["rows"], first["waves"], first["pairsPerComparison"])):
            raise ValueError("The native repeat changed source, workload, or sample size")
        summary = {mode: summarize(pairs) for mode, pairs in run["trials"].items()}
        if summary != run["summary"]:
            raise ValueError("Native timings disagree with their summary")
        verified, overlapping, later_offers = 0, 0, 0
        for mode, pairs in run["trials"].items():
            if len(pairs) < 2 or len(pairs) != run["pairsPerComparison"] or len(pairs) % 2:
                raise ValueError("Expected an even, matched pair count")
            for index, pair in enumerate(pairs):
                order = ["stock", "other"] if index % 2 == 0 else ["other", "stock"]
                if pair["order"] != order:
                    raise ValueError("Mismatched trial order")
                for arm in (pair["stock"], pair["other"]):
                    payloads.add((arm["verifiedPayloadSha256"], arm["nixlVersion"]))
                    witness = arm["witness"]
                    if (not 0 <= witness["laterOffersDuringActiveWait"] <= witness["laterOffers"]
                            or witness["laterOffers"] != 3 * run["waves"] or witness["targetActiveWaits"] == 0):
                        raise ValueError("Active wait witness is incomplete")
                    if mode == "crossover":
                        overlapping += witness["laterOffersDuringActiveWait"]
                        later_offers += witness["laterOffers"]
                    for profile, depth in (("isolated", 1), ("staggered", 4)):
                        waves = arm["samples"][profile]
                        if len(waves) != run["waves"] or any(
                            len(wave["completionNs"]) != depth or min(wave["completionNs"]) <= 0
                            or len(wave["offerOffsetsNs"]) != depth or wave["progressCpuNs"] <= 0
                            or wave["peerTransfers"] != depth or not 1 <= wave["outstandingPeak"] <= depth
                            for wave in waves
                        ):
                            raise ValueError("Expected one verified peer transfer for every native offer")
                        verified += depth * len(waves)
        if set(summary) != {"stockControl", "crossover"} or overlapping == 0:
            raise ValueError("Matched controls or path engagement are missing")
        later = summary["crossover"]["staggered"]["laterCompletionP95Ns"]
        control = summary["stockControl"]["staggered"]["laterCompletionP95Ns"]["medianPairedPercent"]
        isolated = summary["crossover"]["isolated"]["laterCompletionP95Ns"]["medianPairedPercent"]
        isolated_control = summary["stockControl"]["isolated"]["laterCompletionP95Ns"]["medianPairedPercent"]
        cpu = summary["crossover"]["staggered"]["progressCpuNsPerWave"]["medianPairedPercent"]
        checked[name] = {"stockP95Ns": later["stock"], "candidateP95Ns": later["other"],
                         "p95PairedPercent": later["medianPairedPercent"], "controlPairedPercent": control,
                         "isolatedPairedPercent": isolated, "isolatedControlPairedPercent": isolated_control,
                         "progressCpuPairedPercent": cpu, "overlappingLaterOffers": overlapping,
                         "witnessLaterOffers": later_offers, "verifiedDeliveries": verified,
                         "advances": (later["medianPairedPercent"] <= -5 and later["medianPairedPercent"] < -abs(control)
                                      and isolated <= max(5, abs(isolated_control)) and cpu <= 5)}
    if len(payloads) != 1:
        raise ValueError("Payload or transport version changed across arms")
    return {"runs": checked, "sources": first["sources"],
            "advances": all(trial["advances"] for trial in checked.values()),
            "pairsPerComparison": first["pairsPerComparison"], "rows": first["rows"], "rowBytes": ROW_BYTES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--cpus", type=int, nargs=3, required=True, metavar=("CALLER", "SOURCE", "TARGET"))
    parser.add_argument("--rows", type=int, choices=(4, 12, 16), default=4)
    parser.add_argument("--waves", type=int, default=16)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stock = args.stock.resolve(strict=True)
    if len(set(args.cpus)) != 3 or not set(args.cpus) <= os.sched_getaffinity(0) or args.waves < 5:
        parser.error("Use three distinct available CPUs and at least five waves")
    if args.candidate is None:
        print(PREFIX + json.dumps(workload(stock, args.cpus, args.rows, args.waves)), flush=True)
        return
    if args.output is None or args.pairs < 2 or args.pairs % 2:
        parser.error("Comparisons require an output and an even number of pairs")
    candidate = args.candidate.resolve(strict=True)
    sources = {name: identity(repo) for name, repo in (("stock", stock), ("candidate", candidate))}
    if (sources["stock"]["revision"] != STOCK_REVISION or git(candidate, "rev-parse", "HEAD^") != STOCK_REVISION
            or set(git(candidate, "diff", "--name-only", STOCK_REVISION).splitlines()) != {str(SOURCE), UNIT_TEST}):
        raise ValueError("Expected only the active wait change against the pinned stock checkout")

    def sample(repo):
        env = dict(os.environ, UCX_TLS="self,tcp")
        output = subprocess.check_output([sys.executable, "-B", "-m", "experiments.kvcr_active_wake_native", str(repo),
                                          "--cpus", *map(str, args.cpus), "--rows", str(args.rows), "--waves", str(args.waves)],
                                         env=env, text=True, timeout=25)
        line, = (line.removeprefix(PREFIX) for line in output.splitlines() if line.startswith(PREFIX))
        return json.loads(line)

    trials = {"stockControl": [], "crossover": []}
    for index in range(args.pairs):
        order = ("stock", "other") if index % 2 == 0 else ("other", "stock")
        for mode in (trials if index % 4 in (0, 3) else reversed(trials)):
            arms = {arm: sample(candidate if arm == "other" and mode == "crossover" else stock) for arm in order}
            trials[mode].append({"order": order, **arms})
    if len({(arm["verifiedPayloadSha256"], arm["nixlVersion"]) for pairs in trials.values()
            for row in pairs for arm in (row["stock"], row["other"])}) != 1:
        raise ValueError("Actual payload or NIXL version changed across arms")
    args.output.write_text(json.dumps({"schemaVersion": 1, "kind": "kvcr-active-wake-native", "sources": sources,
                                      "cpus": args.cpus, "architecture": platform.machine(), "rowBytes": ROW_BYTES,
                                      "rows": args.rows, "waves": args.waves, "pairsPerComparison": args.pairs,
                                      "summary": {kind: summarize(rows) for kind, rows in trials.items()}, "trials": trials}) + "\n")


if __name__ == "__main__":
    main()
