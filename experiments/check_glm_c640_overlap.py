"""Qualify measured-window GLM pool engagement before comparing serving metrics."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

from dynosim.capture import json_bytes
from .audit_glm_c640 import ANSI, POOL_STATS
from .check_glm_pair_witness import LEAN, check_witness
from .prepare_glm_c640_overlap import MODES
from .prepare_glm_rubin_overlap import ALLOCATION as RUBIN_ALLOCATION, PACKET_KIND as RUBIN_KIND, TRACE_SCOPE
from .stage_glm_peer_overlap import ADAPTER, MOVER, WITNESS_MARKER


IMPORT = "DYNO_LEAN_GLM_IMPORT "
PAIR_COUNT = re.compile(r"\| overlapped_peer_pairs=(\d+)\b")
RUBIN_POOL_STATS = re.compile(r"^\[([^\]]+)\].*?\[RANK (\d+)\] KV pool stats:.*?\| loads n=(\d+) failed=(\d+) gib=")
MODULES = {"kv_pool.mover.nixl": MOVER, "tensorrt_llm._torch.pyexecutor.kv_pool_adapter": ADAPTER}


def readback(log, job, mode, overlay, start, end, *, rubin=False, witness_stride=None):
    process_modules = defaultdict(set)
    hostnames = set()
    previous = {}
    totals = {}
    witnesses = []
    windows = defaultdict(list)
    prefix = f"{TRACE_SCOPE if rubin else 'glm-c640-overlap'}/{job}/"
    pool_stats = RUBIN_POOL_STATS if rubin else POOL_STATS
    with log.open(errors="replace") as stream:
        for raw in stream:
            line = ANSI.sub("", raw)
            if IMPORT in line:
                row = json.loads(line.split(IMPORT, 1)[1])
                if (row["module"] not in MODULES or row["sha256"] != overlay[MODULES[row["module"]]]
                        or row.get("overlapMode") != mode or not row["scope"].startswith(prefix)):
                    raise ValueError(f"import identity or treatment drift in {log.name}")
                hostnames.add(row["scope"][len(prefix):])
                process_modules[row["pid"]].add(row["module"])
            if witness_stride is not None and WITNESS_MARKER in line:
                if line.lstrip().startswith("{"):
                    line = json.loads(line).get("message", "")
                if WITNESS_MARKER in line:
                    row = json.JSONDecoder().raw_decode(line.split(WITNESS_MARKER, 1)[1])[0]
                    if (row["jobId"] != job or row["schemaVersion"] != 1 or row["nativeId"] % witness_stride
                            or type(row["exportedUnixNs"]) is not int):
                        raise ValueError(f"unexpected sample or identity in {log.name}")
                    witnesses.append(row)
            stats = pool_stats.search(line)
            if not stats:
                continue
            stamp, rank, loads, failed = stats.groups()[:4]
            at = datetime.strptime(stamp, "%m/%d/%Y-%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            rank = int(rank)
            before = previous.get(rank)
            previous[rank] = at
            # Log timestamps have one-second resolution. Keep intervals entirely inside the client window.
            if before is None or not start + 1 <= before < at <= end - 1:
                continue
            pairs = PAIR_COUNT.search(line)
            if pairs is None:
                raise ValueError(f"missing pool-overlap counter in {log.name} rank {rank}")
            counts = totals.setdefault(rank, {"windows": 0, "loads": 0, "failed": 0, "overlapPairs": 0})
            counts["windows"] += 1
            counts["loads"] += int(loads)
            counts["failed"] += int(failed)
            counts["overlapPairs"] += int(pairs[1])
            if witness_stride is not None:
                windows[rank].append((before, at))
    loaded_processes = sum(modules == set(MODULES) for modules in process_modules.values())
    if (len(hostnames) != 1 or not all(hostnames) or loaded_processes < 4
            or set(totals) != set(range(4)) or any(r["loads"] <= 0 for r in totals.values())):
        raise ValueError(f"expected both modules and measured load activity across four ranks in {log.name}")
    if mode == 0 and any(rank["overlapPairs"] for rank in totals.values()):
        raise ValueError(f"serial control exercised the overlap path in {log.name}")
    if witness_stride is not None:
        if any(row["hostname"] not in hostnames or process_modules[row["pid"]] != set(MODULES) for row in witnesses):
            raise ValueError(f"a sample does not belong to an imported prefill process in {log.name}")
        witnesses = [row for row in witnesses if any(
            (begin + 1) * 1_000_000_000 <= row["exportedUnixNs"] < finish * 1_000_000_000
            for begin, finish in windows[row["rank"]])]
        if {row["rank"] for row in witnesses} != set(totals):
            raise ValueError(f"the sampled reads do not cover the logged prefill ranks in {log.name}")
        for rank, counts in totals.items():
            sampled = [row for row in witnesses if row["rank"] == rank]
            if len(sampled) > counts["loads"] or sum(len(row["pairs"]) for row in sampled) > counts["overlapPairs"]:
                raise ValueError(f"the sampled read and pair counts exceed the recorded totals in {log.name}")
    return next(iter(hostnames)), {"completeOverlayImports": loaded_processes, "ranks": totals}, witnesses


def qualify(packet, arm, job, window, logs, *, lean=LEAN):
    if not re.fullmatch(r"\d+", job):
        raise ValueError("expected a numeric Slurm job ID")
    manifest = json.loads((packet / "packet.json").read_bytes())
    raw_overlay = (packet / "overlay/manifest.json").read_bytes()
    rubin = manifest["kind"] == RUBIN_KIND
    if (manifest["kind"] not in ("glm-c640-overlap-serving-packet", RUBIN_KIND)
            or sha256(raw_overlay).hexdigest() != manifest["fileSha256"]["overlay/manifest.json"]):
        raise ValueError("overlay manifest differs from the sealed serving packet")
    if rubin and (manifest["allocation"] != RUBIN_ALLOCATION or manifest["traceScope"] != TRACE_SCOPE):
        raise ValueError("unexpected GLM Rubin overlap allocation or scope")
    stride = manifest.get("pairWitnessStride")
    if stride is not None and ((rubin and "rheaEngineBuild" not in manifest) or type(stride) is not int or stride <= 0):
        raise ValueError("unexpected peer witness sampling manifest")
    concurrency, prefill = (504, 3) if rubin else (640, 4)
    report = json.loads(window.read_bytes())
    start, end = report["benchmark_start_time_unix"], report["benchmark_end_time_unix"]
    if report["max_concurrency"] != concurrency or report["completed"] <= 0 or end <= start:
        raise ValueError(f"expected a complete measured AgentX c{concurrency} window")
    overlay = json.loads(raw_overlay)["overlaySha256"]
    mode = int(MODES[arm])
    entries = [readback(log, job, mode, overlay, start, end, rubin=rubin, witness_stride=stride) for log in logs]
    hosts = {host: stats for host, stats, _ in entries}
    if len(logs) != prefill or len(hosts) != prefill:
        raise ValueError(f"expected {prefill} different physical prefill workers")
    submitted = sum(rank["overlapPairs"] for host in hosts.values() for rank in host["ranks"].values())
    witness = check_witness([row for _, _, rows in entries for row in rows], mode, lean) if stride is not None else None
    pairs = witness["observedPendingPairs"] if witness is not None else submitted
    if mode and not pairs:
        raise ValueError("the overlap path never engaged during the measured window")
    return {"schemaVersion": 1, "kind": f"glm-{'rubin-' if rubin else ''}c{concurrency}-overlap-arm-readback",
            "arm": arm, "slurmJobId": job,
            "overlayManifestSha256": sha256(raw_overlay).hexdigest(), "overlapMode": mode,
            "measuredWindowSha256": sha256(window.read_bytes()).hexdigest(), "measuredLoadsByHost": hosts,
            "overlappedPeerPairs": pairs, "measurementScope": "prefill runtime and engagement",
            **({"pairWitness": witness, "reportedPairedSubmissions": submitted} if witness is not None else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "window", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=MODES, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--prefill-log", type=Path, action="append", required=True)
    args = parser.parse_args()
    result = qualify(args.packet, args.arm, args.job, args.window, args.prefill_log)
    args.output.write_bytes(json_bytes(result))


if __name__ == "__main__":
    main()
