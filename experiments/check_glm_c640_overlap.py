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
from .prepare_glm_c640_overlap import MODES
from .prepare_glm_rubin_overlap import ALLOCATION as RUBIN_ALLOCATION, PACKET_KIND as RUBIN_KIND, TRACE_SCOPE
from .stage_glm_peer_overlap import ADAPTER, MOVER


IMPORT = "DYNO_LEAN_GLM_IMPORT "
PAIR_COUNT = re.compile(r"\| overlapped_peer_pairs=(\d+)\b")
RUBIN_POOL_STATS = re.compile(r"^\[([^\]]+)\].*?\[RANK (\d+)\] KV pool stats:.*?\| loads n=(\d+) failed=(\d+) gib=")
MODULES = {"kv_pool.mover.nixl": MOVER, "tensorrt_llm._torch.pyexecutor.kv_pool_adapter": ADAPTER}


def readback(log, job, mode, overlay, start, end, *, rubin=False):
    process_modules = defaultdict(set)
    hostnames = set()
    previous = {}
    totals = {}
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
    loaded_processes = sum(modules == set(MODULES) for modules in process_modules.values())
    if (len(hostnames) != 1 or not all(hostnames) or loaded_processes < 4
            or set(totals) != set(range(4)) or any(r["loads"] <= 0 for r in totals.values())):
        raise ValueError(f"expected both modules and measured load activity across four ranks in {log.name}")
    if mode == 0 and any(rank["overlapPairs"] for rank in totals.values()):
        raise ValueError(f"serial control exercised the overlap path in {log.name}")
    return next(iter(hostnames)), {"completeOverlayImports": loaded_processes, "ranks": totals}


def qualify(packet, arm, job, window, logs):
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
    concurrency, prefill = (504, 3) if rubin else (640, 4)
    report = json.loads(window.read_bytes())
    start, end = report["benchmark_start_time_unix"], report["benchmark_end_time_unix"]
    if report["max_concurrency"] != concurrency or report["completed"] <= 0 or end <= start:
        raise ValueError(f"expected a complete measured AgentX c{concurrency} window")
    overlay = json.loads(raw_overlay)["overlaySha256"]
    mode = int(MODES[arm])
    hosts = dict(readback(log, job, mode, overlay, start, end, rubin=rubin) for log in logs)
    if len(logs) != prefill or len(hosts) != prefill:
        raise ValueError(f"expected {prefill} different physical prefill workers")
    pairs = sum(rank["overlapPairs"] for host in hosts.values() for rank in host["ranks"].values())
    if mode and not pairs:
        raise ValueError("the overlap path never engaged during the measured window")
    return {"schemaVersion": 1, "kind": f"glm-{'rubin-' if rubin else ''}c{concurrency}-overlap-arm-readback",
            "arm": arm, "slurmJobId": job,
            "overlayManifestSha256": sha256(raw_overlay).hexdigest(), "overlapMode": mode,
            "measuredWindowSha256": sha256(window.read_bytes()).hexdigest(), "measuredLoadsByHost": hosts,
            "overlappedPeerPairs": pairs, "measurementScope": "prefill runtime and engagement"}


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
