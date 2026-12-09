"""Seal the SGLang G3 reachability witness and matched 64-deep NVMe timings."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .archive_kvcr_g3_nvme_locality import (
    BASE_REVISION, CANDIDATE_SHA256, STOCK_SHA256, canonical_json, lean_verdict, paired_values,
    require, summarize_rows,
)
from .kvcr_sglang_g3_reachability import PINS, RUNTIME_SHA


def check(reachability, compressed, lean):
    observed = [(r["revision"], r["linkerSha256"], r["runtimeSha256"]) for r in reachability["rows"]]
    require(observed == [(revision, digest, RUNTIME_SHA) for revision, _, digest in PINS], "wrong_linker_pins")
    lines = gzip.decompress(compressed).splitlines()
    require(len(lines) == 2, "expected_primary_and_repeat")
    receipts = [json.loads(line) for line in lines]
    with TemporaryDirectory(prefix="dyno-lean-sglang-g3-") as directory:
        path = Path(directory) / "linker.json"
        path.write_text(canonical_json(reachability))
        verdict = json.loads(subprocess.check_output([lean, "check-kvcr-sglang-g3", path], timeout=15))
        require(verdict["status"] == "accepted" and not verdict["details"]["directEngineG3Qualified"], "incorrect_linker_scope")
        results = []
        used_cpus = set()
        latest_window = reachability["rows"][-1]["deliveryWindow"]
        for raw, receipt in zip(lines, receipts, strict=True):
            require((receipt["queueDepth"], receipt["pairCount"], receipt["keys"], receipt["callsPerArm"], receipt["slotOrder"])
                    == (latest_window, 8, 31, 256, "linear"), "timed_workload_changed")
            require(receipt["stockRevision"] == BASE_REVISION and receipt["sourceSha256"]
                    == {"stock": STOCK_SHA256, "candidate": CANDIDATE_SHA256}, "timed_source_changed")
            for key in ("nixlVersion", "python", "kernel", "storage", "backendOptions", "runnerSha256", "pageBytes", "stripes"):
                require(receipt[key] == receipts[0][key], f"repeat_changed_{key}")
            cpus = {receipt["callerCpu"], *receipt["workerCpuMask"]}
            require(len(cpus) == 3 and not (used_cpus & cpus), "repeat_reused_pinned_cores")
            used_cpus.update(cpus)
            checked = lean_verdict(lean, receipt, directory)
            summary = {}
            throughput = "verifiedBytesPerSecond"
            for comparison in ("AA", "AB"):
                pairs = [row for row in receipt["pairs"] if row["comparison"] == comparison]
                metrics = summarize_rows(pairs, receipt["bytesPerDelivery"])
                del metrics[throughput]["pairsFaster"]
                rates = [paired_values(pair, throughput, None, receipt["bytesPerDelivery"]) for pair in pairs]
                metrics[throughput]["pairsHigher"] = sum(other > stock for stock, other in rates)
                summary[comparison] = metrics
            results.append({"timingLedgerSha256": hashlib.sha256(raw).hexdigest(), "cpuIds": sorted(cpus),
                            "leanVerdict": checked, "metrics": summary})
    return {**reachability, "leanVerdict": verdict, "archiveSha256": hashlib.sha256(compressed).hexdigest(),
            "depthCrossovers": results,
            "verifiedDeliveries": sum(row["leanVerdict"]["details"]["deliveries"] for row in results),
            "physicalReadBytes": sum(row["leanVerdict"]["details"]["physicalReadBytes"] for row in results)}


def check_archive(result, archive, lean):
    receipt = json.loads(result.read_bytes())
    original = {key: receipt[key] for key in ("schemaVersion", "kind", "kvcrRevision", "backend", "destination", "rows")}
    require(check(original, archive.read_bytes(), lean) == receipt, "sglang_g3_archive_changed")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reachability", type=Path, required=True)
    parser.add_argument("--timings", type=Path, nargs=2, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    raw = [canonical_json(json.loads(path.read_bytes())) for path in args.timings]
    archive = gzip.compress(("\n".join(raw) + "\n").encode(), mtime=0)
    receipt = check(json.loads(args.reachability.read_bytes()), archive, args.lean)
    args.archive.write_bytes(archive)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
