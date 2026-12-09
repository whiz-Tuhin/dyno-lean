"""Run or verify balanced KVCR POSIX coalescing comparisons."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile

from .generated_kvcr_journal import DEFAULT_LEAN, KVCR_REVISION, write_json

KIND = "kvcr-g3-posix-coalesce"
FIXTURES = ("dense", "striped", "fragmented", "single")


def p95(values):
    return sorted(values)[(len(values) * 95 + 99) // 100 - 1]


def statistics_for(arms, group):
    stats = {}
    for title, quantile in (("P50NS", statistics.median), ("P95NS", p95)):
        paired_values = []
        for pair in group["pairs"]:
            before, after = [arms[index]["rounds"][0] for index in pair]
            paired_values.append([quantile(arm["timesNs"]) for arm in (before, after)])
        changes = [100 * (after / before - 1) for before, after in paired_values]
        stats[f"median{title}"] = [statistics.median(values) for values in zip(*paired_values)]
        stats[f"pairedPercent{title}"] = changes
        stats[f"medianPairedPercent{title}"] = statistics.median(changes)
    return stats


def verify_capture(path):
    verdict = json.loads(subprocess.check_output(
        [DEFAULT_LEAN, "check-kvcr-posix-coalesce", path], timeout=30))
    capture = json.loads(path.read_bytes())
    if (capture["baseRevision"] != KVCR_REVISION or capture["mount"]["fstype"] != "ext4"
            or not capture["deviceChain"][-1].startswith("nvme")):
        raise ValueError("Expected the pinned stock tree and an ext4 mount on NVMe")
    sources = {}
    for variant in ("stock", "candidate"):
        hashes = {arm["sourceSha256"] for arm in capture["arms"] if arm["variant"] == variant}
        [sources[variant]] = hashes
    if sources["stock"] == sources["candidate"]:
        raise ValueError("Stock and candidate must be distinct")
    comparisons = []
    for group in capture["comparisons"]:
        stats = statistics_for(capture["arms"], group)
        if any(group[key] != value for key, value in stats.items()):
            raise ValueError("Published quantile summary differs from the timed samples")
        comparisons.append({key: group[key] for key in ("case", "repeat", "comparison", "cpus",
                                                        "medianP50NS", "medianP95NS",
                                                        "medianPairedPercentP50NS", "medianPairedPercentP95NS")})
    mixed = capture["arms"][0]["localKeys"] == 1
    scope = ("public KVCR delivery joining native UCX DRAM and NIXL POSIX NVMe"
             if mixed else "public KVCR delivery to host memory using native NIXL POSIX NVMe")
    return {"kind": KIND, "schemaVersion": 1, "baseRevision": capture["baseRevision"],
            "sourceSha256": sources, "storageModel": capture["storageModel"],
            "scope": f"{scope}, one outstanding delivery",
            "leanVerdict": verdict, "comparisons": comparisons}


def archive(capture, summary, raw):
    recorded = verify_capture(capture)
    compressed = gzip.compress(capture.read_bytes(), compresslevel=9, mtime=0)
    raw.write_bytes(compressed)
    write_json(summary, {**recorded, "rawSha256": hashlib.sha256(compressed).hexdigest()})


def verify_archive(summary, raw):
    stored = json.loads(summary.read_bytes())
    compressed = raw.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != stored["rawSha256"]:
        raise ValueError("The archived POSIX receipts changed")
    with tempfile.TemporaryDirectory(prefix="kvcr-posix-coalesce-check-") as directory:
        path = Path(directory) / "raw.json"
        path.write_bytes(gzip.decompress(compressed))
        actual = verify_capture(path)
    if {key: stored[key] for key in actual} != actual:
        raise ValueError("The archived POSIX summary differs from its receipts")
    return actual


def backing_device(path):
    [mount] = json.loads(subprocess.check_output(
        ["findmnt", "-J", "-T", path, "-o", "SOURCE,TARGET,FSTYPE,MAJ:MIN"], text=True
    ))["filesystems"]
    node = (Path("/sys/dev/block") / mount["maj:min"]).resolve(strict=True)
    chain = []
    while True:
        chain.append(node.name)
        slaves = list((node / "slaves").iterdir()) if (node / "slaves").is_dir() else []
        if slaves:
            [slave] = slaves
            node = slave.resolve(strict=True)
        elif (node / "partition").exists():
            node = node.parent
        else:
            break
    if mount["fstype"] != "ext4" or not node.name.startswith("nvme"):
        raise ValueError("Run this comparison on ext4 with one backing NVMe device")
    return mount, chain, (node / "device/model").read_text().strip()


def run(args):
    mount, chain, device = backing_device(args.storage)
    arms, comparisons = [], []
    trial = Path(__file__).with_name("kvcr_g3_posix_coalesce_trial.py")
    checkouts = {"stock": args.stock.resolve(), "candidate": args.candidate.resolve()}
    revision = subprocess.check_output(["git", "-C", checkouts["stock"], "rev-parse", "HEAD"], text=True).strip()
    if revision != KVCR_REVISION:
        raise ValueError("The stock checkout is at a different KVCR revision")
    subprocess.run(["git", "-C", checkouts["stock"], "diff", "--quiet", revision,
                    "--", "src", "uv.lock", "pyproject.toml"], check=True)
    subprocess.run(["git", "-C", checkouts["candidate"], "diff", "--quiet", revision,
                    "--", "src", "uv.lock", "pyproject.toml", ":(exclude)src/kvcr/backends/local_disk.py"], check=True)
    cpu_sets = (args.cpus,) if args.mixed else (args.cpus, args.repeat_cpus)
    fixtures = ("dense",) if args.mixed else FIXTURES
    mode_args = ["--mixed"] if args.mixed else []
    with tempfile.TemporaryDirectory(prefix="kvcr-posix-coalesce-arms-") as directory:
        output = Path(directory) / "trial.json"
        for repeat, cpus in enumerate(cpu_sets):
            for fixture in fixtures:
                for comparison in ("aa", "ab"):
                    group = {"repeat": repeat, "case": fixture, "comparison": comparison, "cpus": cpus, "pairs": []}
                    for pair in range(4):
                        indices = [0, 0]
                        order = (0, 1) if pair % 2 == 0 else (1, 0)
                        for position, arm in enumerate(order):
                            variant = "candidate" if comparison == "ab" and arm == 1 else "stock"
                            subprocess.run([sys.executable, "-B", trial, checkouts[variant], args.storage, output,
                                            "--case", fixture, "--rounds", "1", "--trials", "40",
                                            "--cpus", *map(str, cpus), *mode_args], check=True, timeout=30)
                            indices[arm] = len(arms)
                            arms.append({**json.loads(output.read_bytes()), "repeat": repeat, "cpus": cpus,
                                         "comparison": comparison, "variant": variant, "arm": arm,
                                         "pair": pair, "position": position})
                        group["pairs"].append(indices)
                    comparisons.append({**group, **statistics_for(arms, group)})
    write_json(args.output, {"schemaVersion": 1, "baseRevision": revision, "processor": platform.machine(),
                             "mount": mount, "deviceChain": chain, "storageModel": device,
                             "comparisons": comparisons, "arms": arms})
    print(json.dumps(verify_capture(args.output)["leanVerdict"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    benchmark = sub.add_parser("run")
    for name in ("stock", "candidate", "storage", "output"):
        benchmark.add_argument(name, type=Path)
    benchmark.add_argument("--cpus", nargs=3, type=int, required=True)
    benchmark.add_argument("--repeat-cpus", nargs=3, type=int)
    benchmark.add_argument("--mixed", action="store_true", help="Join one local G2 key with four dense disk keys")
    pack = sub.add_parser("archive")
    pack.add_argument("capture", type=Path)
    pack.add_argument("summary", type=Path)
    pack.add_argument("raw", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        if not args.mixed and args.repeat_cpus is None:
            benchmark.error("--repeat-cpus is required for the four-layout comparison")
        run(args)
    else:
        archive(args.capture, args.summary, args.raw)


if __name__ == "__main__":
    main()
