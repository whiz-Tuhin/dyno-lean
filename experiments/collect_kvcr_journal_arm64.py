"""Verify the sealed Rubin ARM64 KVCR recovery crossover before publishing it."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median
import subprocess
import tarfile

from .campaign_loop import now, write_json
from .collect_rubin_fixed_seed import TERMINAL
from .kvcr_journal_bench import GUARD_FILE, JOURNAL_FILE, STOCK_REVISION


ROOT = Path(__file__).resolve().parents[1]
X86 = ROOT / "experiments/results/kvcr-journal-single-view.json"
TREATMENT = "50a18597b5254e511ba8d222076178990882c089"
RUNS = ("aligned-stock-control", "aligned", "aligned-repeat", "plain")
FILES = {*(name + ".json" for name in RUNS), "stock-edge.json", "candidate-edge.json",
         "environment.json", "image.txt", "inputs.sha256"}
IMAGE_SHA256 = "129e810e29106f3466ccbaab3f5820f7f43d1e36303ed56a5813a0cfa5042caf"
TRACKER = "kvcr-journal-arm64"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_capture(directory: Path, input_digest: str) -> dict[str, bytes]:
    manifests = (directory / "results.sha256").read_text().splitlines()
    entries = [line.split("  ", 1) for line in manifests]
    require(len(entries) == len(FILES) and {name for _, name in entries} == FILES,
            "The cluster output manifest does not include the exact expected files")
    files = {name: (directory / name).read_bytes() for _, name in entries}
    require(all(sha256(files[name]).hexdigest() == digest for digest, name in entries),
            "A captured result differs from its cluster digest")
    require(sha256(files["inputs.sha256"]).hexdigest() == input_digest, "Run inputs differ from the submitted manifest")
    require(files["image.txt"].decode().strip() == IMAGE_SHA256, "Unexpected ARM64 container digest")
    return files


def check_capture(folder: Path, input_digest: str, job_id: str) -> dict:
    files = read_capture(folder, input_digest)
    environment = json.loads(files["environment.json"])
    require(environment["architecture"] == "aarch64" and environment["python"].startswith("3.12."),
            "Expected native ARM64 with Python 3.12")
    require(environment["dependencies"] == {"msgspec": "0.21.1", "nixl": "1.5.0", "nixl-cu13": "1.5.0",
                                           "pyzmq": "27.2.0"}
            and re.fullmatch(r"[0-9a-f]{64}", environment["bindingSha256"]), "Unexpected native dependencies")
    x86 = json.loads(X86.read_bytes())
    sources = x86["runs"]["aligned"]
    for arm, revision in (("stock", STOCK_REVISION), ("candidate", TREATMENT)):
        edge = json.loads(files[arm + "-edge.json"])
        previous = x86["nativeEdgeReplay"][arm]
        fingerprint = sources["baseline" if arm == "stock" else "candidate"]["sources"][JOURNAL_FILE]
        require((edge["architecture"], edge["checkoutCommit"], edge["sourceSha256"]) == ("aarch64", revision, fingerprint)
                and edge["mappings"] == previous["mappings"], f"Native {arm} edge checks diverged")
    runs = {}
    for name in RUNS:
        trial = json.loads(files[name + ".json"])
        a_a = name == "aligned-stock-control"
        aligned = name != "plain"
        expected_candidate = sources["baseline" if a_a else "candidate"]["sources"]
        require(trial["baseline"] == sources["baseline"]
                and trial["candidate"] == {"sources": expected_candidate,
                                           "revision": STOCK_REVISION if a_a else TREATMENT}
                and trial["baseline"]["sources"][GUARD_FILE] == trial["candidate"]["sources"][GUARD_FILE],
                f"{name} changed source or Guard")
        require(trial["mapping"] == ("AlignedSharedMapping" if aligned else "mmap")
                and trial["systemPageBytes"] == environment["pageBytes"]
                and trial["mappingBytes"] >= max(trial["journalBytes"], environment["pageBytes"]),
                f"{name} did not use the intended mapping")
        require(trial["frames"] == 8192 and trial["journalBytes"] == 16384 and trial["pairCount"] == 10
                and len(set(trial["cpus"])) == 2
                and set(trial["cpus"]) <= set(environment["physicalCpus"]), f"{name} had an unmatched workload")
        for workload in ("burstsOf64", "oneFrameAtATime"):
            metrics = trial[workload]
            pairs = metrics["pairsNsPerFrame"]
            require(len(pairs) == 10 and all(isfinite(a) and isfinite(b) and a > 0 and b > 0 for a, b in pairs),
                    f"{name} has incomplete or invalid timings")
            require(abs(metrics["stockMedianNsPerFrame"] - median(a for a, _ in pairs)) <= 0.02
                    and abs(metrics["candidateMedianNsPerFrame"] - median(b for _, b in pairs)) <= 0.02
                    and abs(metrics["medianPairedPercent"] - median((b / a - 1) * 100 for a, b in pairs)) <= 0.02,
                    f"{name} reported timing does not agree with the pairs")
        runs[name] = trial
    require(not set(runs["aligned"]["cpus"]) & set(runs["aligned-repeat"]["cpus"]),
            "The aligned holdout must use different cores")
    return {"schemaVersion": 1, "kind": "kvcr-journal-arm64", "architecture": "aarch64", "slurmJobId": job_id,
            "scope": "Vera Rubin ARM64 CPU and exact KVCR recovery fixture", "inputManifestSha256": input_digest,
            "clusterResultsManifestSha256": sha256((folder / "results.sha256").read_bytes()).hexdigest(),
            "environment": environment, "imageSha256": IMAGE_SHA256, "edgeParity": True, "runs": runs}


def collect(state: Path) -> None:
    tracker = state / f"{TRACKER}.json"
    if not tracker.is_file():
        return
    job = json.loads(tracker.read_bytes())
    if job.get("collection") != "pending":
        return
    job_id, input_digest = job["jobId"], job["inputManifestSha256"]
    require(re.fullmatch(r"\d+", job_id) and re.fullmatch(r"[a-f0-9]{64}", input_digest)
            and job["cluster"] == "Rhea", "Unexpected ARM64 scheduler observation identity")
    stage = f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-kvcr-arm64-{input_digest[:12]}/job-{job_id}"
    ssh = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ProxyCommand=/usr/bin/false", "rhea")
    query = f"sacct -X -j {job_id} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition"
    listing = subprocess.check_output([*ssh, query], timeout=15, text=True)
    matches = [line.split("|") for line in listing.splitlines() if line.startswith(job_id + "|")]
    if len(matches) != 1:
        return
    _, slurm, code, node, account, partition = matches[0]
    require((account, partition) == ("coreai_comparch_aarwlt", "backfill"),
            "ARM64 job used an unexpected account or partition")
    slurm = slurm.split()[0].rstrip("+")
    job.update(state=slurm, exitCode=code, node=node, updatedAt=now())
    if slurm in TERMINAL:
        output = state / TRACKER / job_id
        output.mkdir(parents=True, exist_ok=True)
        if slurm != "COMPLETED" or code != "0:0":
            job["collection"] = "job_failed"
        else:
            names = sorted(FILES | {"results.sha256"})
            packet = subprocess.check_output([*ssh, f"cd {stage} && tar cf - {' '.join(names)}"], timeout=25)
            with tarfile.open(fileobj=BytesIO(packet)) as archive:
                for filename in names:
                    member = archive.getmember(filename)
                    require(member.isfile() and member.size < 2**20, "Unexpected cluster artifact")
                    (output / filename).write_bytes(archive.extractfile(member).read())
            try:
                result = check_capture(output, input_digest, job_id)
            except (KeyError, ValueError, TypeError, OSError) as error:
                write_json(output / "failure.json", {"message": str(error)})
                job["collection"] = "check_failed"
            else:
                receipt = output / "result.json"
                write_json(receipt, result)
                job.update(collection="checked", resultSha256=sha256(receipt.read_bytes()).hexdigest())
    write_json(tracker, job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--input-manifest-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    if not re.fullmatch(r"[0-9]+", options.job_id):
        parser.error("expected a numeric Slurm job id")
    receipt = check_capture(options.folder, options.input_manifest_sha256, options.job_id)
    with options.output.open("x") as report:
        json.dump(receipt, report, indent=2, allow_nan=False)
        report.write("\n")


if __name__ == "__main__":
    main()
