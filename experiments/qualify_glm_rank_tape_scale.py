"""Compare the c640 rank-timing collector on journals sized by its archived iteration log."""

import argparse
from hashlib import sha256
import importlib.util
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import resource
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from dynosim.capture import json_bytes
from .audit_glm_c640 import sha256 as file_sha256
from .glm_first_token_rank_tape import ROW, WORLD


REFERENCE = Path(__file__).with_name("results") / "glm53-c640-serving-trace-tail.json"
COLLECTOR = Path(__file__).with_name("glm_first_token_rank_tape.py")
OLD = "c287f3b"
ITERATION = re.compile(r"\[metrics\]\[RANK (\d+)\] iter = (\d+), global_rank = (\d+)")


def iteration_count(decode):
    expected = json.loads(REFERENCE.read_bytes())["inputSha256"]["decode_log"]
    if file_sha256(decode) != expected:
        raise ValueError("expected the archived c640 decode executor log")
    highest = {}
    with decode.open(errors="replace") as stream:
        for line in stream:
            if marker := ITERATION.search(line):
                rank, iteration, global_rank = map(int, marker.groups())
                if rank != global_rank:
                    raise ValueError("the sampled iteration is from another rank group")
                highest[rank] = max(highest.get(rank, 0), iteration)
    if set(highest) != {0, 8, 16, 24} or len(set(highest.values())) != 1:
        raise ValueError("the sampled decode ranks do not agree on the archived iteration range")
    return highest


def generate(directory, iterations, targets):
    files = {}
    missing, wrong_iteration = sorted(targets)[-2:]
    for rank in range(WORLD):
        files[rank] = name = f"rank-{rank:02}.bin"
        with (directory / name).open("wb", buffering=65_536) as stream:
            for ordinal in range(1, iterations + 1):
                if rank == WORLD - 1 and ordinal == missing[0]:
                    continue
                iteration = ordinal + int(rank == WORLD - 1 and ordinal == wrong_iteration[0])
                wait = 1000 + (31 * ordinal + 107 * rank) % 1_000_000
                stream.write(ROW.pack(ordinal, iteration, wait))
            if rank == WORLD - 1:
                stream.write(b"partial")
    return files, {missing, wrong_iteration}


def run_collector(path, directory, files, targets, absent, channel):
    spec = importlib.util.spec_from_file_location("measured_rank_collector", path)
    implementation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(implementation)
    start = perf_counter_ns()
    cpu = process_time_ns()
    joined, files_read = implementation.join_rank_tapes(directory, files, targets)
    timing = {"wallNs": perf_counter_ns() - start, "cpuNs": process_time_ns() - cpu,
              "peakRssKiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    if set(joined) != targets - absent or set(files_read) != set(files.values()):
        raise ValueError("archive-sized tapes credited a missing rank or changed an iteration join")
    digest = sha256()
    for (ordinal, iteration), waits in sorted(joined.items()):
        digest.update(ROW.pack(ordinal, iteration, len(waits)))
        for rank, wait in enumerate(waits):
            if wait != 1000 + (31 * ordinal + 107 * rank) % 1_000_000:
                raise ValueError("the collector changed a recorded rank duration")
            digest.update(ROW.pack(ordinal, rank, wait))
    channel.send({**timing, "matchedVectors": len(joined), "inputSha256": files_read, "joinedSha256": digest.hexdigest()})
    channel.close()


def qualify(decode):
    highest = iteration_count(decode)
    iterations = highest[0]
    offers = json.loads(REFERENCE.read_bytes())["leanVerdict"]["details"]["profiledRequests"]
    if not 2 <= offers <= iterations:
        raise ValueError("the archive must provide enough iterations for the full profiled target population")
    targets = {(ordinal, ordinal) for ordinal in (1 + index * iterations // offers for index in range(offers))}
    samples = {"stock": [], "dense": []}
    spawn = get_context("spawn")
    with TemporaryDirectory(prefix="dyno-glm-rank-scale-") as temporary:
        directory = Path(temporary)
        stock = directory / "stock.py"
        stock.write_bytes(subprocess.check_output(["git", "show", f"{OLD}:experiments/{COLLECTOR.name}"]))
        files, absent = generate(directory, iterations, targets)
        disk_bytes = sum((directory / name).stat().st_size for name in files.values())
        for order in (("stock", "dense"), ("dense", "stock"), ("stock", "dense")):
            for arm in order:
                receiver, sender = spawn.Pipe(duplex=False)
                child = spawn.Process(target=run_collector, args=(stock if arm == "stock" else COLLECTOR,
                                                                  directory, files, targets, absent, sender))
                child.start()
                sender.close()
                try:
                    if not receiver.poll(120):
                        raise RuntimeError(f"the {arm} collector did not finish")
                    samples[arm].append(receiver.recv())
                finally:
                    receiver.close()
                    child.join(timeout=10)
                    if child.is_alive():
                        child.terminate()
                        child.join(timeout=10)
                if child.exitcode != 0:
                    raise RuntimeError(f"the {arm} collector failed")
    validation = {key: samples["stock"][0][key] for key in ("matchedVectors", "inputSha256", "joinedSha256")}
    if any(sample[key] != value for runs in samples.values() for sample in runs for key, value in validation.items()):
        raise ValueError("the measured collectors did not produce exactly the same archive-sized observations")
    fields = ("wallNs", "cpuNs", "peakRssKiB")
    return {"schemaVersion": 1, "kind": "glm-c640-rank-tape-scale", "archivedSlurmJobId": "48819",
            "measurementScope": "Matched desk CPU runs on synthetic rank tapes sized by the real archived decode iteration log",
            "decodeLogSha256": file_sha256(decode), "sampledIterationMaximaByRank": highest, "targetVectors": offers,
            "cpuAffinity": sorted(os.sched_getaffinity(0)),
            "tapeBytes": disk_bytes, "stockRevision": OLD, "candidateSourceSha256": file_sha256(COLLECTOR),
            "missingRankAndWrongIterationUncredited": True, **validation,
            "timings": {arm: [{field: row[field] for field in fields} for row in runs] for arm, runs in samples.items()},
            "median": {arm: {field: median(row[field] for row in runs) for field in fields} for arm, runs in samples.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.decode_log)))


if __name__ == "__main__":
    main()
