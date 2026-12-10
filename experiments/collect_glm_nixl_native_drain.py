"""Collect the short native NIXL lease-ordering job and check both arms with Lean."""

import argparse
from collections import Counter
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from time import sleep

from dynosim.capture import sha256
from .campaign_loop import DEFAULT_STATE, now, write_json
from .check_glm_pair_witness import check_witness
from .check_glm_prefill_trace import ROOT, verify
from .collect_rubin_fixed_seed import TERMINAL
from .qualify_glm_nixl_descriptor_drain import MOVER_SHA256, RUBIN_MOVER_SHA256, RUBIN_SOURCE_REVISION, pinned_sources


TRACKER = "glm-nixl-native-drain"
PEER_TRACKER = "glm-nixl-native-peer-overlap"
CROSS_HOST_TRACKER = "glm-nixl-cross-host-overlap"
POOL_TRACKER = "glm-nixl-native-pool-overlap"
WIDE_POOL_TRACKER = "glm-nixl-wide-pool-overlap"
POLL_TRACKER = "glm-nixl-pool-poll"
POLL_CONTENTION_TRACKER = "glm-nixl-pool-poll-contention"
RUBIN_PORT_TRACKER = "glm-nixl-rubin-source-overlap"
PAIR_WITNESS_TRACKER = "glm-nixl-native-pair-witness"
CONSUMER_TRACKER = "glm-nixl-native-consumer"
CONSUMER_REPEAT_TRACKER = "glm-nixl-native-consumer-repeat"
NATIVE_FILES = {TRACKER: "native-drain.json", PEER_TRACKER: "native-peer-overlap.json",
                CROSS_HOST_TRACKER: "native-cross-host-overlap.json", POOL_TRACKER: "native-pool-overlap.json",
                WIDE_POOL_TRACKER: "wide-pool-overlap.json", POLL_TRACKER: "pool-poll.json",
                POLL_CONTENTION_TRACKER: "pool-poll-contention.json", RUBIN_PORT_TRACKER: "rubin-source-overlap.json",
                PAIR_WITNESS_TRACKER: "pair-witness.json", CONSUMER_TRACKER: "consumer.json"}
RUBIN_NAMES = {"NVIDIA VR NVL72", "NVIDIA Vera Rubin NVL72"}


def qualified_inventory(record, gpus, required):
    inventory = list(csv.DictReader(StringIO(gpus), skipinitialspace=True))
    return (len(record["devices"]) == required and set(record["devices"]) <= RUBIN_NAMES
            and sum(row["name"] in RUBIN_NAMES and row["compute_cap"] == "10.7" for row in inventory) >= required
            and len({row["uuid"] for row in inventory}) == len(inventory))


def check_native(raw, gpus, stage, lean):
    record = json.loads(raw)
    stock, pool, candidate = pinned_sources(stage / "nixl.py", stage / "kv_pool_adapter.py")
    if (record["kind"] != TRACKER or record["schemaVersion"] != 1
            or record["tensorrtLlmVersion"] != "1.4.0rc5.dev202612011737"
            or not re.fullmatch(r"[0-9a-f]{64}", record["bindingSha256"])
            or [record[key] for key in ("stockMoverSha256", "adapterSha256", "candidateMoverSha256")]
            != [sha256(value) for value in (stock, pool, candidate)]
            or not qualified_inventory(record, gpus, 2)):
        raise ValueError("native fixture hardware, pinned source, or runtime identity differs")
    arms = record["results"]
    if arms["stock"]["success"]["events"] != arms["candidate"]["success"]["events"]:
        raise ValueError("the successful native transfer states differ")
    verdicts = {}
    for arm in ("stock", "candidate"):
        verdicts[arm] = {}
        for case in ("success", "descriptor-fails"):
            capture = arms[arm][case]
            expect_cleanup = arm == "stock" and case == "descriptor-fails"
            cleanup = capture["cleanup"]
            if (capture["bytePatternMatches"] is not True
                    or len(cleanup) != int(expect_cleanup)
                    or any(row["transfer"] != 1 or row["success"] is not True for row in cleanup)
                    or sum(row["event"] == "submitted" for row in capture["events"])
                    != (1 if case == "descriptor-fails" else 2)
                    or capture["events"][-1] != {"event": "published", "failed": case == "descriptor-fails"}):
                raise ValueError("the native test missed its intended failure or byte pattern")
            verdicts[arm][case] = verify(lean, capture["events"], "rejected" if expect_cleanup else "accepted",
                                         kind="kv-read-drain")
    return {**record, "leanVerdicts": verdicts}


def check_overlap(raw, gpus, stage, lean, kind=PEER_TRACKER, job_id=None, transport="rdma"):
    record = json.loads(raw)
    reference = json.loads((ROOT / "experiments/results/glm-nixl-native-drain-1523244.json").read_bytes())
    contention = kind == POLL_CONTENTION_TRACKER
    polling = kind in {POLL_TRACKER, POLL_CONTENTION_TRACKER}
    rubin_port = kind == RUBIN_PORT_TRACKER
    pair_witness = kind == PAIR_WITNESS_TRACKER
    consumer = kind == CONSUMER_TRACKER
    mover_digest = RUBIN_MOVER_SHA256 if rubin_port else MOVER_SHA256
    expected_devices = 4 if contention else 3
    if (record["kind"] != kind or record["schemaVersion"] != 1
            or record["tensorrtLlmVersion"] != reference["tensorrtLlmVersion"]
            or record["bindingSha256"] != reference["bindingSha256"]
            or record["moverSha256"] != mover_digest
            or sha256((stage / "nixl.py").read_bytes()) != mover_digest
            or not qualified_inventory(record, gpus, expected_devices)):
        raise ValueError("native peer overlap runtime, binding, mover or GPU inventory differs")
    if kind == CROSS_HOST_TRACKER and (record.get("hostCount") != 3 or record.get("batchJobId") != job_id
            or record.get("computeCapabilities") != [[10, 7]] * 3
            or record.get("transport", "rdma") != transport
            or record.get("ucxTls") != {"rdma": "rc", "tcp": "tcp"}[transport] + ",cuda_copy,cuda_ipc,self,sm"):
        raise ValueError("cross-host receipt lacks the sealed three-host Rubin or UCX identity")
    if rubin_port and record.get("engineSourceRevision") != RUBIN_SOURCE_REVISION:
        raise ValueError("the native pool receipt does not identify the Rubin AgentX engine source")
    if (polling or consumer or kind in (POOL_TRACKER, WIDE_POOL_TRACKER, RUBIN_PORT_TRACKER, PAIR_WITNESS_TRACKER)) and record.get("overlayManifestSha256") != sha256(
            (stage / "overlay/manifest.json").read_bytes()):
        raise ValueError("native pool receipt does not identify the submitted adapter and mover overlay")
    if consumer:
        with TemporaryDirectory(prefix="dyno-native-consumer-") as temp:
            path = Path(temp) / "consumer.json"
            path.write_bytes(raw)
            run = subprocess.run([str(lean), "check-native-consumer", str(path)], capture_output=True,
                                 text=True, timeout=30)
        verdict = json.loads(run.stdout)
        if run.returncode or verdict["reason"] != "native_gpu_consumer_pairs_checked":
            raise ValueError(f"Lean rejected the native GPU consumer comparison: {verdict['reason']}")
        return {**record, "cells": verdict["details"]["cells"], "timingGuardNs": verdict["details"]["timingGuardNs"],
                "rawSha256": sha256(raw)}
    cells = record.pop("cells")
    sizes = (1, 4, 16)
    if kind in (WIDE_POOL_TRACKER, RUBIN_PORT_TRACKER, PAIR_WITNESS_TRACKER):
        if record.get("regionsPerPeer") != 64:
            raise ValueError("wide-pool observations must use 64 descriptor regions per peer")
        sizes = (256, 1024) if pair_witness else (64, 256, 1024)
    if polling:
        if record.get("regionsPerPeer") != 1:
            raise ValueError("matched polling uses one descriptor region per peer")
        expected = [(16 << 20, None, None), (16 << 20, None, 64 << 20)] if contention else [
            (size << 20, None, None) for size in sizes]
        check_kind, reason = "native-pool-poll", "native_pool_poll_pair_checked"
    else:
        polls = (200,) if rubin_port or pair_witness else (0, 200)
        expected = [(size << 20, poll, None) for size in sizes for poll in polls]
        check_kind, reason = "native-peer-overlap", "native_peer_overlap_pair_checked"
    if [(cell["bytesPerPeer"], cell.get("pollUs"), cell.get("backgroundBytesPerPeer")) for cell in cells] != expected:
        raise ValueError("native peer overlap cells do not match the sealed comparison")
    if pair_witness:
        samples = record.pop("pairWitnesses")
        if set(samples) != {"serial", "overlap"}:
            raise ValueError("missing serial or native overlap samples")
        wanted = {mode: Counter() for mode in samples}
        for cell in cells:
            size = 2 * cell["bytesPerPeer"]
            for mode in wanted:
                wanted[mode][size] += 1  # Each cell warms both paths once.
            for order in (*cell["serialControl"], *cell["contrasts"]):
                for trial in order:
                    wanted[trial["mode"]][size] += 1
        record["pairWitness"] = {}
        for mode, rows in samples.items():
            if Counter(row["bytes"] for row in rows) != wanted[mode]:
                raise ValueError("the native witness missed part of the sealed benchmark")
            result = check_witness(rows, int(mode == "overlap"), lean)
            if result["pairedSubmissions"] != (len(rows) if mode == "overlap" else 0):
                raise ValueError("a native paired read did not match its treatment")
            record["pairWitness"][mode] = result
    verified = []
    with TemporaryDirectory(prefix="dyno-native-peer-overlap-") as temp:
        path = Path(temp) / "cell.json"
        for cell in cells:
            path.write_text(json.dumps({"kind": check_kind, "schemaVersion": 1, "cell": cell}))
            run = subprocess.run([str(lean), f"check-{check_kind}", str(path)], capture_output=True,
                                 text=True, timeout=30)
            verdict = json.loads(run.stdout)
            if run.returncode or verdict["reason"] != reason:
                raise ValueError("Lean rejected a native peer overlap comparison")
            result = verdict["details"]
            if kind in (CROSS_HOST_TRACKER, POOL_TRACKER, WIDE_POOL_TRACKER, RUBIN_PORT_TRACKER, PAIR_WITNESS_TRACKER) and any(
                    pair.get(key, 0) <= 0 for pair in result["contrasts"]
                    for key in ("serialCpuMedianNs", "overlapCpuMedianNs")):
                raise ValueError("native peer overlap CPU accounting is incomplete")
            verified.append(result if polling else {"pollUs": cell["pollUs"], **result})
    return {**record, "cells": verified, "rawSha256": sha256(raw)}


def collect(state=DEFAULT_STATE, name=TRACKER):
    repeat = name == CONSUMER_REPEAT_TRACKER
    native_kind = CONSUMER_TRACKER if repeat else name
    native_file = NATIVE_FILES[native_kind]
    tracker = state / f"{name}.json"
    job = json.loads(tracker.read_bytes())
    if job["collection"] != "pending":
        return job
    identifier, remote, cluster = job["jobId"], job["remoteStage"], job["cluster"]
    digest = job["inputsManifestSha256"]
    stage_name = "glm-c640-native-pair-witness" if name == PAIR_WITNESS_TRACKER else native_kind.replace("-nixl-", "-")
    if (cluster not in {"hecate", "rhea"} or not re.fullmatch(r"[0-9]+", identifier)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or remote != f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-{stage_name}-{digest[:12]}"):
        raise ValueError("unexpected native NIXL job identity")
    ssh = ("ssh", "-F", str(Path.home() / ".ssh/config"), "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
           "-o", "ProxyCommand=/usr/bin/false", cluster)
    raw = subprocess.check_output([*ssh,
        f"sacct -X -j {identifier} -n -P -o JobIDRaw,State,ExitCode,NodeList,Account,Partition,NNodes"], timeout=25, text=True)
    matching = [line.split("|") for line in raw.splitlines() if line.startswith(identifier + "|")]
    if len(matching) != 1:
        return job
    _, slurm, status, node, account, partition, nodes = matching[0]
    if (account, partition) != (job["account"], job["partition"]):
        raise ValueError("job ran on an unexpected account or partition")
    slurm = slurm.split()[0].rstrip("+")
    job.update(state=slurm, exitCode=status, node=node, updatedAt=now())
    if slurm in TERMINAL:
        directory = state / name / identifier
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        scratch = f"{remote}/job-{identifier}"
        if slurm != "COMPLETED" or status != "0:0":
            log = subprocess.check_output([*ssh,
                f"tail -n 80 {scratch}/{native_file.removesuffix('.json')}.log {remote}/slurm-{identifier}.log || true"],
                                          timeout=25, stderr=subprocess.DEVNULL)
            (directory / "error.log").write_bytes(log)
            job.update(collection="job_failed")
        else:
            files = (native_file, "gpus.csv", "inputs.sha256")
            data = subprocess.check_output([*ssh, f"cd {scratch} && tar -cf - {' '.join(files)}"], timeout=25)
            with tarfile.open(fileobj=BytesIO(data)) as archive:
                captured = {filename: archive.extractfile(filename).read() for filename in files}
            for filename, contents in captured.items():
                (directory / filename).write_bytes(contents)
            try:
                if sha256(captured["inputs.sha256"]) != digest:
                    raise ValueError("captured input manifest differs from the submitted digest")
                if int(nodes) != job.get("allocatedNodes", 1):
                    raise ValueError("measured allocation node count differs from the submitted job")
                if name == POLL_CONTENTION_TRACKER:
                    previous = json.loads((state / f"{POLL_TRACKER}.json").read_bytes())
                    if (previous["collection"], previous["jobId"]) != ("checked", job["referenceJobId"]) or (
                            previous["cluster"] == cluster and previous["node"] == node):
                        raise ValueError("polling holdout must use a different node from its checked reference job")
                if repeat:
                    previous = json.loads((state / f"{CONSUMER_TRACKER}.json").read_bytes())
                    if (previous["collection"], previous["jobId"], previous["inputsManifestSha256"], previous["cluster"]) != (
                            "checked", job["referenceJobId"], digest, cluster) or previous["node"] == node:
                        raise ValueError("the GPU consumer repeat must reuse the checked inputs on a different node")
                inputs = (captured[native_file], captured["gpus.csv"].decode(),
                          Path(job["stage"]), ROOT / ".lake/build/bin/dyno-lean")
                result = check_native(*inputs) if name == TRACKER else check_overlap(
                    *inputs, kind=native_kind, job_id=identifier, transport=job.get("transport", "rdma"))
                if name == POLL_CONTENTION_TRACKER or repeat:
                    result.update(referenceJobId=job["referenceJobId"], cluster=cluster, allocationNode=node)
                if repeat:
                    reference = state / CONSUMER_TRACKER / previous["jobId"]
                    reference_raw = (reference / "result.json").read_bytes()
                    if sha256(reference_raw) != previous["resultSha256"]:
                        raise ValueError("the checked first-tray receipt changed before the repeat")
                    reference_result = json.loads(reference_raw)
                    old_cells = {(cell["bytesPerPeer"], cell["gated"]): cell for cell in reference_result["cells"]}
                    new_cells = {(cell["bytesPerPeer"], cell["gated"]): cell for cell in result["cells"]}
                    if old_cells.keys() != new_cells.keys():
                        raise ValueError("the two trays did not execute the same four benchmark cells")
                    inventories = [csv.DictReader(StringIO(raw), skipinitialspace=True) for raw in (
                        (reference / "gpus.csv").read_text(), captured["gpus.csv"].decode())]
                    stock_uuids, repeat_uuids = ({row["uuid"] for row in inventory} for inventory in inventories)
                    if not stock_uuids or not repeat_uuids or stock_uuids & repeat_uuids:
                        raise ValueError("the native repeat did not use distinct GPUs from its reference")
                    replication = []
                    for (size, gated), repeated in sorted(new_cells.items()):
                        original = old_cells[size, gated]
                        ranges = []
                        for cell in (original, repeated):
                            gains = [pair["consumerGainNs"] for pair in cell["contrasts"]]
                            ranges.append([min(gains), max(gains)])
                        replication.append({"bytesPerPeer": size, "gated": gated, "consumerGainRangesNs": ranges,
                                            "quietGainClearedOnBoth": original["openStreamCarryThrough"]
                                            and repeated["openStreamCarryThrough"],
                                            "queuedReadGainClearedOnBoth": gated and original["readGainBeyondDrift"]
                                            and repeated["readGainBeyondDrift"]})
                    result["crossTray"] = replication
            except (KeyError, ValueError, TypeError, OSError) as error:
                write_json(directory / "failure.json", {"message": str(error)})
                job.update(collection="check_failed")
            else:
                path = directory / "result.json"
                write_json(path, {**result, "slurmJobId": identifier, "manifestSha256": digest})
                job.update(collection="checked", resultSha256=sha256(path.read_bytes()))
    write_json(tracker, job)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    tracks = parser.add_mutually_exclusive_group()
    tracks.add_argument("--peer-overlap", dest="track", action="store_const", const=PEER_TRACKER)
    tracks.add_argument("--cross-host", dest="track", action="store_const", const=CROSS_HOST_TRACKER)
    tracks.add_argument("--pool-overlap", dest="track", action="store_const", const=POOL_TRACKER)
    tracks.add_argument("--wide-pool", dest="track", action="store_const", const=WIDE_POOL_TRACKER)
    tracks.add_argument("--poll-pair", dest="track", action="store_const", const=POLL_TRACKER)
    tracks.add_argument("--poll-contention", dest="track", action="store_const", const=POLL_CONTENTION_TRACKER)
    tracks.add_argument("--rubin-port", dest="track", action="store_const", const=RUBIN_PORT_TRACKER)
    tracks.add_argument("--pair-witness", dest="track", action="store_const", const=PAIR_WITNESS_TRACKER)
    tracks.add_argument("--consumer", dest="track", action="store_const", const=CONSUMER_TRACKER)
    tracks.add_argument("--consumer-repeat", dest="track", action="store_const", const=CONSUMER_REPEAT_TRACKER)
    args = parser.parse_args()
    while True:
        try:
            job = collect(name=args.track or TRACKER)
            if not args.watch or job["collection"] != "pending":
                print(json.dumps({key: job[key] for key in ("jobId", "state", "collection")}))
                break
        except (OSError, subprocess.SubprocessError):
            if not args.watch:
                raise
        sleep(45)
