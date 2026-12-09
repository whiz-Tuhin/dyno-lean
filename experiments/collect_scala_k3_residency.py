"""Collect and check the matched Kimi K3 mixed MLA residency run on Rhea."""

import argparse
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

from .campaign_loop import DEFAULT_STATE, ROOT, now, write_json
from .collect_scala_rubin_copy import TERMINAL_FAILURES, sha256, ssh_command, verify_manifest
from .scala_rubin_copy import check_gpu_inventory


TRACKER = "scala-k3-residency"
ARMS = {"stock": [], "resident4": [3, 7, 11, 15]}
ARM_FILES = ("topology-0.json", "topology-1.json", "gpus-0.csv", "gpus-1.csv", "server-0.log", "server-1.log",
             "measure-1.json", "measure-2.json", "warm.json")
RESULT_FILES = ("input-check.txt", "hosts.txt", "arm-order.txt", *(f"{arm}/{name}" for arm in ARMS for name in ARM_FILES))
CAPTURED = (*RESULT_FILES, "inputs.sha256", "results.sha256")
LOCAL_BINDING = re.compile(r"\bTP(\d+)\b[^\n]*SCALA canonical rows:[^\n]*pinned on NUMA node (\d+)")
MLA_FAMILY = re.compile(r"\bTP(\d+)\b[^\n]*SCALA MLA family: (\d+) streamed layers, (\d+) arenas")


def offer_columns(rows, label):
    if [row["id"] for row in rows] != [f"{label}-{index:02d}" for index in range(48)]:
        raise ValueError("expected all 48 fixed, ordered request IDs")
    for row in rows:
        tokens, times = row["outputIds"], row["arrivalsNs"]
        if (not re.fullmatch(r"[a-f0-9]{64}", row["inputSha256"]) or len(tokens) != 512 or len(times) != 512
                or not all(type(token) is int and token >= 0 for token in tokens)
                or row["finishReason"]["type"] != "length" or not 0 < row["offeredNs"] <= times[0]
                or any(left > right for left, right in zip(times, times[1:]))):
            raise ValueError("missing native output IDs, terminal status or ordered times")
    return [row["inputSha256"] for row in rows], [sha256(json.dumps(row["outputIds"]).encode()) for row in rows]


def trial_artifact(raw, label, resident_layers):
    if (raw["schemaVersion"], raw["clients"], raw["inputTokens"], raw["outputTokens"]) != (1, 48, 65536, 512):
        raise ValueError("Kimi workload shape changed")
    offers = raw["offers"]
    prompts, outputs = offer_columns(offers, label)
    before, = raw["before"]
    after, = raw["after"]
    if before["resident_mla_layer_ids"] != resident_layers or after["resident_mla_layer_ids"] != resident_layers:
        raise ValueError("reported serving ranks did not keep the declared resident layers")
    begin = max(row["arrivalsNs"][1] for row in offers)
    end = min(row["arrivalsNs"][-1] for row in offers)
    tokens = sum(begin <= point <= end for row in offers for point in row["arrivalsNs"])
    if begin >= end or (end - begin, tokens) != (raw["windowNs"], raw["decodeTokens"]):
        raise ValueError("the recomputed common decode window differs from the client result")
    counts = {"sampledRankH2dBytes": after["decode_h2d_bytes"] - before["decode_h2d_bytes"],
              "sampledRankPrograms": after["decode_programs"] - before["decode_programs"]}
    if any(value <= 0 for value in counts.values()):
        raise ValueError("no sampled-rank decode bytes or programs recorded")
    return {"promptDigests": prompts, "outputDigests": outputs, "windowNs": end - begin,
            "decodeTokens": tokens, **counts}


def capture_artifact(raw, directory, order):
    if raw["arm-order.txt"].decode().splitlines() != order:
        raise ValueError("job output reports a different arm order")
    hosts = raw["hosts.txt"].decode().splitlines()
    if len(hosts) != 2 or len(set(hosts)) != 2:
        raise ValueError("expected two distinct Rubin nodes")
    trials, warm_prompts = {}, []
    for arm, layers in ARMS.items():
        for node in range(2):
            inventory = f"gpus-{node}.csv"
            source = directory / arm / inventory
            check_gpu_inventory(source)
            if raw[f"{arm}/{inventory}"] != raw[f"stock/{inventory}"]:
                raise ValueError("GPU inventory or observed memory clocks changed across arms")
            topology = json.loads(raw[f"{arm}/topology-{node}.json"])
            local = topology["gpuLocalNuma"]
            if topology["arm"] != arm or sorted(local) != [0, 0, 1, 1]:
                raise ValueError("unexpected GPU to CPU-socket affinity")
            log = raw[f"{arm}/server-{node}.log"].decode(errors="replace")
            expected = range(4 * node, 4 * node + 4)
            bindings = sorted((int(rank), int(bank)) for rank, bank in LOCAL_BINDING.findall(log))
            family = sorted((int(rank), int(streamed), int(arenas)) for rank, streamed, arenas in MLA_FAMILY.findall(log))
            if bindings != list(zip(expected, local)) or family != [(rank, 24 - len(layers), 2) for rank in expected]:
                raise ValueError(f"{arm} node {node} did not log the declared local placement and MLA family on all ranks")
        warm_prompts.append(offer_columns(json.loads(raw[f"{arm}/warm.json"]), "warm")[0])
        trials[arm] = [trial_artifact(json.loads(raw[f"{arm}/measure-{i}.json"]), f"measure-{i}", layers) for i in (1, 2)]
    if warm_prompts[0] != warm_prompts[1]:
        raise ValueError("the two arms used different warmup prompts")
    return {"schemaVersion": 1, "kind": "scala-residency-pair", "stock": trials["stock"],
            "resident": trials["resident4"], "residentMlaLayers": ARMS["resident4"]}


def collect(state=DEFAULT_STATE):
    tracker = state / f"{TRACKER}.json"
    job = json.loads(tracker.read_bytes())
    if job["collection"] != "pending":
        return job
    identifier, digest = job["jobId"], job["inputsManifestSha256"]
    if job["cluster"] != "rhea" or not re.fullmatch(r"[0-9]+", identifier) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("unexpected Kimi residency job identity")
    remote = f"/lustre/fsw/coreai_mlperf_inference/tkhare/research/dyno-lean-scala-residency-{digest[:12]}"
    listing = subprocess.check_output([*ssh_command(),
        f"sacct -X -j {identifier} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition,NNodes"], text=True, timeout=18)
    rows = [line.split("|") for line in listing.splitlines() if line.startswith(identifier + "|")]
    if len(rows) != 1:
        return job
    _, slurm, exit_code, nodes, account, partition, allocation = rows[0]
    if (account, partition) != (job["account"], job["partition"]):
        raise ValueError("Kimi residency job used an unexpected account or partition")
    slurm = slurm.split()[0].rstrip("+")
    job.update(state=slurm, exitCode=exit_code, nodes=nodes, updatedAt=now())
    directory = state / TRACKER / identifier
    if slurm in TERMINAL_FAILURES or (slurm == "COMPLETED" and exit_code != "0:0"):
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        tail = subprocess.check_output([*ssh_command(), f"tail -n 70 {remote}/slurm-{identifier}.log"], timeout=20)
        (directory / "error.log").write_bytes(tail)
        job.update(collection="job_failed")
    elif slurm == "COMPLETED":
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        names = " ".join(f"job-{identifier}/{name}" for name in (*RESULT_FILES, "results.sha256"))
        archive = subprocess.check_output([*ssh_command(), f"cd {remote} && tar -czf - inputs.sha256 {names}"], timeout=40)
        (directory / "raw.tar.gz").write_bytes(archive)
        try:
            raw = {}
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as data:
                expected = {"inputs.sha256": "inputs.sha256"} | {
                    f"job-{identifier}/{name}": name for name in CAPTURED if name != "inputs.sha256"}
                if len(data.getmembers()) != len(expected) or set(data.getnames()) != set(expected):
                    raise ValueError("expected the exact residency evidence files")
                for member in data:
                    if not member.isfile():
                        raise ValueError("residency evidence must contain regular files")
                    raw[expected[member.name]] = data.extractfile(member).read()
            if allocation != "2" or sha256(raw["inputs.sha256"]) != digest:
                raise ValueError("result does not match the sealed two-node submission")
            source_names = ("scala-k3-residency.sbatch", "scala-k3-residency-node.sh", "scala_k3_residency_client.py",
                            "sglang-source.tar.gz", "source-revision.txt", "model-config.sha256", "image.sha256")
            stage = Path(job["stage"])
            verify_manifest(raw["inputs.sha256"], {name: sha256((stage / name).read_bytes()) for name in source_names})
            inputs_checked = raw["input-check.txt"].decode().splitlines()
            if (inputs_checked[:len(source_names) + 1] != [f"{name}: OK" for name in ("inputs.sha256", *source_names)]
                    or len(inputs_checked) != len(source_names) + 3
                    or not inputs_checked[-2].endswith("sglang-nightly-cu134-20261122-3117f58-arm64.sqsh: OK")
                    or not inputs_checked[-1].endswith("hf-9f62e4e_orig/config.json: OK")):
                raise ValueError("the compute node did not verify the packet, container and checkpoint config")
            verify_manifest(raw["results.sha256"], {name: sha256(raw[name]) for name in RESULT_FILES})
            for name, data in raw.items():
                path = directory / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            artifact = capture_artifact(raw, directory, job["armOrder"])
            path = directory / "lean-input.json"
            write_json(path, artifact)
            verdict = json.loads(subprocess.check_output([str(ROOT / ".lake/build/bin/dyno-lean"),
                "check-scala-residency-pair", str(path)], timeout=10))
            if verdict["reason"] != "scala_residency_pair_checked":
                raise ValueError("Lean did not accept the two-arm workload accounting")
        except (ValueError, KeyError, TypeError, OSError, tarfile.TarError, subprocess.SubprocessError) as error:
            write_json(directory / "failure.json", {"message": str(error)})
            job.update(collection="check_failed")
        else:
            path = directory / "result.json"
            write_json(path, {"schemaVersion": 1, "kind": TRACKER, "slurmJobId": identifier, "armOrder": job["armOrder"],
                "scope": "standalone SGLang Kimi K3 SCALA on eight Rubin GPUs, two measured waves per arm",
                "hosts": raw["hosts.txt"].decode().splitlines(), "inputsManifestSha256": digest,
                "rawArchiveSha256": sha256(archive), "leanInput": artifact, "leanVerdict": verdict})
            job.update(collection="checked", resultSha256=sha256(path.read_bytes()))
    write_json(tracker, job)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    print(json.dumps(collect(parser.parse_args().state), indent=2))
