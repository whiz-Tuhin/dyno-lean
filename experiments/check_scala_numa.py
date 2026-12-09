"""Check an archived SCALA NUMA diagnostic against native rank and decode logs."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes


ROOT = Path(__file__).resolve().parents[1]
LEAN = ROOT / ".lake/build/bin/dyno-lean"
ARM = re.compile(r"^=== ARM (correct|wrong) \S+$", re.M)
NODE = re.compile(r"^K3_NODE arm=(\w+) node=(\d+) host=(\S+) total_tokens=(\d+) SCALA_NUMA_FLIP=(\d+)", re.M)
BINDING = re.compile(r"\bTP(\d+) PID\d+\] SCALA canonical rows: .* pinned on NUMA node (\d+)$", re.M)
DECODE = re.compile(r"\bTP0 PID\d+\] Decode batch, #running-req: (\d+), .*cuda graph: True, "
                    r"gen throughput \(token/s\): ([\d.]+), #queue-req: 0$", re.M)


def read_arm(run, job, mode, section, sources):
    def read(path):
        data = path.read_bytes()
        sources[path.relative_to(run).as_posix()] = sha256(data).hexdigest()
        return data.decode()

    directory = run / "outputs" / f"out-{job}-{mode}"
    record = json.loads(read(directory / f"k3-result-{mode}.json"), parse_float=Decimal)
    echoed, = re.findall(r"^K3_RESULT (\{.*\})$", section, re.M)
    if (record != json.loads(echoed, parse_float=Decimal) or record["mode"] != mode
            or record["profile_start_s"] is not None or record["outputs_complete"] is not True
            or re.findall(r"^K3_CLIENT_EXIT=(\d+)$", section, re.M) != ["0"]
            or re.findall(rf"^ARM_DONE {mode} exit=(\d+) ", section, re.M) != ["0"]):
        raise ValueError(f"{mode} diagnostics did not complete with the matching unprofiled client result")

    nodes = NODE.findall(section)
    if (len(nodes) != 2 or {row[1] for row in nodes} != {"0", "1"}
            or any(row[0] != mode or int(row[4]) != (mode == "wrong") for row in nodes)
            or len({row[3] for row in nodes}) != 1):
        raise ValueError(f"{mode} did not record both nodes with the expected treatment and token capacity")
    bindings = []
    for _, node, host, _, _ in sorted(nodes, key=lambda row: row[1]):
        log = read(directory / f"server-{mode}-node{node}.log")
        for rank, bank in BINDING.findall(log):
            bindings.append({"rank": int(rank), "host": host, "numaNode": int(bank)})
        if node == "0":
            rates = [Decimal(rate) for concurrency, rate in DECODE.findall(log) if int(concurrency) == record["C"]]
    if len(rates) < 3:
        raise ValueError(f"{mode} lacks three complete native decode throughput windows")

    start = record["scala_before"]["scala_transfer_stats"]
    end = record["scala_after"]["scala_transfer_stats"]
    delta = {key: end[key] - start[key] for key in ("decode_programs", "decode_h2d_bytes", "decode_d2h_bytes")}
    if (end["decode_batch_sizes"] != {str(record["C"]): delta["decode_programs"]}
            or start["decode_batch_sizes"] or start["resident_layer_ids"] != end["resident_layer_ids"]):
        raise ValueError(f"{mode} did not retain its native decode shape and resident layer policy")
    window, tokens, concurrency = (record[key] for key in ("decode_window_s", "decode_tokens", "C"))
    if (window <= 0 or tokens <= 0
            or abs(tokens / window - record["decode_tok_per_s"]) > Decimal("0.001")
            or abs(1000 * window * concurrency / tokens - record["step_ms_est"]) > Decimal("0.001")):
        raise ValueError(f"{mode} client throughput disagrees with its token and time accounting")
    return {"bindings": sorted(bindings, key=lambda row: row["rank"]), "concurrency": concurrency,
            "inputTokens": record["ISL"], "outputLimit": record["OSL"], "completed": True,
            "decodeTokens": tokens, "windowNs": round(window * 10**9), "decodePrograms": delta["decode_programs"],
            "rankH2dBytes": delta["decode_h2d_bytes"], "rankD2hBytes": delta["decode_d2h_bytes"],
            "engineTokensPerSecMilli": round(median(rates[-3:]) * 1000)}, nodes[0][3], end["resident_layer_ids"]


def audit(run, job, lean):
    if not job.isdigit():
        raise ValueError("expected a numeric Rhea job ID")
    batch, = (run / "outputs" / "logs").glob(f"*-{job}.out")
    raw = batch.read_bytes()
    parts = ARM.split(raw.decode())
    if parts[1::2] != ["correct", "wrong"]:
        raise ValueError("expected the local-then-opposite placement diagnostic")
    sources = {batch.relative_to(run).as_posix(): sha256(raw).hexdigest()}
    local, local_capacity, local_layers = read_arm(run, job, "correct", parts[2], sources)
    opposite, opposite_capacity, opposite_layers = read_arm(run, job, "wrong", parts[4], sources)
    if local_capacity != opposite_capacity or local_layers != opposite_layers:
        raise ValueError("SCALA capacity or layer policy changed between arms")
    for name in ("k3.sbatch", "k3_client.py", "k3_node.sh", "patch_numa.py"):
        path = run / "scripts" / name
        sources[path.relative_to(run).as_posix()] = sha256(path.read_bytes()).hexdigest()
    payload = {"schemaVersion": 1, "kind": "scala-numa-pair", "localArm": local, "oppositeArm": opposite}
    with TemporaryDirectory(prefix="dyno-scala-numa-") as scratch:
        path = Path(scratch) / "comparison.json"
        path.write_bytes(json_bytes(payload))
        verified = subprocess.run([lean, "check-scala-numa-pair", path], capture_output=True, text=True, timeout=20)
    verdict = json.loads(verified.stdout)
    if verified.returncode or verdict.get("status") != "accepted":
        raise ValueError(f"Lean rejected the decoder or placement accounting: {verdict}")
    return {"schemaVersion": 1, "kind": "scala-rhea-numa-diagnosis", "slurmJobId": job,
            "scope": "one ordered correct-versus-forced-opposite Kimi K3 SGLang+SCALA diagnostic on two Rubin nodes",
            "inputs": sources, "leanInput": payload, "leanVerdict": verdict, "requestOutputIdsChecked": False,
            "reverseOrderMeasured": False, "prefillComparable": False, "productionGoodputMeasured": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(audit(args.run_root, args.job, args.lean)))


if __name__ == "__main__":
    main()
