"""Audit the checked SGLang graph drift and stage an independent diagnostic."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
from threading import Barrier
import time

from dynosim.capture import json_bytes, sha256
from .live_engine_codesign import observe, offer_fields, request_body, require_factors
from .sglang_decode_graph import check_arguments, observed_delta
from .sglang_graph_smoke import CALIBRATION, KV_TOKENS, ORDERS, TRIAL_FILES, candidate, validate_plan


ROOT = Path(__file__).resolve().parents[1]
JOBS = {"abba": "4093902", "baab": "4093905"}
TARGET = "request-17-r00"
WAVE_SIZES = (1, 8, 9, 12, 16)
REPETITIONS = 8
ANSI = re.compile(r"\x1b\[[0-9;]*m")
SELECTED = re.compile(
    r'Selected worker .*?request_id="([0-9a-f-]+)" worker_id=(\d+).*?x_request_id="(request-[^"]+)"'
)
SUBMITTED = re.compile(r"Submitted SGLang Request ID: ([0-9a-f]+), Context: ([0-9a-f-]+)")
INGRESS = re.compile(r"push_handler: request received request_id=([0-9a-f-]+).*?instance_id=(\d+)")
DECODE_BATCH = re.compile(r"Decode batch, #running-req: (\d+), .*?cuda graph: (True|False)")


def checked_bytes(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw) != digest:
        raise ValueError(f"source checksum differs for {path}")
    return raw


def read_arm(checked: dict, directory: Path, seals: dict, plan: dict, arm: str, plan_sha: str) -> dict:
    raw = checked_bytes(directory / "capture.json", checked["captureSha256"][arm])
    if sha256(raw) != seals["capture.json"]:
        raise ValueError("launch receipt and checked capture disagree")
    capture = json.loads(raw)
    if capture["arm"] != arm or capture["planSha256"] != plan_sha:
        raise ValueError("capture is for a different arm or plan")
    require_factors(plan, arm, capture["router"], capture["engine"])
    runtime = json.loads(checked_bytes(directory / "runtime.json", seals["runtime.json"]))
    check_arguments(runtime["workerArgv"], candidate(arm), kv_pool_tokens=KV_TOKENS)
    for offer, row in zip(plan["requests"], capture["outcomes"], strict=True):
        if (any(row[key] != value for key, value in offer_fields(offer).items())
                or row["status"] != "completed"
                or len(row["tokenIds"]) != offer["outputTokens"]
                or row["emittedTokens"] != offer["outputTokens"]
                or sha256(json_bytes(row["tokenIds"])) != row["tokenSha256"]):
            raise ValueError(f"incomplete or inconsistent completed offer: {offer['id']}")
    return capture


def worker_routes(directory: Path, seals: dict, offers: set[str], graph: bool) -> tuple[dict, list]:
    # X-Request-Id mapping is supplementary: frontend.log was not launch-sealed.
    frontend = ANSI.sub("", (directory / "frontend.log").read_text())
    selected = SELECTED.findall(frontend)
    if len(selected) != len(offers) or {offer for _, _, offer in selected} != offers:
        raise ValueError(f"could not map every measured frontend offer exactly once in {directory}")
    workers = {}
    summaries = []
    for rank in range(2):
        name = f"worker-{rank}.log"
        worker_log = ANSI.sub("", checked_bytes(directory / name, seals[name]).decode())
        graph_dir = f"graph-rank-{rank}"
        for filename in ("sglang-decode-graph-before.json", "sglang-decode-graph-after.json"):
            checked_bytes(directory / graph_dir / filename, seals[f"{graph_dir}/{filename}"])
        counters = observed_delta(directory / graph_dir, graph)
        ingresses = dict(INGRESS.findall(worker_log))
        for sglang_id, context_id in SUBMITTED.findall(worker_log):
            if context_id in workers:
                raise ValueError(f"ambiguous SGLang context {context_id} in {directory}")
            workers[context_id] = rank, ingresses.get(context_id), sglang_id
        samples = Counter(int(size) for size, _ in DECODE_BATCH.findall(worker_log))
        summaries.append({"rank": rank, "wholeLogDecodeSamplesByRunningRequests": dict(samples),
                          "measuredDecodeForwardsByMode": counters})
    routes = {}
    for context_id, selected_worker, offer_id in selected:
        rank, ingress_worker, _ = workers[context_id]
        if ingress_worker != selected_worker:
            raise ValueError(f"routing and worker ingress disagree for {offer_id}")
        routes[offer_id] = rank
    return routes, summaries


def overlap(rows: list[dict], target: dict, workers: dict[str, int]) -> dict:
    rank = workers[target["id"]]
    start, end = target["firstTokenUs"], target["lastTokenUs"]
    peers = [row for row in rows
             if row["id"] != target["id"] and workers[row["id"]] == rank
             and row["firstTokenUs"] < end and start < row["lastTokenUs"]]
    instants = [start, *(row["firstTokenUs"] for row in peers if start < row["firstTokenUs"] < end)]
    return {"workerLogRank": rank, "overlappingPeerStreamCount": len(peers),
            "peakSimultaneousPeerStreams": max(
                sum(row["firstTokenUs"] <= tick < row["lastTokenUs"] for row in peers) for tick in instants)}


def audit(state: Path) -> tuple[dict, dict, dict]:
    orders = {}
    contracts = []
    plan = None
    frozen_tokens = {}
    drift = []
    graph_targets = []
    for sequence, job in JOBS.items():
        source = state / f"gb300-sglang-decode-graph-{sequence}" / job / "captures"
        archived_path = ROOT / "experiments/results" / f"gb300-sglang-decode-graph-{sequence}-{job}.json"
        archived = json.loads(archived_path.read_bytes())
        if archived["slurmJobId"] != job or archived["sequence"] != sequence:
            raise ValueError("archived verdict is for a different crossover")
        digest = archived["planSha256"]
        current = json.loads(checked_bytes(source / "plan.json", digest))
        validate_plan(current)
        if plan is not None and {k: v for k, v in plan.items() if k != "armOrder"} != {
                k: v for k, v in current.items() if k != "armOrder"}:
            raise ValueError("the two crossovers must use identical request and runtime contracts")
        plan = current
        offers = {row["id"]: row for row in plan["requests"]}
        if len(offers) != len(plan["requests"]):
            raise ValueError("duplicate offer IDs")
        manifest = [line.split(maxsplit=1) for line in (source / "trial.sha256").read_text().splitlines()]
        if len(manifest) != len(TRIAL_FILES) or {name for _, name in manifest} != TRIAL_FILES:
            raise ValueError("incomplete SGLang job manifest")
        for checksum, name in manifest:
            checked_bytes(source / name, checksum)
        gpu_ids = sorted(row["uuid"] for row in csv.DictReader(
            (source / "gpus.csv").read_text().splitlines(), skipinitialspace=True))
        if gpu_ids != sorted(archived["gpuUuids"]):
            raise ValueError("allocated GPU set differs from the checked trial")
        contracts.append({"jobId": job, "planSha256": digest, "checkedResultSha256": sha256(archived_path.read_bytes()),
                          "allocatedGpuUuids": gpu_ids,
                          "armCaptureSha256": {phase: archived[phase]["captureSha256"]
                                                 for phase in ("calibration", "comparison")}})
        arm_summaries = {}
        for phase, folder, arm_order in (
                ("calibration", source / "arms/calibration", CALIBRATION),
                ("comparison", source / "arms", ORDERS[sequence])):
            receipt = json.loads((folder / "launch-receipt.json").read_bytes())
            allocation = json.loads((folder / "allocation.json").read_bytes())
            if (archived[phase]["leanVerdict"]["status"] != "accepted" or receipt["planSha256"] != digest
                    or allocation["slurmJobId"] != job or allocation["order"] != arm_order):
                raise ValueError("launch and checked phase disagree")
            for arm in arm_order:
                directory = folder / arm
                seals = receipt["arms"][arm]["files"]
                rows = read_arm(archived[phase], directory, seals, plan, arm, digest)["outcomes"]
                changed = {row["id"] for row in rows
                           if row["tokenSha256"] != offers[row["id"]]["expectedTokenSha256"]}
                if (len(changed), len(rows)) != (archived[phase]["arms"][arm]["qualityMismatches"],
                                                archived[phase]["arms"][arm]["completed"]):
                    raise ValueError("observed quality count differs from the checked ledger")
                if not candidate(arm):
                    if changed:
                        raise ValueError("eager control changed a frozen output")
                    for row in rows:
                        if frozen_tokens.setdefault(row["id"], row["tokenIds"]) != row["tokenIds"]:
                            raise ValueError("eager controls disagree on the frozen token vector")
                    continue
                routes, worker_summary = worker_routes(directory, seals, set(offers), True)
                devices = allocation["cudaVisibleDevices"].split(",")
                arm_summaries[arm] = {"completed": len(rows), "mismatches": len(changed),
                                      "workerEvidence": worker_summary}
                for row in rows:
                    offer = offers[row["id"]]
                    if offer["prompt"] != offers[TARGET]["prompt"]:
                        if row["id"] in changed:
                            raise ValueError("a different prompt drifted in the audited trial")
                        continue
                    record = {"jobId": job, "arm": arm, "offerId": row["id"], **overlap(rows, row, routes)}
                    record["cudaVisibleDeviceOrdinal"] = devices[record["workerLogRank"]]
                    graph_targets.append(record)
                    if row["id"] in changed:
                        reference = frozen_tokens[row["id"]]
                        differences = [i for i, (a, b) in enumerate(zip(reference, row["tokenIds"], strict=True), 1)
                                       if a != b]
                        drift.append({**record, "firstDifferentGeneratedToken": differences[0],
                                      "differentGeneratedTokens": differences,
                                      "actualTokenSha256": row["tokenSha256"]})
        orders[job] = arm_summaries
    if len(drift) != 5 or {row["firstDifferentGeneratedToken"] for row in drift} != {5}:
        raise ValueError("the audited drift does not reproduce the five known token-5 changes")
    target = offers[TARGET]
    rank_groups = defaultdict(list)
    for row in graph_targets:
        rank_groups[row["workerLogRank"]].append(row)
    result = {
        "kind": "sglang-decode-graph-token-drift-diagnostic", "schemaVersion": 1,
        "sourceJobs": contracts, "comparison": orders, "mismatches": drift,
        "target": {"promptOrdinal": 18, "inputTokens": len(target["prompt"]), "outputTokens": target["outputTokens"],
                   "promptSha256": sha256(json_bytes(target["prompt"])),
                   "referenceTokenSha256": target["expectedTokenSha256"],
                   "referenceSourceJob": plan["referenceSlurmJobId"],
                   "referenceSourcePlanSha256": plan["referencePlanSha256"],
                   "referenceSourceCaptureSha256": plan["referenceCaptureSha256"],
                   "requestBodySha256": sha256(request_body(plan["model"], target)),
                   "graphTargetOffersByWorkerLogRank": [
                       {"rank": rank, "offers": len(rows),
                        "mismatches": sum(row["workerLogRank"] == rank for row in drift),
                        "peakSimultaneousPeerStreams": sorted({row["peakSimultaneousPeerStreams"] for row in rows})}
                       for rank, rows in sorted(rank_groups.items())]},
        "batchMembershipObserved": False, "workerGpuUuidObserved": False,
        "gate": "Original all-offer quality verdict remains in force. Stream overlap is not decode batch membership.",
    }
    return result, plan, frozen_tokens


def stage(state: Path, output: Path) -> dict:
    report, plan, frozen_tokens = audit(state)
    target, *peers = sorted(plan["requests"][:48], key=lambda row: (row["id"] != TARGET, row["id"]))
    vectors = [target, *peers]
    vectors = {row["id"]: {**row, "referenceTokenIds": frozen_tokens[row["id"]],
                           "requestBodySha256": sha256(request_body(plan["model"], row))} for row in vectors}
    # Rotate neighbors and launch the target alone once in each repeat.
    waves = []
    for repeat in range(REPETITIONS):
        sizes = WAVE_SIZES[repeat % len(WAVE_SIZES):] + WAVE_SIZES[:repeat % len(WAVE_SIZES)]
        for size in sizes:
            start = (repeat * 7 + size) % len(peers)
            neighbors = (peers + peers)[start:start + size - 1]
            waves.append({"offeredConcurrency": size, "repeat": repeat,
                          "vectors": [target["id"], *(row["id"] for row in neighbors)]})
    packet = {"kind": "sglang-token-drift-burst-plan", "schemaVersion": 1, "target": TARGET,
              "sourceJobs": report["sourceJobs"], "model": plan["model"], "vectors": vectors, "waves": waves,
              "engineVersion": plan["referenceEngineVersion"], "modelConfigSha256": plan["modelConfigSha256"],
              "eagerWorkerFactor": plan["engineBaseline"], "graphWorkerFactor": plan["engineCandidate"],
              "pairedWorkerPortOrder": ["eager", "graph", "graph", "eager"],
              "purpose": "Output-drift diagnosis with controlled offered concurrency; no serving goodput claim"}
    output.mkdir(parents=True)
    artifact = {"audit.json": json_bytes(report), "burst-plan.json": json_bytes(packet)}
    for name, raw in artifact.items():
        (output / name).write_bytes(raw)
    manifest = "".join(f"{sha256(raw)}  {name}\n" for name, raw in sorted(artifact.items()))
    (output / "inputs.sha256").write_text(manifest)
    return {"output": str(output), "sourceJobs": list(JOBS.values()), "waveCount": len(waves),
            "offersPerPass": sum(wave["offeredConcurrency"] for wave in waves),
            "manifestSha256": sha256(manifest.encode()), "conditions": list(WAVE_SIZES)}


def load_burst_plan(packet: Path, expected_manifest: str) -> dict:
    manifest = checked_bytes(packet / "inputs.sha256", expected_manifest)
    seals = [line.split(maxsplit=1) for line in manifest.decode().splitlines()]
    if len(seals) != 2 or {name for _, name in seals} != {"audit.json", "burst-plan.json"}:
        raise ValueError("invalid SGLang diagnostic manifest")
    sealed = {name: checked_bytes(packet / name, digest) for digest, name in seals}
    plan = json.loads(sealed["burst-plan.json"])
    if plan["kind"] != "sglang-token-drift-burst-plan" or plan["schemaVersion"] != 1:
        raise ValueError("invalid SGLang diagnostic workload")
    return plan


def run_pass(plan: dict, port: int, label: str) -> list[dict]:
    outcomes = []
    for wave_index, wave in enumerate(plan["waves"]):
        width = wave["offeredConcurrency"]
        if width not in WAVE_SIZES or width != len(wave["vectors"]):
            raise ValueError("diagnostic wave differs from the sealed offered concurrency")
        barrier = Barrier(width)
        origin = time.perf_counter_ns()
        stop = origin + 10_000_000_000

        def send(slot: int, vector: str) -> dict:
            row = plan["vectors"][vector]
            body = request_body(plan["model"], row)
            if (sha256(body) != row["requestBodySha256"]
                    or sha256(json_bytes(row["referenceTokenIds"])) != row["expectedTokenSha256"]):
                raise ValueError("diagnostic vector differs from its immutable token reference")
            offer = {**row, "id": f"drift-{label}-{wave_index:03d}-{slot:02d}", "arrivalUs": 0}
            barrier.wait(timeout=5)
            observed = observe(port, offer, body, origin, stop, True)
            changed = [index for index, (a, b) in enumerate(zip(row["referenceTokenIds"], observed["tokenIds"]), 1)
                       if a != b]
            return {**observed, "offeredConcurrency": width, "repeat": wave["repeat"], "vector": vector,
                    "isTarget": vector == plan["target"], "expectedTokenSha256": row["expectedTokenSha256"],
                    "requestBodySha256": row["requestBodySha256"],
                    "firstDifferentGeneratedToken": next(iter(changed), None)}

        with ThreadPoolExecutor(max_workers=width) as pool:
            futures = [pool.submit(send, slot, vector) for slot, vector in enumerate(wave["vectors"])]
            outcomes.extend(future.result() for future in futures)
    return outcomes


def run_bursts(packet: Path, expected_manifest: str, eager_port: int, graph_port: int) -> dict:
    plan = load_burst_plan(packet, expected_manifest)
    if eager_port == graph_port or not all(1 <= port <= 65535 for port in (eager_port, graph_port)):
        raise ValueError("expected distinct eager and graph loopback endpoints")
    ports = {"eager": eager_port, "graph": graph_port}
    passes = [{"requestedMode": path, "outcomes": run_pass(plan, ports[path], f"{turn:02d}")}
              for turn, path in enumerate(plan["pairedWorkerPortOrder"])]
    return {"kind": "sglang-token-drift-burst-client-observations", "schemaVersion": 1,
            "inputManifestSha256": expected_manifest, "passes": passes, "batchMembershipObserved": False,
            "workerModeAttested": False, "servingQualityVerdict": None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "stage"):
        command = commands.add_parser(name)
        command.add_argument("--state", type=Path, default=ROOT / ".lake/agent-campaign")
        if name == "stage":
            command.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--packet", type=Path, required=True)
    run.add_argument("--manifest-sha256", required=True)
    run.add_argument("--eager-port", type=int, required=True)
    run.add_argument("--graph-port", type=int, required=True)
    args = parser.parse_args()
    if args.command == "audit":
        result, _, _ = audit(args.state)
    elif args.command == "stage":
        result = stage(args.state, args.output)
    else:
        result = run_bursts(args.packet, args.manifest_sha256, args.eager_port, args.graph_port)
    print(json_bytes(result).decode(), end="")


if __name__ == "__main__":
    main()
