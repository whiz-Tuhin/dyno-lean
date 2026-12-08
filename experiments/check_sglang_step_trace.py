"""Join the sealed SGLang burst outputs to actual decode-step membership."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path, PurePosixPath
import re

from dynosim.capture import json_bytes, sha256
from .sglang_decode_graph import AFTER, BEFORE, CAPTURE_SIZES, check_arguments, observed_delta
from .sglang_graph_smoke import KV_BLOCKS, KV_TOKENS, candidate
from .sglang_step_trace import GPU_UUID, TRACE_NAME
from .sglang_token_drift import ANSI, INGRESS, SUBMITTED, checked_bytes, load_burst_plan


FILES = {"plan.json", "inputs.sha256", "input-sha256.txt", "gpus.csv",
         "arms/allocation.json", "arms/launch-receipt.json"}
RECEIVED = re.compile(
    r'dynamo_metrics::request: request received request_id=([0-9a-f-]+).*?x_request_id="(drift-[^"]+)"'
)


def manifest_bytes(base: Path, manifest: bytes, names: set[str] | None = None) -> dict:
    files = {}
    for line in manifest.decode().splitlines():
        digest, name = line.split(maxsplit=1)
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or name in files:
            raise ValueError(f"invalid provenance manifest entry {name}")
        files[name] = checked_bytes(base / name, digest)
    if names is not None and files.keys() != names:
        raise ValueError("incomplete diagnostic receipt")
    return files


def members_by_offer(frontend_log: bytes, worker_log: bytes, ids: set[str], worker_id: int) -> dict:
    frontend = ANSI.sub("", frontend_log.decode())
    worker = ANSI.sub("", worker_log.decode())
    received = RECEIVED.findall(frontend)
    if len(received) != len(ids) or {offer for _, offer in received} != ids:
        raise ValueError("frontend did not record exactly one context per diagnostic offer")
    ingress = dict(INGRESS.findall(worker))
    submissions = SUBMITTED.findall(worker)
    requested_contexts = {context for context, _ in received}
    submitted = {context: request for request, context in submissions if context in requested_contexts}
    if (len(submitted) != len(ids)
            or sum(context in requested_contexts for _, context in submissions) != len(ids)
            or len(set(submitted.values())) != len(ids)):
        raise ValueError("SGLang request IDs do not identify each measured Dynamo offer")
    offers = {}
    for context, offer in received:
        if ingress.get(context) != str(worker_id):
            raise ValueError(f"misrouted SGLang offer {offer}")
        offers[offer] = submitted[context]
    return offers


def measured_steps(trace: dict, counters: dict, capture_sizes: tuple[int, ...] = CAPTURE_SIZES) -> dict:
    if (trace["schemaVersion"] != 1 or trace["kind"] != "sglang-decode-step-trace"
            or not GPU_UUID.fullmatch(trace["gpuUuid"])):
        raise ValueError("invalid SGLang step trace")
    steps = defaultdict(dict)
    modes = Counter()
    previous_forward = previous_iter = 0
    for row in trace["steps"]:
        width, bucket, mode = row["logicalBatchSize"], row["actualGraphBucket"], row["replayMode"]
        if (row["modelForwardId"] <= previous_forward or row["scheduleForwardIter"] <= previous_iter
                or not 1 <= width <= max(capture_sizes) or len(row["members"]) != width
                or len({member["sglangRequestId"] for member in row["members"]}) != width
                or mode not in ("NONE", "FULL")
                or (mode == "NONE" and bucket is not None)
                or (mode == "FULL" and (bucket not in capture_sizes or bucket < width))):
            raise ValueError("SGLang step order, logical membership, or actual graph bucket is invalid")
        previous_forward, previous_iter = row["modelForwardId"], row["scheduleForwardIter"]
        modes[mode] += 1
        for member in row["members"]:
            position = member["generatedTokenPosition"]
            if (position < 2 or position != member["sequenceTokens"] - member["inputTokens"] + 1
                    or position in steps[member["sglangRequestId"]]):
                raise ValueError("SGLang decode positions are inconsistent or duplicated")
            steps[member["sglangRequestId"]][position] = row, member
    if counters != {mode: modes[mode] for mode in ("NONE", "FULL")}:
        raise ValueError("actual SGLang steps differ from the independent ModelRunner counters")
    return steps


def check_arm(directory: Path, seals: dict, arm: str, capture_sha: str, plan: dict, burst: dict) -> dict:
    sealed = {name: checked_bytes(directory / name, digest) for name, digest in seals.items()}
    capture = json.loads(sealed["capture.json"])
    runtime = json.loads(sealed["runtime.json"])
    graph = candidate(arm)
    prefix = "graph-rank-0/"
    trace = json.loads(sealed[prefix + TRACE_NAME])
    if (capture["kind"] != "sglang-decode-step-diagnostic-capture"
            or capture["schemaVersion"] != 1 or capture["planSha256"] != capture_sha or capture["arm"] != arm
            or runtime["cudaVisibleDevice"] != plan["sglangTraceCudaDeviceForArm"][arm]
            or runtime["reportedKvBlocks"] != [KV_BLOCKS] or runtime["ranksPerWorker"] != 1
            or len(runtime["modelDeploymentCards"]) != 1 or runtime["warmupRequests"] != 8):
        raise ValueError("runtime did not realize the sealed single-worker diagnostic cell")
    check_arguments(runtime["workerArgv"], graph, kv_pool_tokens=KV_TOKENS)
    counters = observed_delta(directory / "graph-rank-0", graph)
    if (trace["pid"] != json.loads(sealed[prefix + BEFORE])["workerPid"]
            or trace["pid"] != json.loads(sealed[prefix + AFTER])["workerPid"] or (graph and not counters["FULL"])):
        raise ValueError("SGLang trace came from a different process or full replay never engaged")
    steps = measured_steps(trace, counters)
    offers = {row["id"]: row for row in capture["outcomes"]}
    expected = {f"drift-{arm}-{wave_index:03d}-{slot:02d}": (vector, wave)
                for wave_index, wave in enumerate(burst["waves"]) for slot, vector in enumerate(wave["vectors"])}
    if set(offers) != set(expected) or len(offers) != len(capture["outcomes"]):
        raise ValueError("SGLang diagnostic lost or duplicated offers")
    routes = members_by_offer(sealed["frontend.log"], sealed["worker-0.log"], set(offers),
                             runtime["modelDeploymentCards"][0]["instance_id"])
    if steps.keys() - set(routes.values()):
        raise ValueError("SGLang recorded unmeasured requests after arming the step trace")
    targets = []
    changed = 0
    for offer_id, (vector_id, wave) in expected.items():
        row = offers[offer_id]
        vector = burst["vectors"][vector_id]
        complete = row["status"] == "completed"
        token_vec = row["tokenIds"]
        emitted = len(token_vec)
        if (row["vector"] != vector_id or row["offeredConcurrency"] != wave["offeredConcurrency"]
                or row["repeat"] != wave["repeat"] or row["isTarget"] != (vector_id == burst["target"])
                or row["inputTokens"] != len(vector["prompt"]) or row["outputTokens"] != vector["outputTokens"]
                or row["expectedTokenSha256"] != vector["expectedTokenSha256"]
                or row["requestBodySha256"] != vector["requestBodySha256"]
                or (sha256(json_bytes(token_vec)) if emitted else None) != row["tokenSha256"]
                or row["emittedTokens"] != emitted or (complete and emitted != vector["outputTokens"])):
            raise ValueError(f"SGLang burst token vector or request body drifted for {offer_id}")
        positions = steps[routes[offer_id]]
        if complete and not set(range(2, emitted + 1)).issubset(positions):
            raise ValueError(f"SGLang decode membership cannot explain all observed tokens for {offer_id}")
        if any(member["inputTokens"] != row["inputTokens"] for _, member in positions.values()):
            raise ValueError(f"SGLang decode membership used a different input length for {offer_id}")
        first_diff = next((i for i, (actual, ref) in enumerate(zip(token_vec, vector["referenceTokenIds"]), 1)
                           if actual != ref), None)
        if first_diff != row["firstDifferentGeneratedToken"]:
            raise ValueError(f"SGLang first-difference annotation is inconsistent for {offer_id}")
        changed += complete and first_diff is not None
        if row["isTarget"]:
            relevant = {str(p): positions[p][0] for p in {5, first_diff} if p in positions}
            targets.append({"id": offer_id, "offerStatus": row["status"], "offeredConcurrency": wave["offeredConcurrency"],
                            "firstDifferentGeneratedToken": first_diff, "tokenSha256": row["tokenSha256"],
                            "traceForGeneratedToken": relevant})
    return {"gpuUuid": trace["gpuUuid"], "requestedMode": "FULL" if graph else "NONE", "modeStepCounts": counters,
            "offers": len(offers), "completedOffers": sum(row["status"] == "completed" for row in offers.values()),
            "changedCompletedOffers": changed, "targetOffers": targets}


def check(captures: Path, stage: Path, digest: str, job_id: str) -> dict:
    packet_manifest = checked_bytes(stage / "inputs.sha256", digest)
    packet = manifest_bytes(stage, packet_manifest)
    raw = manifest_bytes(captures, (captures / "trial.sha256").read_bytes(), FILES)
    if raw["plan.json"] != packet["plan.json"] or raw["inputs.sha256"] != packet_manifest:
        raise ValueError("SGLang source packet differs from the sealed capture manifest")
    plan = json.loads(raw["plan.json"])
    trial_digest = sha256(raw["plan.json"])
    burst = load_burst_plan(stage / "runner/step-diagnostic", plan["sglangBurstManifestSha256"])
    runtime = raw["input-sha256.txt"].splitlines()
    expected_runtime = packet["runtime-inputs.sha256"].splitlines()
    digest_tail = [entry.split()[0].decode() for entry in runtime[len(expected_runtime):]]
    if (runtime[:len(expected_runtime)] != expected_runtime
            or digest_tail != [plan["sglangRunnerSha256"], plan["sglangTraceTpWorkerSha256"]]):
        raise ValueError("SGLang observed image, wheels, or overlays differ from those staged")
    launch = json.loads(raw["arms/launch-receipt.json"])
    allocation = json.loads(raw["arms/allocation.json"])
    order = plan["sglangTraceLaunchOrder"]
    if (launch["kind"] != "gb300-sglang-step-diagnostic-launch" or launch["schemaVersion"] != 1
            or launch["planSha256"] != trial_digest or launch["arms"].keys() != set(order)
            or launch["allocationSha256"] != sha256(raw["arms/allocation.json"])
            or allocation["slurmJobId"] != job_id or allocation["order"] != order
            or allocation["coreSha256"] != plan["nativeCoreSha256"]
            or allocation["modelConfigSha256"] != plan["modelConfigSha256"]
            or allocation["sglang"] != plan["referenceEngineVersion"]
            or allocation["sglangTraceCudaDeviceForArm"] != plan["sglangTraceCudaDeviceForArm"]
            or allocation["sglangTraceTpWorkerSha256"] != plan["sglangTraceTpWorkerSha256"]
            or allocation["sglangRunnerSha256"] != plan["sglangRunnerSha256"]):
        raise ValueError("the SGLang diagnostic did not launch the sealed runtime and order")
    inventory = {row["uuid"].lower() for row in csv.DictReader(raw["gpus.csv"].decode().splitlines(),
                                                              skipinitialspace=True) if "GB300" in row["name"]}
    arms = {arm: check_arm(captures / "arms" / arm, launch["arms"][arm]["files"], arm, trial_digest, plan, burst)
            for arm in order}
    pair_zero = {arms[arm]["gpuUuid"].lower() for arm in ("baseline", "engineOnly")}
    pair_one = {arms[arm]["gpuUuid"].lower() for arm in ("routerOnly", "joint")}
    if len(inventory) != 4 or len(pair_zero) != 1 or len(pair_one) != 1 or pair_zero == pair_one:
        raise ValueError("eager and graph were not run on each of two distinct physical GB300 GPUs")
    if not (pair_zero | pair_one).issubset(inventory):
        raise ValueError("SGLang workers reported GPUs outside the checked allocation")
    return {"schemaVersion": 1, "kind": "gb300-sglang-step-diagnostic-readback", "jobId": job_id,
            "sequence": plan["sglangTraceSequence"], "manifestSha256": digest, "arms": arms,
            "servingQualityVerdict": None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    print(json_bytes(check(args.captures, args.stage, args.manifest_sha256, args.job_id)).decode(), end="")
