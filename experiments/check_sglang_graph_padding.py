"""Qualify nine-versus-twelve CUDA graph replays at matched SGLang inputs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .check_sglang_peer_replay import wave_result
from .check_sglang_step_trace import FILES, manifest_bytes, measured_steps, members_by_offer
from .sglang_decode_graph import AFTER, BEFORE, observed_delta
from .sglang_graph_padding import DECODE_SIZES_FLAG, NATIVE_CAPTURE_FIELD, assert_worker_arguments, replay_bucket_for, sizes_for
from .sglang_graph_smoke import KV_BLOCKS, KV_TOKENS
from .sglang_peer_replay import fingerprint
from .sglang_step_trace import TRACE_NAME
from .sglang_token_drift import checked_bytes


GPU_PAIRS = (("baseline", "engineOnly"), ("routerOnly", "joint"))


def qualify_wave(wave: dict, offers: dict, steps: dict, routes: dict, program: dict, bucket: int) -> dict:
    observed = wave_result(wave, offers, steps, routes, {**program, "graphBucket": bucket}, "FULL")
    if not observed["qualified"]:
        return observed
    members = observed["actualStep"]["members"]
    prefixes = [(member["promptOrdinal"], member["prefixSha256"]) for member in members]
    slots = {routes[member["clientId"]]: member["slot"] for member in members}
    history = {}
    for member in members:
        service_id = routes[member["clientId"]]
        for position in range(2, member["generatedTokenPosition"]):
            if position not in steps[service_id]:
                return {**observed, "qualified": False, "reason": "missing earlier decode step for a matched peer"}
            row, _ = steps[service_id][position]
            if row["modelForwardId"] in history:
                continue
            if any(peer["sglangRequestId"] not in slots for peer in row["members"]):
                return {**observed, "qualified": False, "reason": "earlier decode step included an outside peer"}
            history[row["modelForwardId"]] = [
                row["logicalBatchSize"], row["actualGraphBucket"],
                [(slots[peer["sglangRequestId"]], peer["generatedTokenPosition"]) for peer in row["members"]],
            ]
    observed.pop("unchangedPeerPrefixesSha256")
    return {**observed, "allPeerPrefixesSha256": sha256(json_bytes(prefixes)),
            "earlierDecodeGeometrySha256": sha256(json_bytes([history[index] for index in sorted(history)]))}


def check_arm(directory: Path, seals: dict, arm: str, plan: dict, program: dict, digest: str) -> dict:
    sealed = {name: checked_bytes(directory / name, checksum) for name, checksum in seals.items()}
    capture = json.loads(sealed["capture.json"])
    runtime = json.loads(sealed["runtime.json"])
    if (capture["schemaVersion"] != 1 or capture["kind"] != "sglang-graph-padding-capture"
            or capture["arm"] != arm or capture["planSha256"] != digest
            or runtime["cudaVisibleDevice"] != plan["sglangTraceCudaDeviceForArm"][arm]
            or runtime["reportedKvBlocks"] != [KV_BLOCKS] or runtime["ranksPerWorker"] != 1
            or len(runtime["modelDeploymentCards"]) != 1 or runtime["warmupRequests"] != 8
            or runtime["prefillQueueFraction"] is not None or runtime["advertisedBatchTokens"] != 512
            or runtime["schedulerSettings"] != [{"chunkedPrefillTokens": 512, "maxPrefillTokens": 512}]):
        raise ValueError("padding arm changed the sealed one-worker geometry")
    assert_worker_arguments(runtime["workerArgv"], arm, KV_TOKENS)
    graph_dir = "graph-rank-0"
    trace = json.loads(sealed[f"{graph_dir}/{TRACE_NAME}"])
    if (trace[NATIVE_CAPTURE_FIELD] != list(sizes_for(arm))
            or any(trace["pid"] != json.loads(sealed[f"{graph_dir}/{name}"])["workerPid"] for name in (BEFORE, AFTER))):
        raise ValueError("native CUDA graph capture list or scheduler process differs from this arm")
    counts = observed_delta(directory / graph_dir, True)
    if counts["NONE"] or not counts["FULL"]:
        raise ValueError("both padding arms require all measured decode forwards to use full graphs")
    steps = measured_steps(trace, counts, sizes_for(arm))
    rows = {row["id"]: row for row in capture["outcomes"]}
    if len(rows) != len(capture["outcomes"]) or len(rows) != len(program["waves"]) * 9:
        raise ValueError("padding capture lost or duplicated an offer")
    routes = members_by_offer(sealed["frontend.log"], sealed["worker-0.log"], set(rows),
                              runtime["modelDeploymentCards"][0]["instance_id"])
    if steps.keys() - set(routes.values()):
        raise ValueError("padding trace includes an unsealed request")
    waves = []
    for wave in program["waves"]:
        offers = {}
        for slot, ordinal in enumerate(wave["ordinals"]):
            offer_id = f"drift-{arm}-{wave['index']:03d}-{slot:02d}"
            row = rows[offer_id]
            frozen = program["vectors"][ordinal]
            if (row["slot"] != slot or row["wave"] != wave["index"] or row["ordinal"] != ordinal
                    or row["status"] != "completed" or row["requestBodySha256"] != frozen["requestBodySha256"]
                    or row["inputTokens"] != len(frozen["prompt"]) or row["outputTokens"] != frozen["outputTokens"]
                    or len(row["tokenIds"]) != row["emittedTokens"] or row["emittedTokens"] != row["outputTokens"]
                    or fingerprint(row["tokenIds"]) != row["tokenSha256"]):
                raise ValueError(f"padding wave changed a frozen offer or output ledger for {offer_id}")
            positions = steps.get(routes[offer_id], {})
            if any(member["inputTokens"] != row["inputTokens"] for _, member in positions.values()):
                raise ValueError(f"padding trace used a different input length for {offer_id}")
            offers[offer_id] = {**row, "expectedTokenSha256": frozen["expectedTokenSha256"]}
        waves.append(qualify_wave(wave, offers, steps, routes, program, replay_bucket_for(arm)))
    offset = runtime["workerArgv"].index(DECODE_SIZES_FLAG)
    return {"gpuUuid": trace["gpuUuid"], "nativeCaptureSizes": trace[NATIVE_CAPTURE_FIELD],
            "workerArgvBeforeCaptureSizesSha256": sha256(json_bytes(runtime["workerArgv"][:offset])),
            "modeStepCounts": counts, "intendedActualSlots": replay_bucket_for(arm), "waves": waves}


def contrasts(arms: dict) -> list[dict]:
    panels = []
    for base, compact in GPU_PAIRS:
        padded, exact = arms[base], arms[compact]
        if (padded["gpuUuid"].lower() != exact["gpuUuid"].lower()
                or padded["workerArgvBeforeCaptureSizesSha256"] != exact["workerArgvBeforeCaptureSizesSha256"]):
            raise ValueError("padding arms differ in more than their capture lists or use a different physical GPU")
        for oldest in (7, 8):
            counts = Counter()
            exclusions = Counter()
            scheduled = 0
            for a, b in zip(padded["waves"], exact["waves"], strict=True):
                if (a["wave"], a["repeat"], a["oldestPosition"]) != (b["wave"], b["repeat"], b["oldestPosition"]):
                    raise ValueError("padding pair does not contain the matched programmed wave")
                if a["oldestPosition"] != oldest:
                    continue
                scheduled += 1
                if not (a["qualified"] and b["qualified"]):
                    exclusions["realized batch or history incomplete"] += 1
                elif a["allPeerPrefixesSha256"] != b["allPeerPrefixesSha256"]:
                    exclusions["earlier tokens differ"] += 1
                elif a["earlierDecodeGeometrySha256"] != b["earlierDecodeGeometrySha256"]:
                    exclusions["earlier decode geometry differs"] += 1
                else:
                    old = "exact" if a["exact"] else "known-alternate" if a["knownAlternate"] else "other"
                    new = "exact" if b["exact"] else "known-alternate" if b["knownAlternate"] else "other"
                    counts[(old, new)] += 1
            panels.append({"gpuUuid": padded["gpuUuid"], "oldestPosition": oldest, "scheduledPairs": scheduled,
                           "exclusions": dict(exclusions), "matchedFullPrefixPairs": [
                               {"twelveSlots": old, "nineSlots": new, "pairs": count}
                               for (old, new), count in sorted(counts.items())]})
    return panels


def check(captures: Path, stage: Path, digest: str, job_id: str) -> dict:
    packet_manifest = checked_bytes(stage / "inputs.sha256", digest)
    packet = manifest_bytes(stage, packet_manifest)
    captured = manifest_bytes(captures, (captures / "trial.sha256").read_bytes(), FILES)
    if captured["plan.json"] != packet["plan.json"] or captured["inputs.sha256"] != packet_manifest:
        raise ValueError("padding run changed the attached sealed input packet")
    plan = json.loads(packet["plan.json"])
    plan_digest = sha256(packet["plan.json"])
    program_bytes = packet["runner/peer-replay.json"]
    program_sha = sha256(program_bytes)
    program = json.loads(program_bytes)
    if program_sha != plan["sglangPeerProgramSha256"] or any(
            program["captureSizesByArm"][arm] != list(sizes_for(arm)) or
            program["graphBucketsByArm"][arm] != replay_bucket_for(arm) for arm in plan["sglangTraceLaunchOrder"]):
        raise ValueError("padding program and worker capture contract differ")
    runtime_hashes = captured["input-sha256.txt"].splitlines()
    original_hashes = packet["runtime-inputs.sha256"].splitlines()
    overlay_hashes = [row.split()[0].decode() for row in runtime_hashes[len(original_hashes):]]
    if (runtime_hashes[:len(original_hashes)] != original_hashes
            or overlay_hashes != [plan["sglangRunnerSha256"], plan["sglangTraceTpWorkerSha256"],
                                  plan["sglangPeerSchedulerSha256"]]):
        raise ValueError("padding run changed the image, wheels, or SGLang source mounts")
    launch = json.loads(captured["arms/launch-receipt.json"])
    allocation = json.loads(captured["arms/allocation.json"])
    order = plan["sglangTraceLaunchOrder"]
    if (launch["kind"] != "gb300-sglang-graph-padding-launch" or launch["schemaVersion"] != 1
            or launch["planSha256"] != plan_digest or launch["arms"].keys() != set(order)
            or launch["allocationSha256"] != sha256(captured["arms/allocation.json"])
            or allocation["slurmJobId"] != job_id or allocation["order"] != order
            or allocation["coreSha256"] != plan["nativeCoreSha256"]
            or allocation["modelConfigSha256"] != plan["modelConfigSha256"]
            or allocation["sglang"] != plan["referenceEngineVersion"]
            or allocation["sglangPeerSchedulerSha256"] != plan["sglangPeerSchedulerSha256"]
            or allocation["sglangTraceTpWorkerSha256"] != plan["sglangTraceTpWorkerSha256"]
            or allocation["sglangRunnerSha256"] != plan["sglangRunnerSha256"]):
        raise ValueError("padding run did not launch the sealed runtime and reciprocal order")
    inventory = {row["uuid"].lower() for row in csv.DictReader(captured["gpus.csv"].decode().splitlines(),
                                                              skipinitialspace=True) if "GB300" in row["name"]}
    arms = {arm: check_arm(captures / "arms" / arm, launch["arms"][arm]["files"], arm, plan, program, plan_digest)
            for arm in order}
    workers = {item["gpuUuid"].lower() for item in arms.values()}
    if len(inventory) != 4 or len(workers) != 2 or not workers.issubset(inventory):
        raise ValueError("did not verify the two paired physical GB300 workers")
    return {"schemaVersion": 1, "kind": "gb300-sglang-graph-padding-readback", "jobId": job_id,
            "sequence": plan["sglangTraceSequence"], "allocatedGpuUuids": sorted(inventory),
            "inputManifestSha256": digest, "programSha256": program_sha, "arms": arms,
            "peerReplaySeed": program["peerReplaySeed"], "priorServingGate": program["priorServingGate"],
            "originalServingGate": program["originalServingGate"], "servingQualityVerdict": None,
            "matchedContrasts": contrasts(arms)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    print(json_bytes(check(args.captures, args.stage, args.manifest_sha256, args.job_id)).decode(), end="")
