"""Read only physically realized matched peer contrasts from a sealed SGLang replay."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .check_sglang_step_trace import FILES, manifest_bytes, measured_steps, members_by_offer
from .sglang_decode_graph import AFTER, BEFORE, check_arguments, observed_delta
from .sglang_graph_smoke import KV_BLOCKS, KV_TOKENS, candidate
from .sglang_peer_replay import fingerprint
from .sglang_step_trace import TRACE_NAME
from .sglang_token_drift import checked_bytes


def wave_result(wave: dict, offers: dict, steps: dict, routes: dict, program: dict, mode: str) -> dict:
    slots = sorted(offers.values(), key=lambda row: row["slot"])
    target = slots[program["targetSlot"]]
    target_position = wave["positions"][program["targetSlot"]]
    target_step = steps.get(routes[target["id"]], {}).get(target_position)
    record = {"wave": wave["index"], "repeat": wave["repeat"], "variant": wave["variant"],
              "oldestPosition": wave["oldestPosition"], "candidateTokenSha256": target["tokenSha256"],
              "knownAlternate": target["tokenSha256"] == program["knownAlternateTokenSha256"],
              "exact": target["tokenSha256"] == target["expectedTokenSha256"],
              "firstDifferentGeneratedToken": next((i for i, (actual, frozen) in enumerate(zip(
                  target["tokenIds"], program["targetReferenceTokenIds"], strict=True), 1) if actual != frozen), None)}
    if target_step is None:
        return {**record, "qualified": False, "reason": "missing target fifth-token step"}
    batch, _ = target_step
    by_sgl = {value: key for key, value in routes.items()}
    members = []
    for member in batch["members"]:
        client = offers.get(by_sgl[member["sglangRequestId"]])
        ordinal = member["generatedTokenPosition"]
        prefix = None if client is None or len(client["tokenIds"]) < ordinal - 1 else fingerprint(
            client["tokenIds"][:ordinal - 1])
        members.append({**member, "clientId": by_sgl[member["sglangRequestId"]],
                        "promptOrdinal": client["ordinal"] if client is not None else None,
                        "slot": client["slot"] if client is not None else None, "prefixSha256": prefix})
    record["actualStep"] = {**batch, "members": members}
    if ([member["slot"] for member in members] != list(range(len(wave["ordinals"])))
            or [member["promptOrdinal"] for member in members] != wave["ordinals"]
            or [member["generatedTokenPosition"] for member in members] != wave["positions"]
            or any(member["prefixSha256"] is None for member in members)
            or batch["logicalBatchSize"] != program["logicalBatchSize"]
            or batch["replayMode"] != mode
            or batch["actualGraphBucket"] != (program["graphBucket"] if mode == "FULL" else None)):
        return {**record, "qualified": False, "reason": "realized order, token positions, or bucket differed"}
    record["unchangedPeerPrefixesSha256"] = sha256(json_bytes([
        (member["slot"], member["promptOrdinal"], member["prefixSha256"])
        for member in members if member["slot"] != program["substitutedSlot"]]))
    return {**record, "qualified": True}


def checked_arm(directory: Path, seals: dict, arm: str, plan: dict, program: dict, digest: str) -> dict:
    sealed = {name: checked_bytes(directory / name, checksum) for name, checksum in seals.items()}
    capture = json.loads(sealed["capture.json"])
    runtime = json.loads(sealed["runtime.json"])
    graph = candidate(arm)
    mode = "FULL" if graph else "NONE"
    if (capture["schemaVersion"] != 1 or capture["kind"] != "sglang-peer-replay-capture"
            or capture["planSha256"] != digest or capture["arm"] != arm
            or runtime["cudaVisibleDevice"] != plan["sglangTraceCudaDeviceForArm"][arm]
            or runtime["reportedKvBlocks"] != [KV_BLOCKS] or runtime["ranksPerWorker"] != 1
            or len(runtime["modelDeploymentCards"]) != 1 or runtime["warmupRequests"] != 8):
        raise ValueError("peer replay did not run the sealed single-GPU cell")
    check_arguments(runtime["workerArgv"], graph, kv_pool_tokens=KV_TOKENS)
    trace_dir = "graph-rank-0"
    trace = json.loads(sealed[f"{trace_dir}/{TRACE_NAME}"])
    if any(trace["pid"] != json.loads(sealed[f"{trace_dir}/{name}"])["workerPid"] for name in (BEFORE, AFTER)):
        raise ValueError("peer replay trace came from a different PID")
    counts = observed_delta(directory / trace_dir, graph)
    if graph and not counts["FULL"]:
        raise ValueError("graph launcher never executed full replay")
    steps = measured_steps(trace, counts)
    rows = {row["id"]: row for row in capture["outcomes"]}
    if len(rows) != len(capture["outcomes"]) or len(rows) != len(program["waves"]) * 9:
        raise ValueError("controlled capture lost or duplicated a peer replay offer")
    routes = members_by_offer(sealed["frontend.log"], sealed["worker-0.log"], set(rows),
                              runtime["modelDeploymentCards"][0]["instance_id"])
    if steps.keys() - set(routes.values()):
        raise ValueError("controlled trace includes an unsealed request")
    outcomes = []
    for wave in program["waves"]:
        peer_offers = {}
        for slot, ordinal in enumerate(wave["ordinals"]):
            offer_id = f"drift-{arm}-{wave['index']:03d}-{slot:02d}"
            row = rows[offer_id]
            vector = program["vectors"][ordinal]
            if (row["ordinal"] != ordinal or row["slot"] != slot or row["wave"] != wave["index"]
                    or row["requestBodySha256"] != vector["requestBodySha256"] or row["status"] != "completed"
                    or row["inputTokens"] != len(vector["prompt"]) or row["outputTokens"] != vector["outputTokens"]
                    or row["emittedTokens"] != len(row["tokenIds"]) or row["emittedTokens"] != vector["outputTokens"]
                    or row["tokenSha256"] != fingerprint(row["tokenIds"])):
                raise ValueError(f"controlled peer request or token output drifted for {offer_id}")
            positions = steps.get(routes[offer_id], {})
            if any(member["inputTokens"] != row["inputTokens"] for _, member in positions.values()):
                raise ValueError(f"physical trace used a different prompt length for {offer_id}")
            peer_offers[offer_id] = {**row, "expectedTokenSha256": vector["expectedTokenSha256"]}
        outcomes.append(wave_result(wave, peer_offers, steps, routes, program, mode))
    return {"gpuUuid": trace["gpuUuid"], "requestedMode": mode, "modeStepCounts": counts, "waves": outcomes}


def contrast(arms: dict[str, dict]) -> list[dict]:
    panels = []
    for arm, result in arms.items():
        for oldest in (7, 8):
            waves = [row for row in result["waves"] if row["oldestPosition"] == oldest]
            grouped = {(row["repeat"], row["variant"]): row for row in waves}
            counts = Counter()
            for repeat in sorted({row["repeat"] for row in waves}):
                original = grouped[repeat, "original"]
                substitute = grouped[repeat, "substitute"]
                if (not original["qualified"] or not substitute["qualified"]
                        or original["unchangedPeerPrefixesSha256"] != substitute["unchangedPeerPrefixesSha256"]):
                    continue
                old = "exact" if original["exact"] else "known-alternate" if original["knownAlternate"] else "other"
                new = "exact" if substitute["exact"] else "known-alternate" if substitute["knownAlternate"] else "other"
                counts[(old, new)] += 1
            panels.append({"arm": arm, "gpuUuid": result["gpuUuid"], "mode": result["requestedMode"],
                           "oldestPosition": oldest, "scheduledPairs": len(waves) // 2,
                           "qualifiedWavesByVariant": {
                               name: sum(row["qualified"] and row["variant"] == name for row in waves)
                               for name in ("original", "substitute")},
                           "matchedPrefixContrasts": [{"original": old, "substitute": new, "pairs": count}
                                                      for (old, new), count in sorted(counts.items())]})
    return panels


def check(captures: Path, stage: Path, digest: str, job_id: str) -> dict:
    packet_manifest = checked_bytes(stage / "inputs.sha256", digest)
    packet = manifest_bytes(stage, packet_manifest)
    captured = manifest_bytes(captures, (captures / "trial.sha256").read_bytes(), FILES)
    if captured["plan.json"] != packet["plan.json"] or captured["inputs.sha256"] != packet_manifest:
        raise ValueError("peer replay used a different staged program")
    plan = json.loads(packet["plan.json"])
    plan_digest = sha256(packet["plan.json"])
    program_bytes = packet["runner/peer-replay.json"]
    if sha256(program_bytes) != plan["sglangPeerProgramSha256"]:
        raise ValueError("peer replay program and runtime plan differ")
    program = json.loads(program_bytes)
    runtime_hashes = captured["input-sha256.txt"].splitlines()
    original_hashes = packet["runtime-inputs.sha256"].splitlines()
    overlays = [row.split()[0].decode() for row in runtime_hashes[len(original_hashes):]]
    if (runtime_hashes[:len(original_hashes)] != original_hashes
            or overlays != [plan["sglangRunnerSha256"], plan["sglangTraceTpWorkerSha256"],
                            plan["sglangPeerSchedulerSha256"]]):
        raise ValueError("peer replay changed the image, wheels, or pinned observers")
    launch = json.loads(captured["arms/launch-receipt.json"])
    allocation = json.loads(captured["arms/allocation.json"])
    order = plan["sglangTraceLaunchOrder"]
    if (launch["kind"] != "gb300-sglang-peer-replay-launch" or launch["schemaVersion"] != 1
            or launch["planSha256"] != plan_digest or launch["arms"].keys() != set(order)
            or launch["allocationSha256"] != sha256(captured["arms/allocation.json"])
            or allocation["slurmJobId"] != job_id or allocation["order"] != order
            or allocation["coreSha256"] != plan["nativeCoreSha256"]
            or allocation["modelConfigSha256"] != plan["modelConfigSha256"]
            or allocation["sglang"] != plan["referenceEngineVersion"]
            or allocation["sglangPeerSchedulerSha256"] != plan["sglangPeerSchedulerSha256"]
            or allocation["sglangTraceTpWorkerSha256"] != plan["sglangTraceTpWorkerSha256"]
            or allocation["sglangRunnerSha256"] != plan["sglangRunnerSha256"]):
        raise ValueError("peer replay did not launch the exact traced SGLang runtime")
    inventory = {row["uuid"].lower() for row in csv.DictReader(captured["gpus.csv"].decode().splitlines(),
                                                              skipinitialspace=True) if "GB300" in row["name"]}
    arms = {arm: checked_arm(captures / "arms" / arm, launch["arms"][arm]["files"], arm, plan, program, plan_digest)
            for arm in order}
    zero = {arms[arm]["gpuUuid"].lower() for arm in ("baseline", "engineOnly")}
    one = {arms[arm]["gpuUuid"].lower() for arm in ("routerOnly", "joint")}
    if len(inventory) != 4 or len(zero) != 1 or len(one) != 1 or zero == one or not (zero | one).issubset(inventory):
        raise ValueError("peer replay did not alternate modes on two attested physical GPUs")
    return {"schemaVersion": 1, "kind": "gb300-sglang-peer-replay-readback", "jobId": job_id,
            "inputManifestSha256": digest, "programSha256": plan["sglangPeerProgramSha256"],
            "sequence": plan["sglangTraceSequence"], "allocatedGpuUuids": sorted(inventory),
            "priorServingGate": program["priorServingGate"], "originalServingGate": program["originalServingGate"],
            "servingQualityVerdict": None, "arms": arms, "contrasts": contrast(arms)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    print(json_bytes(check(args.captures, args.stage, args.manifest_sha256, args.job_id)).decode(), end="")
