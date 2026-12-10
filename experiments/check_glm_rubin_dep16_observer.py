"""Check padding votes and sampled receive fences during Rubin AgentX offers."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from dynosim.capture import json_bytes
from .audit_glm_c640 import check, sha256 as file_sha256
from .check_glm_pair_witness import LEAN
from .glm_fixed_offers import PHASES, read_journals
from .glm_rubin_dep16_observer import RECEIVE_SAMPLE_STRIDE, sample_receive_id
from .prepare_glm_rubin_dep16_observer import COORDINATOR, EXECUTOR, HELPER, KIND, PHASES as ARMS, SCOPE, WORLD
from .pin_glm_rubin_dataset import verify_log


def marked_rows(paths, marker):
    for path in paths:
        with path.open(errors="replace") as stream:
            for line in stream:
                if marker in line:
                    yield json.JSONDecoder().raw_decode(line.split(marker, 1)[1])[0]


def timing_window(journals, profile, job_id):
    sends, origins = read_journals(journals, job_id)
    if set(origins) != PHASES or not origins["warmup"] < origins["profiling"]:
        raise ValueError("both ordered AgentX phase origins must be observed")
    profile_times = []
    counts = dict.fromkeys(PHASES, 0)
    seen = set()
    with profile.open() as stream:
        for line in stream:
            meta = json.loads(line)["metadata"]
            phase, request_id = meta["benchmark_phase"], meta["x_request_id"]
            if phase not in PHASES or not isinstance(request_id, str) or not request_id or request_id in seen:
                raise ValueError("native AgentX records must have distinct identities and classified phases")
            seen.add(request_id)
            observed = sends.pop(request_id, None)
            if observed is None and (meta["was_cancelled"] or meta["context_overflow_skip"]):
                continue
            started = meta["request_start_ns"]
            if (observed is None or type(started) is not int or not origins[phase] <= started <= observed[0]
                    or (phase == "warmup" and observed[0] >= origins["profiling"])):
                raise ValueError("the native AgentX profile and send ledger disagree")
            counts[phase] += 1
            if phase == "profiling":
                profile_times.append(observed[0])
    if sends or not all(counts.values()) or min(profile_times) >= max(profile_times):
        raise ValueError("the client ledger must cover native traffic in both phases")
    return min(profile_times), max(profile_times), counts


def checked_packet(packet):
    manifest = json.loads((packet / "packet.json").read_bytes())
    if (manifest.get("kind") != KIND or tuple(manifest["orderedArms"]) != ARMS or manifest["decodeRanks"] != WORLD
            or manifest["scope"] != SCOPE or manifest["paddingSkipEnabled"] is not False):
        raise ValueError("expected a sealed stock DEP16 observer packet")
    overlay = packet / "overlay/manifest.json"
    if file_sha256(overlay) != manifest["fileSha256"]["overlay/manifest.json"]:
        raise ValueError("the observer overlay manifest differs from its packet")
    overlay = json.loads(overlay.read_bytes())["overlaySha256"]
    expected = {EXECUTOR, HELPER}
    if manifest.get("receiveFenceSampleStride") is not None:
        if manifest["receiveFenceSampleStride"] != RECEIVE_SAMPLE_STRIDE:
            raise ValueError("the DEP16 fence sample stride differs from the sealed rule")
        expected.add(COORDINATOR)
    if set(overlay) != expected or any(
            overlay[name] != manifest["fileSha256"][f"overlay/{name}"]
            or overlay[name] != file_sha256(packet / "overlay" / name) for name in overlay):
        raise ValueError("the observer source differs from its packet")
    return manifest, overlay


def receive_fence_samples(logs, header, stride, start, end):
    groups = defaultdict(lambda: defaultdict(list))
    processes = set()
    drops = 0
    identity = header["pid"], header.get("diagnosticHost", header["host"])
    known = {"gen_kv_admission_result", "dyno_dep16_receive_fence", "dyno_dep16_pending_during_forward",
             "gen_receive_start"}
    for row in marked_rows(logs, "[DISAGG_TRANSFER_DIAG] "):
        if (row.get("pid"), row.get("host")) != identity:
            continue
        event = row["event"]
        if event == "diagnostics_events_dropped":
            drops += row["dropped_events"]
            continue
        local_id = row.get("local_request_id")
        if (event not in known or row.get("side") != "gen" or row.get("rank") != 0
                or type(local_id) is not int or local_id < 0 or not sample_receive_id(local_id)):
            continue
        if (row.get("schema_version") != 1 or not isinstance(row.get("process_uuid"), str) or not row["process_uuid"]
                or type(row.get("request_id")) is not int or type(row.get("monotonic_ns")) is not int
                or type(row.get("wall_ns")) is not int):
            raise ValueError("invalid native receive diagnostic identity or clock")
        processes.add(row["process_uuid"])
        if event != "gen_kv_admission_result" or row["outcome"] == "admitted":
            groups[row["process_uuid"], local_id, row["request_id"]][event].append(row)

    coverage = {"sampleStride": stride, "droppedEvents": drops, "sampledProcessCount": len(processes), "incomplete": 0}
    if drops or len(processes) != 1:
        return [], {**coverage, "status": "inconclusive"}
    samples = []
    for (process, local_id, request_id), rows in groups.items():
        admitted = rows["gen_kv_admission_result"]
        receives = rows["gen_receive_start"]
        fences = rows["dyno_dep16_receive_fence"]
        if not any(start <= row["wall_ns"] <= end for row in admitted + receives + fences):
            continue
        if (len(admitted) != 1 or len(receives) != 1 or not fences
                or not all(start <= row["wall_ns"] <= end for row in admitted + receives + fences)):
            coverage["incomplete"] += 1
            continue
        fences = sorted(fences, key=lambda row: row["monotonic_ns"])
        if (any(type(poll.get("ready")) is not bool or type(poll.get("fence_present")) is not bool
                or type(poll.get("query_before_ns")) is not int for poll in fences)
                or not fences[-1]["ready"] or any(poll["ready"] for poll in fences[:-1])
                or any(not poll["fence_present"] for poll in fences[:-1])
                or any(not admitted[0]["monotonic_ns"] <= poll["query_before_ns"] <= poll["monotonic_ns"]
                       for poll in fences)
                or any(previous["monotonic_ns"] > current["query_before_ns"]
                       for previous, current in zip(fences, fences[1:]))):
            coverage["incomplete"] += 1
            continue
        samples.append({"offerId": f"{process}/{local_id}/{request_id}", "admittedNs": admitted[0]["monotonic_ns"],
                        "receiveStartNs": receives[0]["monotonic_ns"], "firstReadyAfterNs": fences[-1]["monotonic_ns"],
                        "firstReadyBeforeNs": fences[-1]["query_before_ns"],
                        "lastPendingBeforeNs": fences[-2]["query_before_ns"] if len(fences) > 1 else None,
                        "forwards": sorted(({"startNs": row["forward_begin_ns"], "endNs": row["monotonic_ns"],
                                             "realRows": row["real_rows"]}
                                            for row in rows["dyno_dep16_pending_during_forward"]),
                                           key=lambda row: row["startNs"])})
    return samples, {**coverage, "status": "joined" if samples else "inconclusive"}


def check_capture(packet, tape, client_log, decode_logs, journals, profile, lean):
    manifest, overlay = checked_packet(packet)
    with tape.open() as stream:
        header = json.loads(stream.readline())
        blocks = [json.loads(line) for line in stream]
    job, host, boot = (header[key] for key in ("jobId", "host", "bootId"))
    if (not isinstance(job, str) or not re.fullmatch(r"[0-9]+", job) or not host or not boot
            or header["event"] != "start" or header["rank"] != 0 or header["world"] != WORLD
            or any(row["event"] != "block" for row in blocks)):
        raise ValueError("expected one journal from the 16-rank decode leader")
    placements = {(row["jobId"], row["host"], row["bootId"])
                  for row in marked_rows((client_log,), "DYNO_LEAN_RUBIN_CLIENT ")}
    if placements != {(job, host, boot)}:
        raise ValueError("the AgentX client and decode leader did not attest to the same host and boot")
    verify_log(client_log, job, manifest["workload"])
    modules = {"tensorrt_llm._torch.pyexecutor.py_executor": overlay[EXECUTOR],
               "tensorrt_llm.dyno_lean_glm_dep16": overlay[HELPER]}
    if COORDINATOR in overlay:
        modules["tensorrt_llm._torch.disaggregation.orchestration.coordinator"] = overlay[COORDINATOR]
    imports = {(row["module"], row["sha256"]) for row in marked_rows(decode_logs, "DYNO_LEAN_GLM_IMPORT ")
               if row.get("scope") == f"{SCOPE}/{job}/{host}" and row.get("pid") == header["pid"]}
    if imports != set(modules.items()):
        raise ValueError("the decode leader did not load the sealed observer sources")
    start, end, counts = timing_window(journals, profile, job)
    witness = {"schemaVersion": 1, "kind": "glm-rubin-dep16-padding-observer", "profileStartUnixNs": start,
               "profileEndUnixNs": end, "blocks": blocks}
    fence_coverage = None
    if stride := manifest.get("receiveFenceSampleStride"):
        witness["fenceSamples"], fence_coverage = receive_fence_samples(decode_logs, header, stride, start, end)
    verdict = check(lean, witness, ("accepted", "inconclusive", "rejected"), command="check-glm-dep16-padding-observer")
    result = {"schemaVersion": 1, "kind": "glm-rubin-dep16-padding-capture", "slurmJobId": job,
              "status": "checked_observation" if verdict["status"] == "accepted" else verdict["status"],
              "scope": "Stock opportunity inside the timed HTTP send interval, with stock overhead controls still required",
              "sourceSha256": file_sha256(tape), "clientProfileSha256": file_sha256(profile),
              "witnessSha256": sha256(json_bytes(witness)).hexdigest(), "capturedOffers": counts, "leanVerdict": verdict}
    if fence_coverage is not None:
        result["receiveFenceCoverage"] = fence_coverage
    return result, witness


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("packet", "tape", "client_log", "journals", "profile", "output", "witness"):
        parser.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--decode-logs", nargs="+", type=Path, required=True)
    parser.add_argument("--lean", default=LEAN, type=Path)
    args = parser.parse_args()
    result, witness = check_capture(args.packet, args.tape, args.client_log, args.decode_logs, args.journals,
                                    args.profile, args.lean)
    args.output.write_bytes(json_bytes(result))
    args.witness.write_bytes(json_bytes(witness))
