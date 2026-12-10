"""Attribute GLM c640 stock prefill time to independently joined native rank events."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

from dynosim.capture import json_bytes
from . import audit_glm_c640 as audit
from .check_glm_c640_serving_result import read_json
from .check_glm_first_token_tap import RANK_TAPE, RANK_TAPE_LOST, read_content_journal, reconcile_client, summarize as summarize_tokens
from .check_glm_pair_witness import LEAN
from .check_glm_prefill_trace import RANK_EVENTS, join, profile_path, read_events, verify
from .check_glm_prefill_observer_envelope import qualify as qualify_observers
from .glm_agentx_first_content_capture import OUTPUT_DIRECTORY
from .glm_agentx_send_capture import SENDS_DIR
from .glm_c640_tail_coverage import P90_TARGET_NS
from .glm_fixed_offers import audit_observed_sends, read_journals
from .glm_nsys_prefill import attested_symbols, collect_by_marker
from .glm_phase_profile_control import NS, checked_window, seconds_ns
from .prepare_glm_c640_overlap import REFERENCE_STACK
from .stage_glm_prefill_trace import ADAPTER, EXECUTOR, GRAPH_LAUNCH_PROBE, GRPC, MOVER, PROBE, RESULT, REVISION


IMPORT_MARKER = "DYNO_LEAN_GLM_IMPORT "
MODULES = {file: file.removesuffix(".py").replace("/", ".") for file in (PROBE, GRPC, ADAPTER, EXECUTOR)}
RANK_MODULES = {MODULES[file] for file in (PROBE, ADAPTER, EXECUTOR)}
RPC_MODULES = {MODULES[file] for file in (PROBE, GRPC)}


def checked_events(path, host, job, overlay):
    scope = f"glm-c640/{job}/"
    imports = defaultdict(set)
    digests = {name: overlay[file] for file, name in MODULES.items()}
    mover_module = "kv_pool.mover.nixl"
    if MOVER in overlay:
        digests[mover_module] = overlay[MOVER]
    graph_module = "tensorrt_llm.dyno_lean_glm_graph_launch_marker"
    if GRAPH_LAUNCH_PROBE in overlay:
        digests[graph_module] = overlay[GRAPH_LAUNCH_PROBE]
    result_module = RESULT.removesuffix(".py").replace("/", ".")
    if RESULT in overlay:
        digests[result_module] = overlay[RESULT]
    with path.open(errors="replace") as stream:
        for line in stream:
            if IMPORT_MARKER not in line:
                continue
            line = audit.ANSI.sub("", line).strip()
            if line.startswith("{"):
                line = json.loads(line).get("message", "")
            row = json.JSONDecoder().raw_decode(line.split(IMPORT_MARKER, 1)[1])[0]
            module = row["module"]
            if (not row["scope"].startswith(scope) or (host is not None and row["scope"] != scope + host)
                    or "overlapMode" in row
                    or module in digests and row["sha256"] != digests[module]):
                raise ValueError(f"unexpected import identity in {path.name}")
            imports[row["scope"], row["pid"]].add(module)
    for row in read_events((path,)):
        native = row["event"]
        required = {MODULES[PROBE]}
        if native == "rpc":
            required = RPC_MODULES
        elif native in (*RANK_EVENTS, "workspace", "workspaceForward"):
            required = RANK_MODULES
        elif native == "firstTokenContextResult":
            required |= {result_module}
        elif native in ("firstTokenImport", "firstTokenResponseGather", "firstTokenGatherOwners", "firstTokenGatherOwnersGap",
                        RANK_TAPE, RANK_TAPE_LOST):
            required |= {MODULES[EXECUTOR]}
        elif native.startswith("firstToken"):
            required = RPC_MODULES
        if native == "forward" and row.get("marker") and GRAPH_LAUNCH_PROBE in overlay:
            required = required | {graph_module}
        if native == "poolLoad" and not row["failed"] and MOVER in overlay:
            required = required | {mover_module}
            if any(group["peer"] != row["localPeer"] and not group.get("observedTransfers")
                   for group in row["peerGroups"]):
                raise ValueError(f"a remote peer read is missing its native transfer windows in {path.name}")
        if (row["scope"] != scope + row["hostname"] or (host is not None and row["hostname"] != host)
                or not required <= imports[row["scope"], row["pid"]]):
            raise ValueError(f"native event lacks a verified worker import in {path.name}")
        yield row


def link_ranks(outcomes, linked):
    by_offer = defaultdict(lambda: defaultdict(list))
    for request, rank, timing in linked:
        by_offer[request][rank].append(timing)
    coverage = Counter(offersWithAnyRank=len(by_offer))
    for request, ranks in by_offer.items():
        if set(ranks) != set(range(4)) or any(len(rows) != 1 for rows in ranks.values()):
            coverage["missingOrRepeatedRank"] += 1
            continue
        native = [{**ranks[rank][0], "rank": rank} for rank in range(4)]
        outcome = outcomes[request]
        if any(row["forwardNs"] - row["queuedNs"] > outcome["stages"]["prefillGenerateNs"] for row in native):
            coverage["outsidePrefillTimeBudget"] += 1
            continue
        outcome["prefillNative"] = native
        coverage["offersWithAllFourRanks"] += 1
    return dict(coverage)


def join_full_prefill_workers(worker_events, attempts, linked, workspace_rows):
    """Join one physical host at a time and require forward observations from each rank."""
    def observed(events, ranks):
        for event in events:
            if event["event"] == "forward":
                ranks.add(event["rank"])
            yield event

    by_worker = {}
    totals = {"events": Counter(), "rankLoadCoverage": Counter(), "workspaceCoverage": Counter()}
    for worker, events in worker_events:
        ranks = set()
        _, summary = join(observed(events, ranks), attempts=attempts, linked_rows=linked,
                          workspace_rows=workspace_rows)
        if ranks != set(range(4)) or summary["nvtxMarkers"]:
            raise ValueError(f"{worker} requires plain host forward observations from all four ranks")
        by_worker[worker] = {"forwardRanks": sorted(ranks), **summary}
        for field, counter in totals.items():
            counter.update(summary[field])
    if len(by_worker) != 4:
        raise ValueError("full prefill host capture requires all four physical workers")
    return {**{field: dict(counter) for field, counter in totals.items()},
            "joinedRequests": len({offer for offer, _, _ in linked}), "nvtxMarkers": 0,
            "expectedRequestsWithoutJoinedLoad": None, "byWorker": by_worker}


def attach_device_issues(profiles, anchors, linked, *, consumer_symbols=(), symbol_inventory=None,
                         graph_launch_stream_markers=False):
    device, coverage = collect_by_marker(profiles, {marker: timing[:3] for marker, timing in anchors.items()},
                                         consumer_symbols=consumer_symbols, symbol_inventory=symbol_inventory,
                                         graph_launch_stream_markers=graph_launch_stream_markers)
    for _, _, timing in linked:
        marker = timing.pop("deviceMarker", None)
        if marker in device:
            timing["gpuIssue"] = {"markerPushedNs": anchors[marker][4], "profiler": device[marker]}
    return coverage


def prefill_capture_sessions(workers, hosts, job):
    sessions = set()
    marker = re.compile(r"DYNO_LEAN_GLM_CUDA_PROFILE (\d+) (\S+) --session-new=(srtctl-[\w-]+)")
    for worker, path in workers.items():
        worker_sessions = set()
        with path.open(errors="replace") as stream:
            for line in stream:
                if capture := marker.search(audit.ANSI.sub("", line)):
                    identity, host, session = capture.groups()
                    if identity != job or host != hosts[worker] or session in sessions or session in worker_sessions:
                        raise ValueError("a CUDA profile session was stale, duplicated or came from another worker")
                    worker_sessions.add(session)
        if not worker_sessions:
            raise ValueError(f"{worker} did not launch the sealed CUDA graph-node profiler")
        sessions.update(worker_sessions)
    return sessions


def match_profile_observer(receipt, job, input_digests, send_digest, *, phase="gpu-profile"):
    arm = next((row for row in receipt["arms"] if row["phase"] == phase), None)
    if (arm is None or arm["jobId"] != job or arm["inputSha256"] != input_digests
            or arm["sendReceiptSha256"] != send_digest):
        reason = "different_host_trace" if phase == "host-trace" else "different_profile"
        return {"status": "inconclusive", "reason": f"observer_evidence_for_a_{reason}"}
    verdict = receipt["leanVerdict"]
    return {"status": verdict["status"], "reason": verdict["reason"],
            "classification": verdict["details"].get("classification"), "observerPacketSha256": receipt["packetSha256"]}


def qualify(packet, job_path, benchmark_path, client, trace, logs, fingerprints, lean, *, profiles=(),
            window_receipt=None, reader_catalog=None, send_journals=None, observer_runs=None, host_ceiling=False,
            first_content=None, decode_logs=(), rank_timing=None):
    planned = read_json(packet / "packet.json")
    overlay_path = packet / "overlay/manifest.json"
    overlay_sha = audit.sha256(overlay_path)
    if (planned.get("kind") != "glm-c640-capture-packet" or planned.get("sourceRevision") != REVISION
            or planned["allocation"] != {"nodes": 12, "gpus": 48, "concurrency": 640}
            or overlay_sha != planned["fileSha256"]["overlay/manifest.json"]):
        raise ValueError("expected a sealed stock c640 capture packet")
    if host_ceiling and (profiles or not planned.get("fullPrefillHostCapture")
                         or not planned.get("peerPairEligibilityObservations") or observer_runs is None
                         or planned.get("outputParityJournal") != OUTPUT_DIRECTORY):
        raise ValueError("the host ceiling needs the sealed full host trace and its exact-output stock controls")
    joint = first_content is not None
    if joint != bool(decode_logs) or (joint and (not host_ceiling or not planned.get("firstTokenChainCapture")
                                                or not planned.get("firstTokenSidecarPair"))):
        raise ValueError("joint attribution requires the sealed combined host trace, first content and decode logs")
    if rank_timing is not None and (not joint or not planned.get("firstTokenRankTiming")):
        raise ValueError("the rank timing journals require the sealed combined host capture")
    overlay = read_json(overlay_path)["overlaySha256"]
    if (MOVER in overlay) != planned.get("nativeTransferObservations", False):
        raise ValueError("stock NIXL transfer capture does not match the sealed recipe")
    graph_launch_streams = planned.get("graphLaunchStreamMarkers", False)
    if (GRAPH_LAUNCH_PROBE in overlay) != graph_launch_streams:
        raise ValueError("graph launch-stream observations do not match the sealed recipe")
    job, benchmark = read_json(job_path), read_json(benchmark_path)
    job_id = str(job["slurm_job_id"])
    versions = job["versions"]
    identity = planned["identity"]
    catalog_name = "kv-reader-symbols.json"
    catalog_sha = planned["fileSha256"].get(catalog_name)
    consumer_symbols = ()
    if catalog_sha is not None:
        catalog_path = packet / catalog_name
        if audit.sha256(catalog_path) != catalog_sha:
            raise ValueError("KV-reader symbol catalog differs from the sealed recipe")
        if reader_catalog is not None and audit.sha256(reader_catalog) != catalog_sha:
            raise ValueError("an offline KV-reader catalog cannot override the sealed catalog")
        consumer_symbols = attested_symbols(read_json(catalog_path), REVISION, identity["container"]["image"])
    elif reader_catalog is not None:
        if not graph_launch_streams or not profiles:
            raise ValueError("an offline catalog needs a sealed graph launch-stream capture and its CUDA exports")
        catalog_sha = audit.sha256(reader_catalog)
        consumer_symbols = attested_symbols(read_json(reader_catalog), REVISION, identity["container"]["image"])
    if (not re.fullmatch(r"[0-9]+", job_id) or job["outcome"] != "success" or job["conc"] != 640
            or benchmark["conc"] != 640 or benchmark["num_gpus"] != 48
            or job["recipe_fingerprint"] != benchmark["recipe_fingerprint"]
            or versions["image_digest"] != identity["container"]["image"].split("@", 1)[1]
            or [versions[key] for key in ("inferencex_sha", "srt_slurm_sha", "agentx_harness")]
            != [REFERENCE_STACK[key] for key in ("inferencex", "srtSlurm", "agentxHarness")]):
        raise ValueError("job and benchmark reports must identify the measured c640 stack")
    for file in fingerprints.values():
        fingerprint = read_json(file)
        if (fingerprint["model"]["hf_revision"] != identity["model"]["revision"]
                or fingerprint["frameworks"] != identity["frameworks"]):
            raise ValueError(f"checkpoint or framework versions drifted in {file.name}")
    outcomes, phases = audit.clients(client, include_first_output=joint)
    accounting = benchmark["request_accounting"]
    with ZipFile(client) as archive:
        window = json.loads(archive.read(audit.PROFILE_WINDOW))
    start, end = window["benchmark_start_time_unix"], window["benchmark_end_time_unix"]
    slurm_start = datetime.fromisoformat(job["slurm_started_at"]).timestamp()
    slurm_end = datetime.fromisoformat(job["slurm_ended_at"]).timestamp()
    if (window["max_concurrency"] != 640 or window["completed"] != len(outcomes)
            or (len(outcomes), phases["warmup"], sum(phases.values())) != (
                accounting["records_profiled"], accounting["records_warmup_dropped"], accounting["records_total"])
            or not slurm_start <= start < end <= slurm_end):
        raise ValueError("the completed client ledger must match the Slurm benchmark window")
    capture = planned.get("httpSendJournal")
    if capture not in (None, SENDS_DIR) or (capture is not None) != (send_journals is not None):
        raise ValueError("supply native HTTP journals for the sealed client capture")
    http = {}
    if send_journals is not None:
        allocation = (round(slurm_start * NS), round(slurm_end * NS))
        http = {"observedHttpSends": audit_observed_sends(send_journals, client, job_id, allocation)}
    input_digests = {name: audit.sha256(path) for name, path in (
        ("job", job_path), ("benchmark", benchmark_path), ("client", client))}
    comparison = {}
    measuring_overlap = bool(profiles and consumer_symbols and planned.get("nativeTransferObservations"))
    if measuring_overlap or host_ceiling:
        comparison = {"status": "inconclusive", "reason": "missing_matched_stock_and_output_controls"}
        if observer_runs is not None and planned.get("outputParityJournal") == OUTPUT_DIRECTORY and http:
            try:
                observers = qualify_observers(packet, observer_runs, lean, host_only=host_ceiling)
            except (BadZipFile, OSError, KeyError, ValueError) as error:
                comparison = {"status": "inconclusive", "reason": "observer_controls_unusable", "detail": str(error)}
            else:
                comparison = match_profile_observer(observers, job_id, input_digests,
                                                    http["observedHttpSends"]["sendReceiptSha256"],
                                                    phase="host-trace" if host_ceiling else "gpu-profile")
    worker_zero, = (path for path in logs if path.name.endswith("_prefill_w0.out"))
    workers = audit.prefill_logs(worker_zero, [path for path in logs if path != worker_zero])
    if len(workers) != 4 or len(logs) != 4:
        raise ValueError("expected four native prefill worker logs")
    endpoints = audit.prefill_endpoints(workers)
    hosts = {worker: host for worker, host in endpoints.values()}
    profile_window = None
    if profiles and planned.get("profileWindowBasis") == "agentx-profiling-phase":
        if window_receipt is None or len(set(hosts.values())) != 4 or {host for host, _ in profiles} != set(hosts.values()):
            raise ValueError("the phase-relative trace needs a window receipt and profiler input from all four prefill hosts")
        window_check = checked_window(read_json(window_receipt), job_id, seconds_ns(planned["profileDelaySecs"]),
                                      planned["profileDurationSecs"] * NS, measured=(round(start * NS), round(end * NS)))
        prefill_sessions = prefill_capture_sessions(workers, hosts, job_id)
        if not prefill_sessions <= set(window_check["acknowledgedSessions"]):
            raise ValueError("at least one prefill CUDA session did not acknowledge the common window")
        profile_window = {**window_check, "sha256": audit.sha256(window_receipt),
                          "prefillCudaSessions": sorted(prefill_sessions)}
    elif window_receipt is not None:
        raise ValueError("the profiler window receipt requires a phase-relative GPU capture packet")
    groups, _ = audit.traces(trace, outcomes)
    attempts = {}
    token_attempts = {} if joint else None
    coverage, placement = audit.correlate(groups, outcomes, endpoints, attempts=attempts,
                                          first_token_attempts=token_attempts)
    del groups
    linked = []
    workspace_rows = []
    anchors = {} if profiles else None
    worker_events = ((worker, checked_events(path, hosts[worker], job_id, overlay)) for worker, path in workers.items())
    if planned.get("fullPrefillHostCapture") and not profiles:
        native = join_full_prefill_workers(worker_events, attempts, linked, workspace_rows)
    else:
        events = (row for _, worker_rows in worker_events for row in worker_rows)
        _, native = join(events, attempts=attempts, linked_rows=linked, device_anchors=anchors, workspace_rows=workspace_rows)
    if planned.get("peerPairEligibilityObservations") and any(
            row.get("leaseDeadlineNs") is None or not (reads := row.get("peerReads")) or
            any(type(group.get("nextPairEligible")) is not bool for group in reads["groups"])
            for _, _, row in linked):
        raise ValueError("the sealed stock observer omitted lease or pair eligibility evidence")
    workspace = ({"workspaceLeanVerdict": verify(lean, workspace_rows, kind="prefill-workspace")}
                 if workspace_rows else {})
    profiler = {}
    if profiles:
        inventory = None if consumer_symbols else {}
        profiler = {"profilerCoverage": attach_device_issues(profiles, anchors, linked, consumer_symbols=consumer_symbols,
                                                            symbol_inventory=inventory,
                                                            graph_launch_stream_markers=graph_launch_streams),
                    "profilerTarget": "attested KV-reader symbols" if consumer_symbols else "first correlated forward kernel",
                    "profileInputs": [{"host": host, "sha256": audit.sha256(path)} for host, path in profiles]}
        if inventory is not None:
            profiler["forwardSymbolInventory"] = inventory
        if catalog_sha is not None:
            profiler["kvReaderSymbolCatalogSha256"] = catalog_sha
        if profile_window is not None:
            profiler["acknowledgedPhaseWindow"] = profile_window
    rank_coverage = link_ranks(outcomes, linked)
    payload = {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": [
        {key: row.get(key) for key in ("clientTtftNs", "reportedPrompt", "stages", "prefillNative")}
        for row in outcomes.values()]}
    if comparison.get("status") == "accepted" and comparison.get("classification") == "within_stock_repeat_range":
        payload["hostPeerOverlapTargetNs" if host_ceiling else "p90TargetNs"] = P90_TARGET_NS
    verdict = audit.check(lean, payload, "accepted")
    details = verdict["details"]
    if (details["joinedRequests"] != coverage.get("joined", 0)
            or details.get("nativePrefill", {}).get("offersWithAllFourRanks", 0) != rank_coverage.get("offersWithAllFourRanks", 0)
            or abs(details["clientP90Ns"] - benchmark["request_metrics"]["latency"]["ttft"]["p90"] * 1e9) > audit.NS_PER_MS):
        raise ValueError("Lean and native benchmark reports disagree about the joined window")
    token_evidence = {}
    if joint:
        sends, _ = read_journals(send_journals, job_id)
        bound = {}
        content = reconcile_client(read_content_journal(first_content), outcomes, sends, job_id, bound_tokens=bound)
        checked_chains = {}
        sources = [(path, hosts[worker]) for worker, path in workers.items()] + [(path, None) for path in decode_logs]
        token_events = (row for path, host in sources for row in checked_events(path, host, job_id, overlay)
                        if row["event"].startswith("firstToken") or row["event"] == "limit")
        token_summary = summarize_tokens(token_events, job_id, attempts=token_attempts, bound_tokens=bound,
                                         lean=lean, checked_chains=checked_chains, rank_timing=rank_timing,
                                         release_profile=(outcomes, P90_TARGET_NS) if "hostPeerOverlapTargetNs" in payload else None)
        if planned.get("firstTokenFormatterBoundary") and any("formatter" not in chain for chain in checked_chains.values()):
            raise ValueError("a checked token chain is missing the sealed formatter boundary")
        if planned.get("firstTokenSelectiveFlush") and any(
                "mergedNs" in queue and "selectiveEligible" not in queue for queue in
                (chain.get("responseGather", {}).get("transferQueue", {}) for chain in checked_chains.values())):
            raise ValueError("a checked transfer merge is missing the sealed selective release observation")
        token_evidence = {"firstTokenEvidence": token_summary, "firstContentCoverage": content,
                          "tokenInputSha256": {str(path): audit.sha256(path) for path in
                                               (*decode_logs, *sorted(first_content.glob("*.jsonl")))}}
        if "hostPeerOverlapTargetNs" in payload:
            witness = {"schemaVersion": 1, "kind": "serving-joint-host-ceiling", "targetNs": P90_TARGET_NS,
                       "offers": [{"offerId": offer, "timing": row, "firstToken": checked_chains.get(offer)}
                                  for offer, row in zip(outcomes, payload["rows"], strict=True)]}
            token_evidence["jointHostCeiling"] = audit.check(lean, witness, "accepted",
                                                           command="check-serving-joint-host-ceiling")
    return {"schemaVersion": 1, "kind": "glm-c640-prefill-attribution", "slurmJobId": job_id,
            "measurementScope": "stock client and native prefill host timings",
            "clientCoverage": coverage, "placementCoverage": placement, "nativeCoverage": native,
            "rankCoverage": rank_coverage, "leanVerdict": verdict, "overlayManifestSha256": overlay_sha,
            **workspace, **http, **profiler, **token_evidence,
            **({"matchedObserverComparison": comparison} if comparison else {}),
            "inputSha256": input_digests | {name: audit.sha256(path) for name, path in (
                ("trace", trace), *workers.items(), *fingerprints.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "job", "benchmark", "client", "trace", "prefill-fingerprint", "decode-fingerprint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prefill-log", type=Path, action="append", required=True)
    parser.add_argument("--nsys", type=profile_path, action="append", default=[], metavar="HOST=SQLITE")
    parser.add_argument("--profile-window-receipt", type=Path, help="bench-side acknowledged Nsight window")
    parser.add_argument("--send-journals", type=Path, help="native HTTP journal directory from the sealed client capture")
    parser.add_argument("--kv-reader-symbols", type=Path, help="attested offline catalog for a sealed launch-stream capture")
    parser.add_argument("--observer-runs", type=Path, help="matched arm directories with exact completion digests")
    parser.add_argument("--host-ceiling", action="store_true",
                        help="screen peer overlap from the full host trace and two exact-output stock controls")
    parser.add_argument("--first-content", type=Path, help="native first-content journal for a joint host trace")
    parser.add_argument("--decode-log", type=Path, action="append", default=[], help="decode logs for the joint host trace")
    parser.add_argument("--rank-timing", type=Path, help="native decode rank timing tape directory from the host trace")
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    fingerprints = {"prefillFingerprint": args.prefill_fingerprint, "decodeFingerprint": args.decode_fingerprint}
    result = qualify(args.packet, args.job, args.benchmark, args.client, args.trace, args.prefill_log,
                     fingerprints, args.lean, profiles=args.nsys, window_receipt=args.profile_window_receipt,
                     reader_catalog=args.kv_reader_symbols, send_journals=args.send_journals,
                     observer_runs=args.observer_runs, host_ceiling=args.host_ceiling,
                     first_content=args.first_content, decode_logs=args.decode_log, rank_timing=args.rank_timing)
    args.output.write_bytes(json_bytes(result))
    details = result["leanVerdict"]["details"]
    if decision := details.get("peerOverlapP90Decision"):
        return int(decision["classification"] == "unresolved_by_capture")
    if decision := details.get("hostPeerOverlapCeiling"):
        return int(decision["classification"] == "target_remains_possible_under_host_ceiling")
    if result.get("matchedObserverComparison"):
        return 3
    checked = details.get("nativePrefill", {})
    if args.nsys and result.get("kvReaderSymbolCatalogSha256"):
        deps = checked.get("nativeTransferDependencyReplay", {})
        return 0 if deps.get("offersWithAllFourObservedReaderDependencies") else 1
    required = "rankLoadsWithDeviceIssue" if args.nsys else "offersWithAllFourRanks"
    return 0 if checked.get(required) else 1


if __name__ == "__main__":
    raise SystemExit(main())
