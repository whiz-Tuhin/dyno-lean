"""Exercise the pinned Kimi decode scheduler hooks and NIXL worker returns on CPU."""

import argparse
import ast
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from dynosim.capture import json_bytes
from . import vllm_kimi_decode_handoff as handoff
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .check_prefill_reuse_shadow import join
from .kimi_agentx_decode_join import decode_handoffs
from .stage_kimi_decode_handoff import NIXL_BASE, REQUEST, SCHEDULER, stage
from .vllm_prefill_reuse_shadow import MARKER as PREFILL_MARKER


def hooks(path):
    tree = ast.parse(path.read_bytes())
    return {ast.unparse(node.body[0].value.func).split(".")[-1]:
                compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec")
            for node in ast.walk(tree) if isinstance(node, ast.If) and ast.unparse(node.test) == "handoff.ENABLED"
            and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Call)}


def nixl_result_method(path):
    tree = ast.parse(path.read_bytes())
    method, = (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "get_transfer_results")
    ns = {"handoff": handoff, "defaultdict": defaultdict, "KVConnectorTransferResults": Record}
    module = ast.parse("from __future__ import annotations")
    module.body.append(method)
    exec(compile(module, str(path), "exec"), ns)
    return ns["get_transfer_results"]


def worker_output(method, rank, failed=False):
    attempt = "decode-attempt"
    calls = []
    meta = Record(remote=Record(engine_id="prefill-engine", request_id="prefill-attempt"), region_blocks_to_zero=([],))
    worker = Record(transfer_topo=True, _recving_transfers={}, _recv_failures=set(), _replicated_pcp_done_sending=set(),
                    _get_new_notifs=set, _pop_done_transfers=lambda _: ({attempt}, {attempt} if failed else set()),
                    _failed_recv_reqs=Record(empty=lambda: True), _recving_metadata={attempt: meta},
                    _pending_recv_notifs={}, _is_hma_required=True, use_host_buffer=False,
                    _send_pending_recv_notifs=lambda _: calls.append("ack"),
                    _zero_region_blocks=lambda _: calls.append("fixup"),
                    _sync_device_after_direct_recv=lambda _: calls.append("visibility"),
                    _reap_expired_send_leases=lambda _: calls.append("reap"), _cleanup_remote_engines=lambda: None,
                    engine_id="decode-engine", tp_rank=rank, dcp_rank=rank, world_size=8, dcp_size=8, pcp_size=1, pp_size=1)
    # The pinned logger is irrelevant to connector outcomes.
    return vars(method(worker)), calls


def scheduler_output(request_hooks, scheduler_hooks, *, failed=False, selected="NixlPullConnector", stale=False,
                     repeated_load=False, expected_ranks=None):
    incoming = Record(external_req_id="context", resumable=False)
    native = Record(request_id="decode-attempt", num_preemptions=0, status="running",
                    kv_transfer_params={"do_remote_prefill": True, "remote_request_id": "prefill-attempt",
                                        "remote_engine_id": "prefill-engine"})
    child = type(selected, (), {"engine_id": "decode-engine"})()
    connector = type("MultiConnector", (), {"_requests_to_connector": {native.request_id: 0}, "_connectors": (child,)})()
    scheduler = Record(connector=connector)
    output = Record(failed_recving={native.request_id} if failed else (), expected_finished_count=expected_ranks)
    statuses = Record(FINISHED_ERROR="failed")
    ns = {"handoff": handoff, "self": scheduler, "request": native, "req": native, "num_external_computed_tokens": 63,
          "dyno_lean_turn": None, "num_new_tokens": 1, "draft_slots": 4, "context_pages": 1,
          "kv_connector_output": output, "new_token_ids": [9], "output_is_stale": stale, "RequestStatus": statuses}
    with patch.object(handoff, "monotonic_ns", side_effect=(100, 150, 175, 200)):
        exec(request_hooks["remember"], {"handoff": handoff, "native": native, "request": incoming})
        # The pull scheduler clears the flag after allocating the NIXL receive.
        native.kv_transfer_params["do_remote_prefill"] = False
        phases = ["pending", "pending"] if repeated_load else ["pending"]
        for phase in (*phases, "reported", "admitted", "first_result"):
            exec(scheduler_hooks[phase], ns)


def qualify(source, lean):
    with TemporaryDirectory(prefix="kimi-agentx-decode-") as directory:
        overlay = Path(directory) / "overlay"
        manifest = stage(source, overlay)
        baseline, observed = (nixl_result_method(root / NIXL_BASE) for root in (source, overlay))
        logger = Record(debug=lambda *args: None, warning=lambda *args: None)
        baseline.__globals__["logger"] = observed.__globals__["logger"] = logger
        request, scheduler = hooks(overlay / REQUEST), hooks(overlay / SCHEDULER)
        logs = []
        with (patch.object(handoff, "ENABLED", True),
              patch.object(handoff.LOGGER, "info", side_effect=lambda _, marker, body: logs.append(marker + body))):
            with patch.object(handoff, "clock_domain", return_value="a" * 64):
                scheduler_output(request, scheduler)
                for control in ({"failed": True}, {"selected": "MooncakeStoreConnector"}, {"stale": True},
                                {"repeated_load": True}):
                    scheduler_output(request, scheduler, **control)
            if len(logs) != 1:
                raise ValueError("failed, stale, repeated or Mooncake-selected receive supplied timing")
            for rank in range(8):
                local = rank < 4
                with (patch.object(handoff, "clock_domain", return_value=("a" if local else "b") * 64),
                      patch.object(handoff, "monotonic_ns", return_value=130 if local else 3_500),
                      patch.object(handoff.os, "getpid", return_value=rank + 1)):
                    result = worker_output(observed, rank)
                    if result != worker_output(baseline, rank) or result[1] != ["ack", "fixup", "visibility", "reap"]:
                        raise ValueError("the observer changed native receive-side outcomes")
                    if worker_output(observed, rank, failed=True) != worker_output(baseline, rank, failed=True):
                        raise ValueError("the observer changed native failed-read outcomes")
        if len(logs) != 9:
            raise ValueError("failed workers emitted evidence or a successful rank was lost")

    frontend = {"offer": {"request_id": "context", "input_tokens": 64,
                          "worker": {"prefill_worker_id": 5, "prefill_dp_rank": 0, "decode_worker_id": 12}}}
    prefill = {"schemaVersion": 1, "requestId": "context", "attemptId": "prefill-attempt", "scope": "prefill",
               "engineDpRank": 0, "promptTokens": 64, "localCachedTokens": 32, "externalCachedTokens": 0}

    def artifact(lines):
        decoded, _ = decode_handoffs(["\n".join(lines).encode()], frontend)
        native = [(PREFILL_MARKER + json.dumps(prefill)).encode()]
        rows, _ = join(frontend, b"", native, {("prefill", 0): (5, 0)}, decode_handoffs=decoded)
        rows[0]["frontendTtftNs"] = 250
        return {"kind": "prefill-reuse-shadow", "schemaVersion": 1, "offers": rows}

    def verify(evidence, status="inconclusive"):
        return check(lean, evidence, status, command="check-prefill-reuse-shadow")

    record = artifact(logs)
    complete = verify(record)["details"]["decodeHandoff"]
    if complete != {"prefillAttempts": 1, "matchedDecodeAttempts": 1, "allEightNixlReturns": 1,
                    "pendingToReadyP90Ns": 50, "readyToAdmissionP90Ns": 25, "admissionToFirstResultP90Ns": 25}:
        raise ValueError("Lean did not use only the engine-local intervals from the all-rank receive")
    partial = verify(artifact(logs[:-1]))["details"]["decodeHandoff"]
    if partial["allEightNixlReturns"] or partial["pendingToReadyP90Ns"] is not None:
        raise ValueError("a partial group supplied an all-rank interval")
    prefill["attemptId"] = "different-prefill"
    if verify(artifact(logs))["details"]["decodeHandoff"]["matchedDecodeAttempts"]:
        raise ValueError("the same context reused another prefill attempt")
    for field, value in (("readyNs", 176), ("prefillAttempt", "f" * 64)):
        altered = deepcopy(record)
        altered["offers"][0]["native"]["decodeHandoff"][field] = value
        if verify(altered, "rejected")["reason"] != "invalid_prefill_reuse_shadow_evidence":
            raise ValueError(f"Lean did not reject the altered {field}")
    return {"schemaVersion": 1, "kind": "kimi-agentx-decode-handoff-fixture", "engineRevision": manifest["engineRevision"],
            "scope": "Pinned decode scheduler and NIXL worker paths with scripted receive state and clocks",
            "stockResultsPreserved": True, "failedAndOtherConnectorWithheld": True,
            "wrongAttemptAndLocalOrderRejected": True, "missingRankWithheld": True, "repeatedLoadWithheld": True,
            "mixedClockVerdict": complete}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))
