"""Qualify connector-specific completion evidence on the pinned AgentX receive path."""

import argparse
import ast
from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from dynosim.capture import json_bytes
from . import vllm_prefill_reuse_shadow as shadow
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .kimi_store_load_join import add_causal_witnesses, capture_join
from .qualify_kimi_causal_store_clocks import aggregator_class, output, worker_records
from .stage_kimi_prefill_reuse import CONNECTOR_OUTPUT, STORE_DATA, STORE_WORKER, stage


CLOCK = "a" * 64
REMOTE = "b" * 64
SCOPE = "fixture-kimi-prefill"
MULTI = "vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py"
CASES = {
    "target": (10, 120, 65, 1010, 1070, 100, 115),
    "anchor": (67, 96, 75, 1068, 1080, 85, 90),
    "nixl-only-report": (50, 100, 70, 1040, 1080, 79, 93),
    "mismatched-return": (50, 100, 70, 1040, 1080, 79, 93),
    "failed-mooncake-report": (50, 100, 70, 1040, 1080, 79, 93),
}


def selected_class(path, name):
    tree = ast.parse(path.read_bytes())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    environment = {"KVConnectorWorkerMetadata": object, "dataclass": dataclass, "field": field}
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=future + [cls], type_ignores=[]), str(path), "exec"), environment)
    return environment[name]


def worker_methods(path, metadata):
    tree = ast.parse(path.read_bytes())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MooncakeStoreWorker")
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
               and node.name in ("get_transfer_results", "build_connector_worker_meta")]
    future = ast.parse("from __future__ import annotations").body
    env = {"prefill_shadow": shadow, "MooncakeStoreWorkerMetadata": metadata, "KVConnectorTransferResults": Record}
    exec(compile(ast.Module(body=future + methods, type_ignores=[]), str(path), "exec"), env)
    return env["get_transfer_results"], env["build_connector_worker_meta"]


def emit_raw_load(name, rank, clock, submitted, returned):
    group = worker_records(name, clock, submitted, returned, rank)
    decoded = [json.loads(line.removeprefix(shadow.STORE_LOAD_MARKER)) for line in group]
    for row in decoded:
        row.update(tpRank=rank, ppRank=0, loadedSlots="c" * 64)
    finished = decoded[-1]
    token = shadow.slots_digest([finished[key] for key in ("scope", "attemptId", "tpRank", "pid", "clock",
                                                            "submittedNs", "returnedNs", "loadedSlots")])
    finished["readToken"] = token
    return [shadow.STORE_LOAD_MARKER + json.dumps(row) for row in decoded], token


def payload(methods, attempt, token, mixed, *, received, failed, save):
    transfers, build_meta = methods
    saves = [{91: 1}] if save else []
    worker = Record(get_finished=lambda *_: (set(), {attempt} if received else set()), _capacity_only=False,
                    kv_recv_threads=[Record(get_and_clear_failed_requests=lambda: {attempt} if failed else set())],
                    load_async=True, kv_send_thread=Record(take_completed_saves=lambda: saves.pop() if saves else {}))
    with patch.dict(shadow._pending_store_reports, {attempt: token}, clear=True):
        transfer = transfers(worker, set(), None)
        metadata = build_meta(worker)
        if build_meta(worker) is not None:
            raise ValueError("worker acknowledgement was emitted twice")
    if transfer.finished_recving != ({attempt} if received else set()):
        raise ValueError("observer changed the native receive set")
    raw = output(attempt, failed)
    if metadata is not None:
        raw.kv_connector_output.kv_connector_worker_meta = mixed(metadata=(None, metadata))
    return raw


def qualify(source, lean):
    cases, raw_loads, reports = [], [], []
    with TemporaryDirectory(prefix="kimi-agentx-causal-") as folder:
        overlay = Path(folder) / "observer"
        manifest = stage(source, overlay, agentx_stock=True, prefix_forward=True)
        stock_meta = selected_class(source / STORE_DATA, "MooncakeStoreWorkerMetadata")
        observed_meta = selected_class(overlay / STORE_DATA, "MooncakeStoreWorkerMetadata")
        mixed = selected_class(source / MULTI, "MultiKVConnectorWorkerMetadata")
        stock_sender = worker_methods(source / STORE_WORKER, stock_meta)
        observed_sender = worker_methods(overlay / STORE_WORKER, observed_meta)
        stock_aggregator = aggregator_class(source / CONNECTOR_OUTPUT)
        observed_aggregator = aggregator_class(overlay / CONNECTOR_OUTPUT)
        for name, (opened, notified, local_return, remote_start, remote_return, first, last) in CASES.items():
            original, observed = stock_aggregator(2), observed_aggregator(2)
            for rank, clock, start, end, ack in ((0, CLOCK, opened + 1, local_return, first),
                                                  (1, REMOTE, remote_start, remote_return, last)):
                records, token = emit_raw_load(name, rank, clock, start, end)
                raw_loads.extend(records)
                received = not (rank == 1 and name == "nixl-only-report")
                failed = rank == 1 and name == "failed-mooncake-report"
                save = rank == 1
                if rank == 1 and name == "mismatched-return":
                    token = "f" * 64
                with (patch.object(shadow, "SCOPE", SCOPE), patch.object(shadow, "CAPTURE_PREFIX_FORWARD", True),
                      patch.object(shadow, "clock_domain", return_value=CLOCK),
                      patch.object(shadow, "monotonic_ns", return_value=ack),
                      patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, body: reports.append(marker + body))):
                    before = [output(), output()]
                    after = [output(), output()]
                    before[rank] = payload(stock_sender, name, token, mixed, received=received, failed=failed, save=save)
                    after[rank] = payload(observed_sender, name, token, mixed, received=received, failed=failed, save=save)
                    a = original.aggregate(before).kv_connector_output
                    b = observed.aggregate(after).kv_connector_output
                for value in (a, b):
                    meta = value.kv_connector_worker_meta
                    if meta is not None:
                        child = meta.metadata[1]
                        if child.completed_saves != {91: 1} or getattr(child, "dyno_lean_store_acknowledgements", {}):
                            raise ValueError("observer altered stock save acknowledgements or leaked diagnostic metadata")
                    if (meta is not None) != save:
                        raise ValueError("diagnostic-only metadata escaped into normal aggregation")
                if (a.finished_recving, a.failed_recving) != (b.finished_recving, b.failed_recving):
                    raise ValueError("observer changed the aggregate result")
            cases.append((name, opened, notified))

    def evaluate(loads):
        join = capture_join({(SCOPE, 0): {(0, 0, tp): tp for tp in range(2)}},
                            ["\n".join(loads).encode()], ["\n".join(reports).encode()], require_read_token=True)
        offers = []
        for index, (name, opened, notified) in enumerate(cases):
            timing = {"schedulerClock": CLOCK, "createdNs": 0, "enqueuedNs": 1, "consideredNs": 2,
                      "scheduledNs": 150, "completedNs": 160,
                      "spans": [{"kind": "remotePending", "startNs": opened, "endNs": notified}]}
            loads = join({"attemptId": name, "engineDpRank": 0, "scope": SCOPE, "timing": timing})
            offers.append({"offerId": name, "promptTokens": 32, "prefillArrivalUs": index * 10_000_000,
                           "native": {"localTokens": 0, "externalTokens": 16, "timing": timing, "storeTransfers": loads}})
        add_causal_witnesses(offers)
        artifact = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "offers": offers}
        return artifact, check(lean, artifact, "accepted", command="check-prefill-reuse-shadow")

    artifact, checked = evaluate(raw_loads)
    summary = checked["details"]["causalStoreDelivery"]
    bounds = {case["offerId"]: case for case in summary["offerBounds"]}
    if set(bounds) != {"target", "anchor"} or (bounds["target"]["lastReturnEarliestNs"],
                                              bounds["target"]["lastReturnLatestNs"]) != (67, 90):
        raise ValueError("the cross-host bracket used the wrong connector or read")
    changed = deepcopy(artifact)
    changed["offers"][0]["native"]["storeTransfers"]["loads"][1]["reportedReadToken"] = "e" * 64
    check(lean, changed, "rejected", command="check-prefill-reuse-shadow")
    return {"schemaVersion": 1, "kind": "kimi-agentx-causal-reports-fixture", "engineRevision": manifest["engineRevision"],
            "scope": "Pinned Mooncake metadata sender and worker output aggregator with scripted clocks",
            "stockAggregationPreserved": True, "reportedTokenTamperRejected": True,
            "unrelatedFailedAndMismatchedReportsWithheld": True, "checkedDeliveryBounds": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))
