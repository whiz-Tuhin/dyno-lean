"""Exercise the C56 Mooncake store pins and vLLM allocation gate on CPU."""

import argparse
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from types import MethodType, SimpleNamespace as NS
from typing import Iterable, Sequence

from dynosim.capture import json_bytes
from .qualify_glm_c640_workspace import native_function
from .stage_kimi_prefill_reuse import (
    AGENTX_KV_CACHE_MANAGER_SHA256, AGENTX_REVISION, AGENTX_STORE_DATA_SHA256, AGENTX_STORE_SCHEDULER_SHA256,
    AGENTX_STORE_WORKER_SHA256, BLOCK_POOL, BLOCK_POOL_SHA256, KV_CACHE_MANAGER,
    STORE_DATA, STORE_SCHEDULER, STORE_WORKER,
)


HASHES = {
    BLOCK_POOL: BLOCK_POOL_SHA256,
    KV_CACHE_MANAGER: AGENTX_KV_CACHE_MANAGER_SHA256,
    STORE_DATA: AGENTX_STORE_DATA_SHA256,
    STORE_WORKER: AGENTX_STORE_WORKER_SHA256,
    STORE_SCHEDULER: AGENTX_STORE_SCHEDULER_SHA256,
}
RANKS = 8
ROOT = Path(__file__).resolve().parents[1]


class FreeQueue(deque):
    @property
    def num_free_blocks(self):
        return len(self)

    def popleft_n(self, count):
        return [self.popleft() for _ in range(count)]

    def prepend_n(self, blocks):
        self.extendleft(reversed(blocks))

    def append_n(self, blocks):
        self.extend(blocks)


@dataclass
class WorkerMetadata:
    completed_saves: dict = field(default_factory=dict)


class Event:
    def __init__(self):
        self.recorded = False

    def record(self):
        self.recorded = True

    def synchronize(self):
        raise AssertionError("foreground store waited for the device fence")


def load_native(source, *, overlay=None, observer=None):
    observed = {name: sha256((source / name).read_bytes()).hexdigest() for name in HASHES}
    if observed != HASHES:
        changed = [name for name, digest in observed.items() if digest != HASHES[name]]
        raise ValueError(f"unexpected C56 source digests: {', '.join(changed)}")
    statuses = NS(WAITING="waiting", PREEMPTED="preempted")
    scope = dict(Sequence=Sequence, Iterable=Iterable, KVCacheBlock=object, BlockPool=object,
                 MooncakeStoreCoordinator=object, ReqMeta=object, BoundaryPut=object,
                 KVConnectorOutput=object, MooncakeStoreConnectorMetadata=object,
                 MooncakeStoreWorkerMetadata=WorkerMetadata, KVCacheBlocks=object,
                 Request=object, RequestStatus=statuses, NULL_BLOCK_ID=0,
                 torch=NS(cuda=NS(Event=Event)), prefill_shadow=observer)
    native_function(source / STORE_SCHEDULER, "_partial_tail_non_mamba_puts", scope)
    families = {
        BLOCK_POOL: ("BlockPool", ("touch", "get_num_free_blocks", "free_blocks", "get_new_blocks")),
        KV_CACHE_MANAGER: ("KVCacheManager", ("allocate_slots",)),
        STORE_SCHEDULER: ("MooncakeStoreScheduler", ("_reference_save_blocks", "update_connector_output")),
        STORE_DATA: ("MooncakeStoreWorkerMetadata", ("aggregate",)),
        STORE_WORKER: ("MooncakeStoreWorker", ("wait_for_save",)),
    }
    return {
        method: native_function((overlay / filename) if overlay and (overlay / filename).is_file() else (source / filename),
                                method, scope, owner=owner)
        for filename, (owner, methods) in families.items() for method in methods
    }


def install(target, native, methods):
    for name in methods:
        setattr(target, name, MethodType(native[name], target))


def run_case(native, name, keep_owner=False, reserved=1, *, observer=None, full=False):
    blocks = [NS(block_id=i, ref_cnt=0, block_hash=None, is_null=i == 0, pool=None) for i in range(5)]
    pool = NS(blocks=blocks, free_block_queue=FreeQueue(blocks[1:]), enable_caching=False,
              metrics_collector=None, _reuse_watchers={}, _weak_self=None)
    install(pool, native, ("touch", "get_num_free_blocks", "free_blocks", "get_new_blocks"))
    original = pool.get_new_blocks(1)
    block_id = original[0].block_id
    cache_group = NS(kv_cache_spec=NS(block_size=16))
    scheduler = NS(_gpu_block_pool=pool, _pinned_saves={}, _next_store_job_id=1,
                   _num_workers=RANKS, _boundary_state_group_ids=set(), enable_kv_events=False,
                   _store_coord=NS(kv_cache_groups=[cache_group], mamba_group_ids=set()))
    install(scheduler, native, ("_reference_save_blocks", "update_connector_output"))
    requests = [NS(can_save=True, store_job_id=None, token_len_chunk=16, block_ids=([block_id],),
                   publish_partial_tail=False, boundary_puts=[]) for _ in range(2)]
    # One block can occur in both the table and the boundary puts of a save.
    requests[0].boundary_puts.append(NS(block_id=block_id, group_id=0, num_tokens=16))
    scheduler._reference_save_blocks(requests)
    scheduler._reference_save_blocks(requests)
    enqueued = []
    worker = NS(_capacity_only=False, can_put=True, kv_send_thread=NS(add_request=enqueued.append))
    native["wait_for_save"](worker, NS(requests=requests, preempted_req_ids=()))
    if (enqueued != requests or enqueued[0].current_event is not enqueued[1].current_event
            or not enqueued[0].current_event.recorded):
        raise ValueError("foreground store did not enqueue both saves behind one recorded fence")
    if not keep_owner:
        pool.free_blocks(original)

    coordinator = NS(get_num_blocks_to_allocate=lambda **kw: 3 if kw.get("apply_admission_cap") else 2,
                     remove_skipped_blocks=lambda *_a, **_k: None,
                     allocate_new_blocks=lambda *_: pool.get_new_blocks(2))
    manager = NS(block_pool=pool, coordinator=coordinator, max_model_len=64, watermark_blocks=1,
                 empty_kv_cache_blocks=NS(blocks=()), create_kv_cache_blocks=list)
    incoming = NS(request_id="next", status="waiting", num_prompt_tokens=32,
                  num_tokens=32, num_computed_tokens=0, num_in_flight_tokens=0)
    probe_options = {}
    if observer is not None:
        connector = type("MooncakeStoreConnector", (), {})()
        connector.connector_scheduler = scheduler
        multi = type("MultiConnector", (), {})()
        multi.sub_connectors = [NS(), connector]
        scheduler.connector = multi
        scheduler.parallel_config = NS(data_parallel_index=0)
        scheduler.kv_cache_manager = manager
        incoming.request_id = f"attempt-{name}"
        scheduler.requests = {incoming.request_id: incoming}
        incoming.dyno_lean_prefill_external = f"request-{name}"
        incoming.dyno_lean_prefill_timing = observer.PrefillTiming()
        incoming.num_preemptions = 0
        incoming.prefill_stats = NS(num_prompt_tokens=32, num_local_cached_tokens=0, num_external_cached_tokens=0)
        observer.enqueued(incoming)
        observer.considered(incoming)
        probe_options.update(dyno_lean_scheduler=scheduler if observer.CAPTURE_STORE_PRESSURE else None,
                             full_sequence_must_fit=full)
    steps = []

    def probe(stage):
        row = {"stage": stage, "blocks": [{"id": b.block_id, "refs": b.ref_cnt} for b in blocks[1:]],
               "saves": [{"id": job, "blocks": ids, "pendingRanks": ranks}
                         for job, (ids, ranks) in scheduler._pinned_saves.items()],
               "freeIds": [b.block_id for b in pool.free_block_queue],
               "allocation": 2, "watermark": manager.watermark_blocks, "reserved": reserved}
        allocated = native["allocate_slots"](manager, incoming, 32, delay_cache_blocks=True,
                                            reserved_blocks=reserved, **probe_options)
        row["admitted"] = allocated is not None
        if allocated is not None:
            if observer is not None:
                observer.scheduled(incoming)
                observer.record(scheduler, NS(scheduled_new_reqs=[NS(req_id=incoming.request_id)]))
            pool.free_blocks(allocated)
        steps.append(row)

    def acknowledge(job, count):
        meta = WorkerMetadata()
        for _ in range(count):
            native["aggregate"](meta, WorkerMetadata({job: 1}))
        scheduler.update_connector_output(NS(kv_connector_worker_meta=meta))

    first, second = (request.store_job_id for request in requests)
    probe("both-saves-queued")
    acknowledge(first, RANKS - 1)
    probe("one-rank-left-on-first-save")
    acknowledge(first, 1)
    probe("first-save-retired")
    acknowledge(second, RANKS - 1)
    probe("one-rank-left-on-second-save")
    acknowledge(second, 1)
    probe("both-saves-retired")
    if keep_owner:
        pool.free_blocks(original)
        probe("request-released")
    expected = [False] * 4 + [reserved == 1 and not keep_owner]
    if keep_owner:
        expected.append(True)
    if [step["admitted"] for step in steps] != expected:
        raise ValueError(f"native allocation did not reproduce the expected contrast for {name}")
    return {"name": name, "steps": steps, "enqueuedSaves": [request.store_job_id for request in enqueued]}


def check(lean, path):
    result = subprocess.run([str(lean), "check-kimi-store-pressure", str(path)],
                            capture_output=True, text=True, timeout=15)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr or result.stdout)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="root of the extracted C56 vLLM source")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    native = load_native(args.source)
    capture = {"kind": "kimi-mooncake-store-pressure", "schemaVersion": 1, "ranks": RANKS,
               "engineRevision": AGENTX_REVISION, "sourceSha256": HASHES,
               "measurementScope": "pinned C56 vLLM allocator on CPU with scripted store acknowledgements",
               "scenarios": [run_case(native, "shared-store-only"), run_case(native, "active-owner", keep_owner=True),
                             run_case(native, "reserved-capacity-control", reserved=2)]}
    capture_path = args.output / "capture.json"
    capture_path.write_bytes(json_bytes(capture))
    verdict = check(args.lean, capture_path)
    if verdict.get("status") != "accepted":
        raise ValueError(verdict)
    corrupt = {
        "duplicatePin": lambda row: row["saves"][0]["blocks"].append(row["saves"][0]["blocks"][0]),
        "impossibleRankCount": lambda row: row["saves"][0].update(pendingRanks=RANKS + 1),
        "falseAdmission": lambda row: row.update(admitted=True),
        "missingRef": lambda row: row["blocks"][0].update(refs=1),
    }
    negative = {}
    for name, mutate in corrupt.items():
        altered = deepcopy(capture)
        mutate(altered["scenarios"][0]["steps"][0])
        path = args.output / f"{name}.json"
        path.write_bytes(json_bytes(altered))
        negative[name] = check(args.lean, path)["status"]
    if set(negative.values()) != {"rejected"}:
        raise ValueError(f"Lean accepted a corrupted observation: {negative}")
    receipt = {**capture, "leanVerdict": verdict, "negativeControls": negative}
    (args.output / "receipt.json").write_bytes(json_bytes(receipt))
    print(json.dumps({"status": verdict["status"], "scenarios": verdict["details"]["scenarios"],
                      "negativeControls": negative}, indent=2))


if __name__ == "__main__":
    main()
