"""Stage a prefill-only diagnostic overlay for the pinned Kimi int-96c engine."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from .stage_kimi_first_decode import REQUEST, REVISION, SCHEDULER, SOURCE
from . import stage_kimi_mooncake_provenance as mooncake
from .vllm_nixl_receive_probe import patch_source


PROBE = "vllm/v1/dyno_lean_prefill_reuse_shadow.py"
REQUEST_QUEUE = "vllm/v1/core/sched/request_queue.py"
REQUEST_QUEUE_SHA256 = "db8d25daf9580d581f18c6b631a6576dfaa7d1474398cd8dc4db1d29745c214d"
CONNECTOR_OUTPUT = "vllm/distributed/kv_transfer/kv_connector/utils.py"
CONNECTOR_OUTPUT_SHA256 = "5a434875f17f9035771ad29f6b26569458fb81bfd41a6ea05f81e1e090164002"


def stage(source, output, stage_timing=False, queue_gates=False, store_load_timing=False, causal_store_clocks=False):
    store_load_timing = store_load_timing or causal_store_clocks
    stage_timing = stage_timing or queue_gates or store_load_timing
    probe = Path(__file__).with_name("vllm_prefill_reuse_shadow.py").read_bytes()
    files = {PROBE: probe}
    request_begin = "        return cls(\n            request_id=request.request_id,"
    request_end = "            block_hashes=block_hashes,\n        )\n\n    def append_output_token_ids("
    scheduler_end = "        return scheduler_output\n\n    def _build_kv_connector_meta("
    imports = "from vllm.logger import init_logger\n"
    edits = {
        REQUEST: (
            ("from vllm.v1.engine import (",
             "from vllm.v1 import dyno_lean_prefill_reuse_shadow\nfrom vllm.v1.engine import ("),
            (request_begin, request_begin.replace("return cls(", "native = cls(")),
            (request_end, request_end.replace("\n\n    def", "\n        if dyno_lean_prefill_reuse_shadow.SCOPE:\n"
                                              "            dyno_lean_prefill_reuse_shadow.remember(native, request)\n"
                                              "        return native\n\n    def")),
        ),
        SCHEDULER: (
            (imports, imports + "from vllm.v1 import dyno_lean_prefill_reuse_shadow\n"),
            (scheduler_end, "        if dyno_lean_prefill_reuse_shadow.SCOPE:\n"
             "            dyno_lean_prefill_reuse_shadow.record(self, scheduler_output)\n" + scheduler_end),
        ),
    }
    if stage_timing:
        hooks = (
            ("            self._enqueue_waiting_request(request)\n            self.requests[request.request_id] = request",
             "            self._enqueue_waiting_request(request)\n"
             "            dyno_lean_prefill_reuse_shadow.enqueued(request)\n"
             "            self.requests[request.request_id] = request"),
            ("                request = request_queue.peek_request()\n                request_id = request.request_id",
             "                request = request_queue.peek_request()\n"
             "                dyno_lean_prefill_reuse_shadow.considered(request)\n"
             "                request_id = request.request_id"),
            ("                    ) = self._get_local_prefix_cache_hit(request, max_cache_hit_length)",
             "                    ) = dyno_lean_prefill_reuse_shadow.time_lookup(\n"
             '                        "localLookup", request, self._get_local_prefix_cache_hit, max_cache_hit_length\n'
             "                    )"),
            ("                            self.connector.get_num_new_matched_tokens(\n"
             "                                request, block_aligned_local\n                            )",
             "                            dyno_lean_prefill_reuse_shadow.time_lookup(\n"
             '                                "externalLookup", request,\n'
             "                                self.connector.get_num_new_matched_tokens, block_aligned_local\n"
             "                            )"),
            ("                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS\n"
             "                    num_async_kv_loads += 1",
             "                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS\n"
             "                    dyno_lean_prefill_reuse_shadow.remote_started(request)\n"
             "                    num_async_kv_loads += 1"),
            ("                scheduled_new_reqs.append(request)\n",
             "                scheduled_new_reqs.append(request)\n"
             "                dyno_lean_prefill_reuse_shadow.scheduled(request)\n"),
            ("                self.finished_recving_kv_req_ids.add(req_id)\n",
             "                if req_id not in self.finished_recving_kv_req_ids:\n"
             "                    dyno_lean_prefill_reuse_shadow.remote_reported(req)\n"
             "                self.finished_recving_kv_req_ids.add(req_id)\n"),
        )
        edits[SCHEDULER] += hooks
    if queue_gates:
        before_kv = "                ready_to_schedule = self._handle_blocked_waiting_request(request)\n"
        choose_queue = "                if not loads_only:\n                    # Requests holding KV blocks"
        edits[SCHEDULER] += (
            (choose_queue,
             "                if (\n"
             "                    dyno_lean_prefill_reuse_shadow.CAPTURE_QUEUE_GATES\n"
             "                    and (loads_only or input_budget <= draft_slots)\n"
             "                    and self.kv_holding_waiting\n"
             "                ):\n"
             "                    dyno_lean_prefill_reuse_shadow.pending_gate(\n"
             "                        self.kv_holding_waiting.peek_request(), self, RequestStatus.WAITING_FOR_REMOTE_KVS,\n"
             "                        num_running, token_budget, input_budget, draft_slots, scheduled_loras,\n"
             "                    )\n"
             + choose_queue),
            (before_kv,
             "                if dyno_lean_prefill_reuse_shadow.CAPTURE_QUEUE_GATES:\n"
             "                    dyno_lean_prefill_reuse_shadow.pending_gate(\n"
             "                        request, self, RequestStatus.WAITING_FOR_REMOTE_KVS,\n"
             "                        num_running, token_budget, input_budget, draft_slots, scheduled_loras,\n"
             "                    )\n"
             + before_kv),
        )
    edits.update({f"{mooncake.STORE_PATH}/{name}": replacements for name, replacements in mooncake.EDITS.items()})
    if stage_timing:
        for name, replacements in mooncake.TIMING_EDITS.items():
            edits[f"{mooncake.STORE_PATH}/{name}"] += replacements
    if store_load_timing:
        submit = "            _K31_LT.stamp(request.req_id, 0)\n"
        start = "        _K31_LT.stamp(req_id, 1)\n"
        no_keys = ("        if not key_list:\n"
                   "            self.set_finished_request(req_id)\n"
                   "            self.request_queue.task_done()\n"
                   "            return\n")
        stop = "                    break\n        except Exception as e:\n            self._report_load_error(req_id, current_batch_block_ids)"
        edits[f"{mooncake.STORE_PATH}/worker.py"] += (
            (submit, submit + "            if prefill_shadow.CAPTURE_STORE_LOADS:\n"
             "                prefill_shadow.store_load_submitted(request, self, load_spec)\n"),
            (start, start + "        if prefill_shadow.CAPTURE_STORE_LOADS:\n"
             "            prefill_shadow.store_load_started(req_meta)\n"),
            (no_keys, no_keys.replace("            self.set_finished_request", "            if prefill_shadow.CAPTURE_STORE_LOADS:\n"
             "                prefill_shadow.store_load_returned(req_meta, 0)\n"
             "            self.set_finished_request")),
            (stop, stop.replace("        except", "            else:\n"
             "                if prefill_shadow.CAPTURE_STORE_LOADS:\n"
             "                    prefill_shadow.store_load_returned(req_meta, len(key_list_c))\n"
             "        except")),
        )
    sources = {name: SOURCE[name] for name in (REQUEST, SCHEDULER)}
    sources.update({f"{mooncake.STORE_PATH}/{name}": digest for name, digest in mooncake.SOURCE.items()})
    if queue_gates:
        sources[REQUEST_QUEUE] = REQUEST_QUEUE_SHA256
    if causal_store_clocks:
        sources[CONNECTOR_OUTPUT] = CONNECTOR_OUTPUT_SHA256
        workers = ("        for o in outputs:\n"
                   "            assert o is not None\n"
                   "            kv_outputs.append(o.kv_connector_output)\n")
        edits[CONNECTOR_OUTPUT] = (
            (imports, imports + "from vllm.v1 import dyno_lean_prefill_reuse_shadow as prefill_shadow\n"),
            (workers,
             "        for output_index, o in enumerate(outputs):\n"
             "            assert o is not None\n"
             "            kv_output = o.kv_connector_output\n"
             "            if prefill_shadow.CAPTURE_STORE_LOADS and kv_output is not None:\n"
             "                prefill_shadow.store_worker_report(output_index, kv_output)\n"
             "            kv_outputs.append(kv_output)\n"),
        )
    for name, digest in sources.items():
        raw = (source / name).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"{name} differs from Kimi vLLM {REVISION}")
        if name in edits:
            files[name] = patch_source(raw.decode(), edits[name], name)
    for name, raw in files.items():
        compile(raw, name, "exec")
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    manifest = {"engineRevision": REVISION, "stageTiming": stage_timing, "sourceSha256": sources,
                "overlaySha256": {name: sha256(raw).hexdigest() for name, raw in files.items()}}
    if queue_gates:
        manifest["queueGates"] = True
    if store_load_timing:
        manifest["storeLoadTiming"] = True
    if causal_store_clocks:
        manifest["causalStoreClocks"] = True
    (output / "prefill-reuse-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage-timing", action="store_true")
    parser.add_argument("--queue-gates", action="store_true", help="include the optional prefill pending gate observer")
    parser.add_argument("--store-load-timing", action="store_true", help="include rank-local store load timing")
    parser.add_argument("--causal-store-clocks", action="store_true", help="include per-worker receive reports in the scheduler process")
    args = parser.parse_args()
    stage(args.source, args.output, args.stage_timing, args.queue_gates, args.store_load_timing, args.causal_store_clocks)


if __name__ == "__main__":
    main()
