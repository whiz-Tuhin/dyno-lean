"""Stage a prefill-only diagnostic overlay for a pinned Kimi engine."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from textwrap import indent

from .stage_kimi_first_decode import MODEL_RUNNER, NATIVE_EVENTS, REQUEST, REVISION, SCHEDULER, SOURCE
from . import stage_kimi_mooncake_provenance as mooncake
from .vllm_nixl_receive_probe import patch_source


PROBE = "vllm/v1/dyno_lean_prefill_reuse_shadow.py"
REQUEST_QUEUE = "vllm/v1/core/sched/request_queue.py"
REQUEST_QUEUE_SHA256 = "db8d25daf9580d581f18c6b631a6576dfaa7d1474398cd8dc4db1d29745c214d"
CONNECTOR_OUTPUT = "vllm/distributed/kv_transfer/kv_connector/utils.py"
CONNECTOR_OUTPUT_SHA256 = "5a434875f17f9035771ad29f6b26569458fb81bfd41a6ea05f81e1e090164002"
BLOCK_POOL = "vllm/v1/core/block_pool.py"
BLOCK_POOL_SHA256 = "30d66bd2ee5c79974e17e883aeaddb19fdc66137d7deddd68211b9ef782ab8f1"
KV_CACHE_MANAGER = "vllm/v1/core/kv_cache_manager.py"
KV_CACHE_MANAGER_SHA256 = "fd237b8fb838dbda01ce76b6a1efb2428c43892b95cea73812ea685c4eed77f7"
AGENTX_REVISION = "dbbc9e310d9b1bf6f9499bc27136686245acc7c7"
AGENTX_SCHEDULER_SHA256 = "78634984c4feac96c7fa6141edac420e34b635112a156420f057f6e47aedc369"
STORE_WORKER = f"{mooncake.STORE_PATH}/worker.py"
AGENTX_STORE_WORKER_SHA256 = "224ec2363a386c18fac2941d49f046f61548964282a43bc1f5e1d2556d865723"
AGENTX_MODEL_RUNNER_SHA256 = "98a68f1691fb593ed47275a31b7a7db425c5e427cf8bac9d0f5f6d1a0d4b3caa"
AGENTX_KV_CACHE_MANAGER_SHA256 = "a7dc8d3967a1ba8d39af7870d724b4907271da1892a23881cb1158fd500124fa"
AGENTX_CONNECTOR_OUTPUT_SHA256 = "5a32fd7ae1dae059d69e94478d4150cb7f262fa1716fd25cc24f58485bff8a3c"
STORE_DATA = f"{mooncake.STORE_PATH}/data.py"
AGENTX_STORE_DATA_SHA256 = "fb34104f4778d18740d6a511875580d696054cdefd852ccda5c3dcc6c42bb159"
STORE_SCHEDULER = f"{mooncake.STORE_PATH}/scheduler.py"
AGENTX_STORE_SCHEDULER_SHA256 = "639657d67571c0dbc242e2b0dad78cf1d3d900caa9e883716484d3e108760ed5"
STORE_PROTOCOL = f"{mooncake.STORE_PATH}/protocol.py"
HT1_REVISION = "1bf96013d1142f6296784af854d810bd27d6972b"
HT1_LOOKUP_SOURCE = {
    REQUEST: "8f98093de8e61138a444ab3dfdb1a1cc77bced2d11363cf144a054fdae89c204",
    SCHEDULER: "f8e8b960d19d6888c0642c75b4fd74431041297183a359a14797d86e9e6c7f68",
    STORE_WORKER: "d3c47bb2285d0e7b469e2d47653cefd23fa393a8a040db6e60d79ace3f14a9df",
    STORE_SCHEDULER: "b14ef86c0e07974ca275d87b48259cdeb8e05928c81097830cae92e05c2445a1",
    STORE_DATA: "d3da573968a4260ec9975aa76ea6565f9108c8becaa323d8d2c6129eb5757579",
    STORE_PROTOCOL: "cc477258561c116c37d9f69d2f6bd8238ff54fc4be26634b5d93871a31035a4a",
}


def agentx_store_edits():
    submit = "            self.recv_request_queue.put(request)\n"
    empty = "        if not key_list:\n"
    read = ("                res = self.store.batch_get_into_multi_buffers(\n"
            "                    batch_keys, batch_addrs, batch_sizes\n"
            "                )\n")
    failure_exit = "                    break\n        except Exception as e:\n            self._report_load_error(req_id, current_batch_block_ids)"
    return (
        (mooncake.IMPORT, mooncake.WITH_SHADOW),
        (submit, "            if prefill_shadow.CAPTURE_STORE_LOADS:\n"
                 "                prefill_shadow.store_load_submitted(request, self, load_spec)\n" + submit),
        (empty, empty + "            if prefill_shadow.CAPTURE_STORE_LOADS:\n"
                        "                prefill_shadow.store_empty_load(req_meta)\n"),
        ("        batch_bytes = 0\n        try:\n            for (",
         "        batch_bytes = 0\n"
         "        dyno_lean_capture_read = prefill_shadow.CAPTURE_STORE_LOADS and (\n"
         "            len(load_batches) == 1 or prefill_shadow.CAPTURE_DESTINATION\n"
         "        )\n"
         "        dyno_lean_first_read = dyno_lean_capture_read\n"
         "        try:\n            for ("),
        (read, "                if dyno_lean_first_read:\n"
               "                    prefill_shadow.store_load_started(req_meta)\n"
               "                    dyno_lean_first_read = False\n" + read +
               "                if dyno_lean_capture_read:\n"
               "                    dyno_lean_read_end = prefill_shadow.monotonic_ns()\n"),
        (failure_exit, "                    break\n"
                       "            else:\n"
                       "                if dyno_lean_capture_read and not dyno_lean_first_read:\n"
                       "                    prefill_shadow.store_load_returned(req_meta, len(key_list_c), "
                       "returned_ns=dyno_lean_read_end, get_batches=len(load_batches))\n"
                       "        except Exception as e:\n            self._report_load_error(req_id, current_batch_block_ids)"),
    )


def stage(source, output, stage_timing=False, queue_gates=False, store_load_timing=False, causal_store_clocks=False,
          destination=False, device_forward=False, prefill_window=False, *, agentx_stock=False, prefix_forward=False,
          store_pressure=False, lookup_service=False, ht1_lookup=False):
    if ht1_lookup:
        if agentx_stock or any((queue_gates, store_load_timing, causal_store_clocks, destination, device_forward,
                                prefix_forward, store_pressure)):
            raise ValueError("the original HT1 pin supports lookup service, scheduler timing and prefill endpoints")
        agentx_stock = lookup_service = True
    if prefix_forward and not agentx_stock:
        raise ValueError("prefix forward observation requires the pinned AgentX engine")
    if store_pressure and not agentx_stock:
        raise ValueError("store pressure observation requires the pinned AgentX engine")
    if lookup_service and not agentx_stock:
        raise ValueError("lookup service observation requires the pinned AgentX engine")
    if agentx_stock:
        if queue_gates or causal_store_clocks or destination or device_forward:
            raise ValueError("the AgentX stock pin supports scheduler timing, prefill endpoints and worker GETs")
        prefill_window = True
    destination = destination or device_forward
    store_load_timing = store_load_timing or causal_store_clocks or destination or prefix_forward
    stage_timing = stage_timing or queue_gates or store_load_timing or prefill_window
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
    if prefill_window:
        result = "                if prefill_stats is not None:\n                    prefill_stats.finalize("
        edits[SCHEDULER] += ((result, "                if prefill_stats is not None:\n"
            "                    if dyno_lean_prefill_reuse_shadow.CAPTURE_PREFILL_WINDOW:\n"
            "                        dyno_lean_prefill_reuse_shadow.prefill_result(\n"
            "                            request, new_token_ids, output_is_stale, request.status == RequestStatus.FINISHED_ERROR,\n"
            "                            scheduler=self,\n"
            "                        )\n"
            "                    prefill_stats.finalize("),)
    sources = {name: SOURCE[name] for name in (REQUEST, SCHEDULER)}
    revision = REVISION
    if agentx_stock:
        revision = AGENTX_REVISION
        sources[SCHEDULER] = AGENTX_SCHEDULER_SHA256
        sync_end = "                        num_computed_tokens -= num_replay_tokens\n"
        remote_decision = (
            "        num_replay_tokens = self._mark_prefix_replay(\n"
            "            request,\n"
            "            request.num_computed_tokens,\n"
            "            window_loaded=not load_failed\n"
            "            and self._load_restores_replay_window(request),\n"
            "        )\n"
        )
        edits[SCHEDULER] += (
            (sync_end, sync_end +
             "                        if dyno_lean_prefill_reuse_shadow.CAPTURE_PREFILL_WINDOW:\n"
             "                            dyno_lean_prefill_reuse_shadow.prefix_replay_decision(\n"
             "                                request, self.prefix_replay_tokens, num_computed_tokens + num_replay_tokens,\n"
             "                                window_loaded, num_replay_tokens, 0, remote=False, load_failed=False,\n"
             "                            )\n"),
            (remote_decision,
             "        hit_tokens = request.num_computed_tokens\n"
             "        window_loaded = not load_failed and self._load_restores_replay_window(request)\n"
             "        num_replay_tokens = self._mark_prefix_replay(request, hit_tokens, window_loaded=window_loaded)\n"),
            ("        self.finished_recving_kv_req_ids.remove(request.request_id)\n",
             "        if dyno_lean_prefill_reuse_shadow.CAPTURE_PREFILL_WINDOW:\n"
             "            dyno_lean_prefill_reuse_shadow.prefix_replay_decision(\n"
             "                request, self.prefix_replay_tokens, hit_tokens, window_loaded, num_replay_tokens,\n"
             "                hit_tokens - num_replay_tokens - request.num_computed_tokens, remote=True, load_failed=load_failed,\n"
             "            )\n"
             "        self.finished_recving_kv_req_ids.remove(request.request_id)\n"),
        )
    else:
        sources.update({f"{mooncake.STORE_PATH}/{name}": digest for name, digest in mooncake.SOURCE.items()})
        edits.update({f"{mooncake.STORE_PATH}/{name}": replacements for name, replacements in mooncake.EDITS.items()})
        if stage_timing:
            for name, replacements in mooncake.TIMING_EDITS.items():
                edits[f"{mooncake.STORE_PATH}/{name}"] += replacements
    if store_load_timing and agentx_stock:
        sources[STORE_WORKER] = AGENTX_STORE_WORKER_SHA256
        edits[STORE_WORKER] = agentx_store_edits()
    elif store_load_timing:
        submit = "            _K31_LT.stamp(request.req_id, 0)\n"
        start = "        _K31_LT.stamp(req_id, 1)\n"
        no_keys = ("        if not key_list:\n"
                   "            self.set_finished_request(req_id)\n"
                   "            self.request_queue.task_done()\n"
                   "            return\n")
        stop = "                    break\n        except Exception as e:\n            self._report_load_error(req_id, current_batch_block_ids)"
        edits[STORE_WORKER] += (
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
    if store_pressure:
        sources.update({KV_CACHE_MANAGER: AGENTX_KV_CACHE_MANAGER_SHA256,
                        STORE_SCHEDULER: AGENTX_STORE_SCHEDULER_SHA256})
        allocate = "                    full_sequence_must_fit=self.scheduler_reserve_full_isl,\n"
        edits[SCHEDULER] += ((allocate, allocate +
            "                    dyno_lean_scheduler=(self if dyno_lean_prefill_reuse_shadow.CAPTURE_STORE_PRESSURE else None),\n"),)
        edits.update(agentx_store_pressure_edits(imports))
    if lookup_service:
        sources.update({STORE_WORKER: AGENTX_STORE_WORKER_SHA256, STORE_SCHEDULER: AGENTX_STORE_SCHEDULER_SHA256})
        if ht1_lookup:
            revision = HT1_REVISION
            sources.update(HT1_LOOKUP_SOURCE)
            admission = ("                if did_prefix_cache_lookup:\n"
                         "                    self.kv_cache_manager.record_prefix_cache_stats(\n"
                         "                        request, num_new_local_computed_tokens\n"
                         "                    )\n")
            edits[SCHEDULER] += ((admission, admission +
                "                    if dyno_lean_prefill_reuse_shadow.CAPTURE_LOOKUP_SERVICE:\n"
                "                        dyno_lean_prefill_reuse_shadow.lookup_admitted(\n"
                "                            request, load_kv_async, num_external_computed_tokens,\n"
                "                        )\n"),)
        for path, replacements in agentx_lookup_service_edits(imports).items():
            prior = edits.get(path, ())
            edits[path] = prior + (replacements[1:] if prior else replacements)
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
    if destination or prefix_forward:
        kv_manager_sha = AGENTX_KV_CACHE_MANAGER_SHA256 if prefix_forward else KV_CACHE_MANAGER_SHA256
        sources.update({BLOCK_POOL: BLOCK_POOL_SHA256, KV_CACHE_MANAGER: kv_manager_sha})
        module_import = imports + "from vllm.v1 import dyno_lean_prefill_reuse_shadow as prefill_shadow\n"
        zero_ref = "            if block.ref_cnt == 0:\n"
        release = "                if prefill_shadow.CAPTURE_DESTINATION:\n                    prefill_shadow.allocation_released(self, block)\n"
        edits[BLOCK_POOL] = ((imports, module_import),
                             (zero_ref + "                released.append(block)",
                              zero_ref + release + "                released.append(block)"),
                             (zero_ref + "                if block.block_hash is None or not self.enable_caching or evict_first:",
                              zero_ref + release + "                if block.block_hash is None or not self.enable_caching or evict_first:"))
        reserved_anchor = "                    num_async_kv_loads += 1\n"
        schedule_anchor = "                dyno_lean_prefill_reuse_shadow.scheduled(request)\n"
        edits[SCHEDULER] += (
            (reserved_anchor, "                    if dyno_lean_prefill_reuse_shadow.CAPTURE_DESTINATION:\n"
             "                        dyno_lean_prefill_reuse_shadow.allocation_reserved(self, request)\n"
             + reserved_anchor),
            (schedule_anchor, "                if dyno_lean_prefill_reuse_shadow.CAPTURE_DESTINATION:\n"
             "                    dyno_lean_prefill_reuse_shadow.allocation_scheduled(self, request)\n"
             + schedule_anchor),
        )
    if destination:
        sources[MODEL_RUNNER] = SOURCE[MODEL_RUNNER]
        runner_blocks = "            self.block_tables.append_block_ids(req_index, block_ids, overwrite=True)\n"
        edits[MODEL_RUNNER] = (
            (imports, module_import),
            (runner_blocks, runner_blocks + "            if prefill_shadow.CAPTURE_DESTINATION:\n"
             "                prefill_shadow.store_blocks_installed(self, req_id, block_ids)\n"),
        )
        for indentation, mode, call in (
            (12, "full", "model_output = self.cudagraph_manager.run_fullgraph(batch_desc)\n"),
            (20, "ubatch", "model_output = self.ubatch_runner.run(\n"
                          "                        self.model, model_inputs, ubatch_state\n                    )\n"),
            (20, "piecewise", "model_output = self.cudagraph_manager.run_pw_graph(\n"
                             "                        self.model, model_inputs\n                    )\n"),
            (20, "eager", "model_output = self.model(**model_inputs)\n"),
        ):
            spaces = " " * indentation
            if device_forward:
                replacement = spaces + (f"with prefill_shadow.store_forward_region(self, input_batch, "
                                         f"scheduler_output, {mode!r}, dummy_run):\n") + indent(spaces + call, "    ")
            else:
                replacement = (spaces + "if prefill_shadow.CAPTURE_DESTINATION and not dummy_run:\n"
                               + spaces + f"    prefill_shadow.store_first_forward(self, input_batch, scheduler_output, {mode!r})\n"
                               + spaces + call)
            edits[MODEL_RUNNER] += ((spaces + call, replacement),)
    if device_forward:
        files[NATIVE_EVENTS] = Path(__file__).with_name("vllm_ranked_forward_events.py").read_bytes()
        initialize = "            self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)\n"
        poll = "            self._k31_exec_calls = getattr(self, \"_k31_exec_calls\", 0) + 1\n"
        drain = "        torch.accelerator.synchronize()\n        if current_platform.is_rocm():\n"
        edits[MODEL_RUNNER] += (
            (initialize, initialize + "            if prefill_shadow.CAPTURE_DEVICE_FORWARD:\n"
             "                prefill_shadow.setup_store_forward(self)\n"),
            (poll, poll + "            if prefill_shadow.CAPTURE_DEVICE_FORWARD:\n"
             "                prefill_shadow.poll_store_forward(self)\n"),
            (drain, drain.replace("        if current_platform",
             "        if prefill_shadow.CAPTURE_DEVICE_FORWARD:\n"
             "            prefill_shadow.poll_store_forward(self)\n        if current_platform")),
        )
    if prefix_forward:
        sources[MODEL_RUNNER] = AGENTX_MODEL_RUNNER_SHA256
        files[NATIVE_EVENTS] = Path(__file__).with_name("vllm_ranked_forward_events.py").read_bytes()
        edits[MODEL_RUNNER] = agentx_prefix_forward_edits(imports)
        sources.update({CONNECTOR_OUTPUT: AGENTX_CONNECTOR_OUTPUT_SHA256, STORE_DATA: AGENTX_STORE_DATA_SHA256})
        edits[STORE_DATA] = ((
            "    completed_saves: dict[int, int] = field(default_factory=dict)\n",
            "    completed_saves: dict[int, int] = field(default_factory=dict)\n"
            "    dyno_lean_store_acknowledgements: dict[str, str] = field(default_factory=dict)\n",
        ),)
        edits[STORE_WORKER] += agentx_store_report_edits()
        observations = "        for o in outputs:\n            assert o is not None\n            kv_outputs.append(o.kv_connector_output)\n"
        edits[CONNECTOR_OUTPUT] = (
            (imports, imports + "from vllm.v1 import dyno_lean_prefill_reuse_shadow as prefill_shadow\n"),
            (observations, "        for output_index, o in enumerate(outputs):\n"
             "            assert o is not None\n"
             "            kv_output = o.kv_connector_output\n"
             "            if prefill_shadow.CAPTURE_PREFIX_FORWARD and kv_output is not None:\n"
             "                prefill_shadow.observe_mooncake_report(output_index, kv_output)\n"
             "            kv_outputs.append(kv_output)\n"),
        )
    for name, digest in sources.items():
        raw = (source / name).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"{name} differs from Kimi vLLM {revision}")
        if name in edits:
            files[name] = patch_source(raw.decode(), edits[name], name)
    for name, raw in files.items():
        compile(raw, name, "exec")
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    manifest = {"engineRevision": revision, "stageTiming": stage_timing, "sourceSha256": sources,
                "overlaySha256": {name: sha256(raw).hexdigest() for name, raw in files.items()}}
    if queue_gates:
        manifest["queueGates"] = True
    if store_load_timing:
        manifest["storeLoadTiming"] = True
    if causal_store_clocks:
        manifest["causalStoreClocks"] = True
    if destination:
        manifest["destination"] = True
    if device_forward:
        manifest["deviceForward"] = True
    if prefill_window:
        manifest["prefillWindow"] = True
    if agentx_stock:
        manifest["prefixReplayDecision"] = True
    if prefix_forward:
        manifest["prefixForward"] = True
        manifest["promptEndForward"] = True
        manifest["promptEndFixedDrafts"] = True
        manifest["prefixDestination"] = True
        manifest["prefixCausalReports"] = True
    if store_pressure:
        manifest["storePressure"] = True
    if lookup_service:
        manifest["lookupService"] = True
    if ht1_lookup:
        manifest["lookupAdmission"] = True
    (output / "prefill-reuse-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def agentx_store_pressure_edits(imports):
    observer = "from vllm.v1 import dyno_lean_prefill_reuse_shadow as prefill_shadow\n"
    signature = "        skip_zeroing_group_ids: tuple[int, ...] = (),\n    ) -> KVCacheBlocks | None:\n"
    full = "            if required_blocks > self.block_pool.get_num_free_blocks():\n                return None\n"
    step = "        if required_blocks > available_blocks:\n            # Cannot allocate new blocks\n"
    released = "            pool.free_blocks(pool.blocks[bid] for bid in reversed(block_ids))\n"
    return {
        KV_CACHE_MANAGER: (
            (imports, imports + observer),
            (signature, signature.replace("    )", "        dyno_lean_scheduler=None,\n    )")),
            (full, "            free_blocks = self.block_pool.get_num_free_blocks()\n"
                   "            if required_blocks > free_blocks:\n"
                   "                if dyno_lean_scheduler is not None:\n"
                   "                    prefill_shadow.store_allocation_denied(\n"
                   '                        dyno_lean_scheduler, request, self.block_pool, "full",\n'
                   "                        free_blocks, num_blocks_to_allocate, watermark_blocks, 0,\n"
                   "                    )\n"
                   "                return None\n"),
            (step, step + "            if dyno_lean_scheduler is not None:\n"
                          "                prefill_shadow.store_allocation_denied(\n"
                          '                    dyno_lean_scheduler, request, self.block_pool, "step",\n'
                          "                    available_blocks + reserved_blocks, num_blocks_to_allocate,\n"
                          "                    watermark_blocks, reserved_blocks,\n"
                          "                )\n"),
        ),
        STORE_SCHEDULER: (
            (imports, imports + observer),
            (released, released + "            if prefill_shadow.CAPTURE_STORE_PRESSURE:\n"
                                  "                prefill_shadow.store_save_retired(self, pool, store_job_id, block_ids)\n"),
        ),
    }


def agentx_lookup_service_edits(imports):
    # This C56 client has no peek method or early-issue scan. Preserve the
    # native two submission sites and the same nonblocking future decision.
    worker_import = (mooncake.IMPORT, mooncake.WITH_SHADOW)
    scheduler_import = (imports, imports + "from vllm.v1 import dyno_lean_prefill_reuse_shadow as prefill_shadow\n")
    no_lookup_result = ("                        if ext_tokens is None:\n"
                        "                            # The request cannot be scheduled because\n")
    prefetch_args = (
        "        self, req_id: str, num_tokens: int, block_hashes: list[BlockHash]\n"
        "    ) -> bool:\n        \"\"\"Start a lookup for a newly added request;"
    )
    return {
        SCHEDULER: (scheduler_import,
            (no_lookup_result, no_lookup_result.replace(
                "                            # The request", "                            if dyno_lean_prefill_reuse_shadow.CAPTURE_LOOKUP_SERVICE:\n"
                "                                dyno_lean_prefill_reuse_shadow.lookup_capacity(\n"
                "                                    request, self, num_running, token_budget, input_budget,\n"
                "                                    draft_slots, num_async_kv_loads,\n"
                "                                )\n"
                "                            # The request")),),
        STORE_WORKER: (worker_import,
            ("        non_block: bool = False,\n", "        non_block: bool = False,\n        *,\n        observer_request=None,\n"),
            ("                future=self.executor.submit(\n"
             "                    self._lookup, num_tokens, list(block_hashes), deadline\n",
             "                future=prefill_shadow.submit_lookup(\n"
             "                    self.executor, self._lookup, observer_request,\n"
             "                    num_tokens, list(block_hashes), deadline, origin='admission',\n"),
            ("            if non_block and not state.future.done() and remaining_s > 0:\n                return None\n",
             "            checked_ns = prefill_shadow.monotonic_ns() if observer_request is not None and non_block else None\n"
             "            if non_block and not state.future.done() and remaining_s > 0:\n"
             "                if checked_ns is not None:\n"
             "                    prefill_shadow.lookup_pending(observer_request, state.future, checked_ns)\n"
             "                return None\n"),
            ("        result = state.result\n        if not non_block:\n",
             "        result = state.result\n"
             "        prefill_shadow.lookup_observed(observer_request, state.future, result, consumed=True)\n"
             "        if not non_block:\n"),
            (prefetch_args, prefetch_args.replace("BlockHash]\n", "BlockHash], *, observer_request=None\n")),
            ("            future = self.executor.submit(\n"
             "                self._lookup, num_tokens, list(block_hashes), deadline\n",
             "            future = prefill_shadow.submit_lookup(\n"
             "                self.executor, self._lookup, observer_request,\n"
             "                num_tokens, list(block_hashes), deadline, origin='prefetch',\n"),
        ),
        STORE_SCHEDULER: (scheduler_import,
            ("            request.request_id, request.num_tokens, request.block_hashes\n",
             "            request.request_id, request.num_tokens, request.block_hashes,\n"
             "            observer_request=request if prefill_shadow.CAPTURE_LOOKUP_SERVICE else None,\n"),
            ("            non_block=self.lookup_async,\n",
             "            non_block=self.lookup_async,\n"
             "            observer_request=request if prefill_shadow.CAPTURE_LOOKUP_SERVICE else None,\n"),
        ),
    }


def agentx_prefix_forward_edits(imports):
    initialize = "            self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)\n"
    install_blocks = ("            self.block_tables.append_block_ids(\n"
                      "                req_index, new_req_data.block_ids, overwrite=True\n"
                      "            )\n")
    poll = "        if not dummy_run:\n            self.draft_tokens_handler.begin_step(scheduler_output)\n"
    drain = "        torch.accelerator.synchronize()\n        if current_platform.is_rocm():\n"
    edits = [
        (imports, imports + "from vllm.v1 import dyno_lean_prefill_reuse_shadow as prefill_shadow\n"),
        (initialize, initialize + "            if prefill_shadow.CAPTURE_PREFIX_FORWARD:\n"
                     "                prefill_shadow.setup_prefix_forward(self)\n"),
        (install_blocks, install_blocks + "            if prefill_shadow.CAPTURE_DESTINATION:\n"
                         "                prefill_shadow.store_blocks_installed(self, req_id, new_req_data.block_ids)\n"),
        (poll, "        if prefill_shadow.CAPTURE_PREFIX_FORWARD:\n"
               "            prefill_shadow.poll_prefix_forward(self)\n" + poll),
        (drain, drain.replace("        if current_platform", "        if prefill_shadow.CAPTURE_PREFIX_FORWARD:\n"
                             "            prefill_shadow.poll_prefix_forward(self)\n        if current_platform")),
    ]
    for mode, spaces, call in (
        ("full", " " * 12, "model_output = self.cudagraph_manager.run_fullgraph(batch_desc)\n"),
        ("piecewise", " " * 20, "model_output = self.cudagraph_manager.run_pw_graph(\n"
                              "                        self.model, model_inputs\n                    )\n"),
        ("eager", " " * 20, "model_output = self.model(**model_inputs)\n"),
    ):
        original = spaces + call
        edits.append((original, spaces + "with prefill_shadow.prefix_forward_region(\n"
                      + spaces + f"    self, input_batch, scheduler_output, {mode!r}, dummy_run\n"
                      + spaces + "):\n" + indent(original, "    ")))
    return tuple(edits)


def agentx_store_report_edits():
    transfers = ("        return KVConnectorTransferResults(\n"
                 "            finished_sending=done_sending,\n"
                 "            finished_recving=done_recving,\n"
                 "            failed_recving=failed_recving,\n"
                 "        )\n")
    metadata = ("        if self.kv_send_thread is None:\n"
                "            return None\n"
                "        completed_saves = self.kv_send_thread.take_completed_saves()\n"
                "        if not completed_saves:\n"
                "            return None\n"
                "        return MooncakeStoreWorkerMetadata(completed_saves=completed_saves)\n")
    return (
        (transfers, "        if prefill_shadow.CAPTURE_PREFIX_FORWARD:\n"
         "            prefill_shadow.stage_mooncake_report(self, done_recving, failed_recving)\n" + transfers),
        (metadata, "        if prefill_shadow.CAPTURE_PREFIX_FORWARD:\n"
         "            received = prefill_shadow.take_mooncake_report(self)\n"
         "            if received:\n"
         "                saves = self.kv_send_thread.take_completed_saves() if self.kv_send_thread is not None else {}\n"
         "                return MooncakeStoreWorkerMetadata(completed_saves=saves, dyno_lean_store_acknowledgements=received)\n"
         + metadata),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage-timing", action="store_true")
    parser.add_argument("--queue-gates", action="store_true", help="include the optional prefill pending gate observer")
    parser.add_argument("--store-load-timing", action="store_true", help="include rank-local store load timing")
    parser.add_argument("--causal-store-clocks", action="store_true", help="include per-worker receive reports in the scheduler process")
    parser.add_argument("--destination", action="store_true", help="include allocator and model input table observations")
    parser.add_argument("--device-forward", action="store_true", help="include bounded CUDA stream checkpoints")
    parser.add_argument("--prefill-window", action="store_true", help="include the native first prefill result marker")
    parser.add_argument("--agentx-stock", action="store_true", help="stage the scheduler-only window on the pinned GB300 AgentX engine")
    parser.add_argument("--prefix-forward", action="store_true", help="include first prefill batch and CUDA stream evidence")
    parser.add_argument("--store-pressure", action="store_true", help="include the prefill allocation and store pin observer")
    parser.add_argument("--lookup-service", action="store_true", help="follow the C56 lookup executor and scheduler polls")
    parser.add_argument("--ht1-lookup", action="store_true", help="stage lookup and prefill timing on the original HT1 overlay")
    args = parser.parse_args()
    stage(args.source, args.output, args.stage_timing, args.queue_gates, args.store_load_timing,
          args.causal_store_clocks, args.destination, args.device_forward, args.prefill_window,
          agentx_stock=args.agentx_stock, prefix_forward=args.prefix_forward, store_pressure=args.store_pressure,
          lookup_service=args.lookup_service, ht1_lookup=args.ht1_lookup)


if __name__ == "__main__":
    main()
