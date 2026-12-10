"""Stage the decode side of the pinned Kimi AgentX trace."""

from hashlib import sha256
import json
from pathlib import Path
from textwrap import indent

from .kimi_agentx_prefill_import import FORWARD_EVENTS, MODEL_RUNNER
from .stage_kimi_first_decode import REQUEST, SCHEDULER, NIXL_BASE, SOURCE
from .stage_kimi_prefill_reuse import AGENTX_MODEL_RUNNER_SHA256, AGENTX_REVISION, AGENTX_SCHEDULER_SHA256
from .vllm_nixl_receive_probe import patch_source


PROBE = "vllm/v1/dyno_lean_kimi_decode_handoff.py"
ORIGINALS = {REQUEST: SOURCE[REQUEST], SCHEDULER: AGENTX_SCHEDULER_SHA256,
             NIXL_BASE: "59e7080e96c8970e7b137412fd468e0c1c96b0144883dfb31c28dc93ecea1517"}


def stage(source, output, *, device_forward=False):
    import_probe = "from vllm.v1 import dyno_lean_kimi_decode_handoff as handoff\n"
    logger_import = "from vllm.logger import init_logger\n"
    request_begin = "        return cls(\n            request_id=request.request_id,"
    request_end = "            block_hashes=block_hashes,\n        )\n\n    def append_output_token_ids("
    pending = "                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS\n"
    reported = "                self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)\n"
    admitted = "                scheduled_new_reqs.append(request)\n"
    turn_open = "        req_to_new_blocks: dict[str, KVCacheBlocks] = {}\n"
    turn_close = "        return scheduler_output\n\n    def _build_kv_connector_meta("
    output_stat = "                prefill_stats = request.take_prefill_stats()\n"
    receive_setup = "        direct_device_recving = set[str]()\n"
    read = "            direct_device_recving.add(req_id)\n"
    ready = "        self._sync_device_after_direct_recv(direct_device_recving)\n"
    edits = {
        REQUEST: (("from vllm.v1.engine import (", import_probe + "from vllm.v1.engine import ("),
                  (request_begin, request_begin.replace("return cls(", "native = cls(")),
                  (request_end, request_end.replace("\n\n    def", "\n        if handoff.ENABLED:\n"
                                                      "            handoff.remember(native, request)\n"
                                                      "        return native\n\n    def"))),
        SCHEDULER: ((logger_import, logger_import + import_probe),
                    (turn_open, "        dyno_lean_turn = handoff.open_turn(self) if handoff.ENABLED else None\n" + turn_open),
                    (pending, pending + "                    if handoff.ENABLED:\n"
                                        "                        handoff.pending(self, request, num_external_computed_tokens)\n"),
                    (reported, reported + "                if handoff.ENABLED:\n"
                                          "                    handoff.reported(self, req, kv_connector_output)\n"),
                    (admitted, admitted + "                if handoff.ENABLED:\n"
                                          "                    handoff.admitted(self, request, dyno_lean_turn,\n"
                                          "                                     num_new_tokens, draft_slots, context_pages)\n"),
                    (turn_close, "        if dyno_lean_turn is not None:\n"
                                 "            handoff.close_turn(self, dyno_lean_turn, scheduler_output, token_budget,\n"
                                 "                               input_budget, prefill_context_pages, preempted_reqs)\n"
                                 + turn_close),
                    (output_stat, "                if handoff.ENABLED:\n"
                                  "                    handoff.first_result(request, new_token_ids, output_is_stale,\n"
                                  "                                         request.status == RequestStatus.FINISHED_ERROR)\n"
                                  + output_stat)),
        NIXL_BASE: ((logger_import, logger_import + import_probe),
                    (receive_setup, receive_setup + "        if handoff.ENABLED:\n            dyno_lean_reads = []\n"),
                    (read, read + "            if handoff.ENABLED:\n"
                                  "                handoff.remember_worker_read(dyno_lean_reads, req_id, meta)\n"),
                    (ready, ready + "        if handoff.ENABLED:\n"
                                    "            handoff.worker_returns(self, dyno_lean_reads)\n")),
    }
    files = {PROBE: Path(__file__).with_name("vllm_kimi_decode_handoff.py").read_bytes()}
    originals = dict(ORIGINALS)
    if device_forward:
        originals[MODEL_RUNNER] = AGENTX_MODEL_RUNNER_SHA256
        edits[MODEL_RUNNER] = device_forward_edits(logger_import, import_probe)
        files[FORWARD_EVENTS] = Path(__file__).with_name("vllm_ranked_forward_events.py").read_bytes()
    for name, digest in originals.items():
        raw = (source / name).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"{name} differs from the pinned Kimi AgentX engine")
        files[name] = patch_source(raw.decode(), edits[name], name)
    output.mkdir(parents=True)
    for name, raw in files.items():
        compile(raw, name, "exec")
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    manifest = {"kind": "kimi-agentx-decode-handoff", "engineRevision": AGENTX_REVISION, "sourceSha256": originals,
                "overlaySha256": {name: sha256(raw).hexdigest() for name, raw in files.items()}}
    if device_forward:
        manifest["deviceForward"] = True
    (output / "decode-handoff-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def device_forward_edits(logger_import, import_probe):
    initialize = "            self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)\n"
    poll = "        if not dummy_run:\n            self.draft_tokens_handler.begin_step(scheduler_output)\n"
    before = "        # Run model.\n        if batch_desc.cg_mode == CUDAGraphMode.FULL:\n"
    edits = [
        (logger_import, logger_import + import_probe),
        (initialize, initialize + "            if handoff.CAPTURE_DEVICE:\n"
                     "                handoff.setup_device_forward(self)\n"),
        (poll, "        if handoff.CAPTURE_DEVICE:\n            handoff.poll_device_forward(self)\n" + poll),
        (before, "        dyno_lean_members = []\n"
                 "        if handoff.CAPTURE_DEVICE and not dummy_run:\n"
                 "            dyno_lean_members = handoff.forward_members(scheduler_output, input_batch)\n" + before),
    ]
    for mode, spaces, call in (
        ("full", " " * 12, "model_output = self.cudagraph_manager.run_fullgraph(batch_desc)\n"),
        ("piecewise", " " * 20, "model_output = self.cudagraph_manager.run_pw_graph(\n"
                              "                        self.model, model_inputs\n                    )\n"),
        ("eager", " " * 20, "model_output = self.model(**model_inputs)\n"),
    ):
        original = spaces + call
        wrapped = f"{spaces}with handoff.forward_region(self, dyno_lean_members, {mode!r}):\n"
        edits.append((original, wrapped + indent(original, "    ")))
    return tuple(edits)
