"""Source hooks for the optional cache lookup extension in Kimi int-96c."""


STORE_PATH = "vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store"
SOURCE = {
    "data.py": "aadc251144c41829f65486556660e565e8d7f83abdcea2e31de0f20639c234f6",
    "protocol.py": "b4f57dd47f147a556890a1dd8183f56ec8a6b66ee8dc4a8c96d092f5a1cc2373",
    "worker.py": "11d89d85a166b442347240b859bfad786ec741b9e6ca3b1b0500b34e4e3347e8",
    "scheduler.py": "471ed485035ccd07eda3ab5f1d18c7df0f1599531546dd794e9fba5b9d73e464",
}

IMPORT = "from vllm.logger import init_logger\n"
WITH_SHADOW = IMPORT + "from vllm.v1 import dyno_lean_prefill_reuse_shadow as prefill_shadow\n"

PROBE = (
    "        provenance = (\n"
    "            prefill_shadow.StoreProbe()\n"
    "            if observe and len(block_hashes) * self.hash_block_size >= token_len\n"
    "            else None\n"
    "        )\n"
    "        if provenance is not None:\n"
    "            exists_fn = provenance.bind(exists_fn)\n"
)

RESULT_FIELDS = (
    "    older_tail_boundaries: tuple[TailKeyBoundary, ...] = ()\n\n\n@dataclass\nclass LoadSpec:"
)

SERVER_QUERY = "                    result = self.store_worker.lookup(num_tokens, block_hashes)\n"
CLIENT_SEND = "        return decode_lookup_response(self._request(all_frames, deadline))\n"
LOOKUP_SKIPS = (
    "        if not self.enable_lookup or _k31_store_bypass() or _k31_skip_lookup(request):\n"
    "            return 0, False\n\n"
    "        if request.num_tokens < self._lookup_align():\n"
    "            return 0, False\n"
)
WITH_SKIP_PROVENANCE = LOOKUP_SKIPS.replace(
    "            return 0, False\n",
    "            if prefill_shadow.CAPTURE_STORE:\n"
    "                prefill_shadow.remember_store_lookup(request)\n"
    "            return 0, False\n",
)

EDITS = {
    "data.py": ((RESULT_FIELDS, RESULT_FIELDS.replace(
        "\n\n\n@dataclass", "\n    dyno_lean_lookup: str | None = field(default=None, compare=False, repr=False)"
        "\n\n\n@dataclass"
    )),),
    "worker.py": (
        (IMPORT, WITH_SHADOW),
        ("        k31_one_round: bool = False,\n", "        k31_one_round: bool = False,\n        observe: bool = False,\n"),
        ("                plan, num_tokens, token_len, block_hashes, op_prefix\n",
         "                plan, num_tokens, token_len, block_hashes, op_prefix, observe=observe\n"),
        ("        lookup_start = time.perf_counter()\n        try:\n            res = exists_fn(candidate_keys)",
         PROBE + "        lookup_start = time.perf_counter()\n        try:\n            res = exists_fn(candidate_keys)"),
        ("            num_tokens, token_len, block_hashes, exists_set, present_tails, op_prefix\n",
         "            num_tokens, token_len, block_hashes, exists_set, present_tails, op_prefix, provenance=provenance\n"),
        ("        longest: tuple[MooncakeLookupResult, tuple[list[bool], ...]] | None = None,\n",
         "        longest: tuple[MooncakeLookupResult, tuple[list[bool], ...]] | None = None,\n"
         "        provenance: prefill_shadow.StoreProbe | None = None,\n"),
        ("        if self._selective_lease is not None:\n            hit = self._selective_lease.lease_hit(",
         "        before_lease = hit.hit_length\n"
         "        if self._selective_lease is not None:\n            hit = self._selective_lease.lease_hit("),
        ("        return hit\n\n    @staticmethod\n    def _older_tail_boundaries(",
         "        if provenance is not None:\n            provenance.finish(hit, before_lease)\n"
         "        return hit\n\n    @staticmethod\n    def _older_tail_boundaries("),
        ("        op_prefix: str,\n    ) -> MooncakeLookupResult | None:",
         "        op_prefix: str,\n        observe: bool = False,\n    ) -> MooncakeLookupResult | None:"),
        ("        start = time.perf_counter()\n        try:\n            probed = self._k31_hier_exists(",
         PROBE + "        start = time.perf_counter()\n        try:\n            probed = self._k31_hier_exists("),
        ("            longest=longest,\n", "            longest=longest,\n            provenance=provenance,\n"),
        (SERVER_QUERY + "                    self.socket.send(encode_lookup_response(result))\n",
         "                    observe = len(all_frames) == 5 and bytes(all_frames[4]) == prefill_shadow.LOOKUP_EXTENSION\n"
         "                    result = self.store_worker.lookup(num_tokens, block_hashes, observe=observe)\n"
         "                    payload = encode_lookup_response(result)\n"
         "                    if observe:\n"
         "                        payload = prefill_shadow.encode_lookup_reply(payload, result)\n"
         "                    self.socket.send(payload)\n"),
        (CLIENT_SEND,
         "        if prefill_shadow.CAPTURE_STORE:\n"
         "            payload = self._request((*all_frames, prefill_shadow.LOOKUP_EXTENSION), deadline)\n"
         "            return prefill_shadow.decode_lookup_reply(payload, decode_lookup_response)\n"
         + CLIENT_SEND),
    ),
    "scheduler.py": (
        (IMPORT, WITH_SHADOW),
        (LOOKUP_SKIPS, WITH_SKIP_PROVENANCE),
        ("        num_external_hit_tokens = lookup_result.hit_length\n",
         "        if prefill_shadow.CAPTURE_STORE:\n"
         "            prefill_shadow.remember_store_lookup(request, lookup_result)\n"
         "        num_external_hit_tokens = lookup_result.hit_length\n"),
    ),
}


PREFETCH_ARGS = (
    "        self, req_id: str, num_tokens: int, block_hashes: list[BlockHash]\n"
    "    ) -> bool:\n        \"\"\"Start a lookup for a newly added request;"
)
PEEK_RESULT = (
    "        try:\n"
    "            return future.result(timeout=0).hit_length\n"
    "        except Exception:  # noqa: BLE001  (an error is the lookup path's to report)\n"
    "            return None\n"
)

TIMING_EDITS = {
    "worker.py": (
        ("        non_block: bool = False,\n",
         "        non_block: bool = False,\n        *,\n        observer_request=None,\n"),
        ("                future=self.executor.submit(\n"
         "                    self._lookup, num_tokens, list(block_hashes), deadline\n",
         "                future=prefill_shadow.submit_lookup(\n"
         "                    self.executor, self._lookup, observer_request, num_tokens, list(block_hashes), deadline\n"),
        ("        result = state.result\n        if not non_block:\n",
         "        result = state.result\n"
         "        prefill_shadow.lookup_observed(observer_request, state.future, result, consumed=True)\n"
         "        if not non_block:\n"),
        ("    def peek(self, req_id: str) -> int | None:\n",
         "    def peek(self, req_id: str, *, observer_request=None) -> int | None:\n"),
        ("        if state.result is not None:\n            return state.result.hit_length\n",
         "        if state.result is not None:\n"
         "            prefill_shadow.lookup_observed(observer_request, state.future, state.result, consumed=False)\n"
         "            return state.result.hit_length\n"),
        (PEEK_RESULT, PEEK_RESULT.replace("return future.result(timeout=0).hit_length", "result = future.result(timeout=0)")
         + "        prefill_shadow.lookup_observed(observer_request, future, result, consumed=False)\n"
         "        return result.hit_length\n"),
        (PREFETCH_ARGS, PREFETCH_ARGS.replace("BlockHash]\n", "BlockHash], *, observer_request=None\n")),
        ("            future = self.executor.submit(\n"
         "                self._lookup, num_tokens, list(block_hashes), deadline\n",
         "            future = prefill_shadow.submit_lookup(\n"
         "                self.executor, self._lookup, observer_request, num_tokens, list(block_hashes), deadline\n"),
    ),
    "scheduler.py": (
        ("        self.client.prefetch(\n            request.request_id, request.num_tokens, request.block_hashes\n",
         "        self.client.prefetch(\n"
         "            request.request_id, request.num_tokens, request.block_hashes, observer_request=request\n"),
        ("        return self.client.prefetch(\n            request.request_id, request.num_tokens, request.block_hashes\n",
         "        return self.client.prefetch(\n"
         "            request.request_id, request.num_tokens, request.block_hashes, observer_request=request\n"),
        ("        return self.client.peek(request.request_id)\n",
         "        return self.client.peek(request.request_id, observer_request=request)\n"),
        (WITH_SKIP_PROVENANCE,
         "        prefill_shadow.lookup_observed(request, None, None, consumed=True)\n" + WITH_SKIP_PROVENANCE),
        ("            non_block=self.lookup_async,\n",
         "            non_block=self.lookup_async,\n            observer_request=request,\n"),
    ),
}
