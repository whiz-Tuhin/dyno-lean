"""Drive the installed vLLM scheduler with controlled NIXL completion callbacks."""

import copy
import hashlib
import importlib.util
import inspect
import json
import platform
import tempfile
from dataclasses import replace
from pathlib import Path

import torch
import vllm
from transformers import OPTConfig
from vllm import SamplingParams
from vllm.config import CacheConfig, DeviceConfig, KVTransferConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager


BLOCK_SIZE = 16
POOL_BLOCKS = 16


def make_scheduler(model_path):
    OPTConfig(hidden_size=128, num_hidden_layers=2, num_attention_heads=2, ffn_dim=512).save_pretrained(model_path)
    cache = CacheConfig(block_size=BLOCK_SIZE, enable_prefix_caching=True)
    cache.num_gpu_blocks = POOL_BLOCKS
    cache.kv_cache_layout = "LBNHC"
    configuration = VllmConfig(
        model_config=ModelConfig(model=str(model_path), max_model_len=128, dtype="float16"),
        cache_config=cache,
        scheduler_config=SchedulerConfig(max_model_len=128, max_num_seqs=4, max_num_batched_tokens=128,
                                         enable_chunked_prefill=True, async_scheduling=False,
                                         is_encoder_decoder=False),
        device_config=DeviceConfig("cpu"),
        kv_transfer_config=KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_consumer"),
    )
    kv_cache = KVCacheConfig(num_blocks=POOL_BLOCKS, kv_cache_tensors=[], kv_cache_groups=[
        KVCacheGroupSpec(["layer"], FullAttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1,
                                                     head_size=1, dtype=torch.float32)),
    ])
    return Scheduler(vllm_config=configuration, kv_cache_config=kv_cache, log_stats=False,
                     structured_output_manager=StructuredOutputManager(configuration), block_size=BLOCK_SIZE)


def make_request(request_id):
    request = Request(request_id=request_id, prompt_token_ids=list(range(40)),
                      sampling_params=SamplingParams(max_tokens=1), pooling_params=None, mm_features=None,
                      block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256))
    request.kv_transfer_params = {
        "do_remote_prefill": True, "do_remote_decode": False, "remote_engine_id": "probe-prefill",
        "remote_request_id": f"prefill-{request_id}", "remote_block_ids": [0, 1, 2],
        "remote_host": "127.0.0.1", "remote_port": 1234, "tp_size": 1,
    }
    return request


def complete_receive(scheduler, scheduled, request):
    callback = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    callback.kv_connector_output = KVConnectorOutput(finished_recving={request.request_id})
    scheduler.update_from_output(scheduled, callback)


def fingerprint(cls):
    source = Path(inspect.getfile(cls))
    return {"name": cls.__name__, "source": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}


def probe(scheduler):
    old = make_request("attempt-0")
    retry = make_request("attempt-1")
    pool = scheduler.kv_cache_manager.block_pool
    initial_free = pool.free_block_queue.num_free_blocks
    allocations = scheduler.kv_cache_manager.coordinator.single_type_managers[0].req_to_blocks

    scheduler.add_request(old)
    first = scheduler.schedule()
    assert first.total_num_scheduled_tokens == 0 and old.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    old_blocks = [block.block_id for block in allocations[old.request_id]]
    assert old_blocks and pool.free_block_queue.num_free_blocks < initial_free
    scheduler.update_from_output(first, EMPTY_MODEL_RUNNER_OUTPUT)
    scheduler.finish_requests(old.request_id, RequestStatus.FINISHED_ABORTED)
    assert [block.block_id for block in allocations[old.request_id]] == old_blocks

    scheduler.add_request(retry)
    before_late = scheduler.schedule()
    assert before_late.total_num_scheduled_tokens == 0 and retry.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    retry_blocks = [block.block_id for block in allocations[retry.request_id]]
    assert retry_blocks and not set(retry_blocks).intersection(old_blocks)
    complete_receive(scheduler, before_late, old)
    assert old.request_id not in allocations and old.request_id not in scheduler.requests
    assert retry.request_id not in scheduler.finished_recving_kv_req_ids
    assert [block.block_id for block in allocations[retry.request_id]] == retry_blocks

    after_late = scheduler.schedule()
    assert after_late.total_num_scheduled_tokens == 0 and retry.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    complete_receive(scheduler, after_late, retry)
    after_own = scheduler.schedule()
    scheduled_tokens = after_own.num_scheduled_tokens[retry.request_id]
    assert scheduled_tokens > 0 and retry.status == RequestStatus.RUNNING
    output_fields = {"req_ids": [retry.request_id], "sampled_token_ids": [[7]]}
    if "req_id_to_index" in inspect.signature(ModelRunnerOutput).parameters:
        output_fields["req_id_to_index"] = {retry.request_id: 0}
    output = replace(EMPTY_MODEL_RUNNER_OUTPUT, **output_fields)
    scheduler.update_from_output(after_own, output)
    assert not scheduler.requests and not allocations
    assert pool.free_block_queue.num_free_blocks == initial_free

    return {
        "oldBlocks": old_blocks, "retryBlocks": retry_blocks,
        "tokensAfterOldCallback": after_late.total_num_scheduled_tokens,
        "tokensAfterOwnCallback": scheduled_tokens, "initialFreeBlocks": initial_free,
        "finalFreeBlocks": pool.free_block_queue.num_free_blocks,
    }


def main():
    print(json.dumps({"vllm": vllm.__version__, "machine": platform.machine(),
                      "kvHintsModule": importlib.util.find_spec("vllm.v1.kv_hints") is not None,
                      "kvcrModule": importlib.util.find_spec("kvcr") is not None}), flush=True)
    init_none_hash(sha256)
    with tempfile.TemporaryDirectory() as directory:
        scheduler = make_scheduler(Path(directory))
        try:
            result = probe(scheduler)
            print(json.dumps({"scope": "scheduler with injected NIXL callbacks", "vllm": vllm.__version__,
                              "machine": platform.machine(), "scheduler": fingerprint(type(scheduler)),
                              "connector": fingerprint(type(scheduler.connector)), "observations": result}))
        finally:
            scheduler.shutdown()


if __name__ == "__main__":
    main()
