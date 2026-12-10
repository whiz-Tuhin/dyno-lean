"""Replay the pinned MLA workspace selector against the archived GB300 recipe."""

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

from dynosim.capture import json_bytes
from .audit_glm_c640 import sha256
from .check_glm_pair_witness import LEAN
from .check_glm_prefill_trace import verify
from .glm_c640_profile_window import REFERENCE
from .prepare_glm_c640_capture import read_baseline
from .stage_glm_prefill_trace import EXECUTOR, REVISION, SOURCES


SHORT_SEQUENCE_ENV = "TRTLLM_MLA_SHORT_SEQ_MHA_THRESHOLD"
SOURCE_HASHES = {
    "_util.py": "e9cad6c46a3f76b6a41338c2d622caa7e76c68656a56a0965be082e647cee1ae",
    "trtllm.py": "6b4a7c082c2bc7b069a4e444380f10668ce3792523a7b2b913654648346c6721",
    "dsa_module.py": "86405c53c5d2e3179327d4b982aecebef3e856ca39957169d372198fec5555de",
    "platform.py": "0619ecea8cd6ee11c2092f963fea64c5bb933ec4b8168bd7530831f8ecd8f2a7",
    "attentionOp.cpp": "e9673ccf48439688be94dc0e4e782c744530014295fc5cee5259b3a4d5cd3643",
}


def native_function(path, name, globals_, owner=None):
    nodes = ast.parse(path.read_bytes()).body
    if owner is not None:
        nodes = next(node.body for node in nodes if isinstance(node, ast.ClassDef) and node.name == owner)
    method = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == name)
    method.decorator_list = []

    class ResolvePinnedImport(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if node.level and all(alias.name in globals_ for alias in node.names):
                return ast.copy_location(ast.Pass(), node)
            return node

    module = ast.Module(body=[ResolvePinnedImport().visit(method)], type_ignores=[])
    exec(compile(module, path, "exec"), globals_)
    return globals_[name]


def verify_archive(path):
    inputs = path / "extracted"
    baseline = read_baseline(inputs / "config.yaml")
    args = baseline["roles"]["prefill"]["args"]
    if (args["kv_cache_config"]["dtype"], args["sparse_attention_config"]["algorithm"], args["enable_attention_dp"]) != ("fp8", "dsa", True):
        raise ValueError("the archived prefill runtime has a different attention path")
    fingerprint_path = inputs / "fingerprint_prefill_w0.json"
    fingerprint = json.loads(fingerprint_path.read_bytes())
    reference = json.loads(REFERENCE.read_bytes())
    if (sha256(fingerprint_path) != reference["archivedInputSha256"]["prefillFingerprint"]
            or SHORT_SEQUENCE_ENV in fingerprint["env"] or SHORT_SEQUENCE_ENV in baseline["roles"]["prefill"]["env"]):
        raise ValueError("the archived environment does not establish the default DSA threshold")
    readbacks = {}
    for log in sorted(inputs.glob("*_prefill_w?.out")):
        data = log.read_text(errors="replace")
        keys = ("compute capability (10, 3)", "context_parallel_size=1", "attn_backend='TRTLLM'",
                "sparse_attention_config=DeepSeekSparseAttentionConfig(algorithm='dsa'")
        fp8 = re.search(r"kv_cache_config=KvCacheConfig\([^\n)]*\bdtype='fp8'(?:[,)]|$)", data)
        if not fp8 or not all(key in data for key in keys) or SHORT_SEQUENCE_ENV in data:
            raise ValueError(f"the prefill startup readback changed in {log.name}")
        readbacks[log.name] = sha256(log)
    if len(readbacks) != 4:
        raise ValueError("expected startup readbacks from all four prefill workers")
    return readbacks


def qualify(archive, source, lean):
    observed = {name: sha256(source / name) for name in SOURCE_HASHES}
    if observed != SOURCE_HASHES:
        raise ValueError("the workspace source differs from the pinned TensorRT-LLM revision")
    log_hashes = verify_archive(archive)
    executor = archive / "source/py_executor.py"
    if sha256(executor) != SOURCES[EXECUTOR]:
        raise ValueError("the archived scheduler differs from the pinned TensorRT-LLM revision")
    env = {}
    sm_version = lambda: 103
    in_family = native_function(source / "platform.py", "is_sm_100f", {"get_sm_version": sm_version})
    threshold = native_function(source / "dsa_module.py", "_get_short_seq_mha_threshold", {"os": NS(environ=env)})
    cpp = (source / "attentionOp.cpp").read_text()
    function = re.search(r"^size_t contextMlaWorkspaceBytesPerToken\(.*?^\}", cpp, re.MULTILINE | re.DOTALL)[0]
    model = NS(pretrained_config=NS(num_attention_heads=32, qk_rope_head_dim=64, qk_nope_head_dim=128, v_head_dim=128),
               quant_config=NS(quant_mode=NS(has_fp8_kv_cache=lambda: True, has_fp4_kv_cache=lambda: False)),
               sparse_attention_config=NS(algorithm="dsa"))
    # Only the dense control uses the fixture dimensions. The sparse branch returns before sizing any head.
    mapping = NS(enable_attention_dp=True, tp_size=4, has_cp_helix=lambda: False)
    with TemporaryDirectory(prefix="dyno-glm-dsa-workspace-") as directory:
        src = Path(directory) / "workspace.cc"
        binary = src.with_suffix("")
        src.write_text("#include <cstdlib>\n#include <cstdint>\n#include <iostream>\n" + function + "\n"
                       "int main(int argc, char** argv) { if (argc != 8) return 1;\n"
                       "std::cout << contextMlaWorkspaceBytesPerToken(std::atoi(argv[1]), std::atoi(argv[2]), "
                       "std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]), std::atoi(argv[6]), std::atoi(argv[7])); }\n")
        subprocess.run(["c++", "-std=c++17", str(src), "-o", str(binary)], check=True, timeout=30)

        def workspace_cost(num_attn_heads, qk_rope_head_dim, qk_nope_head_dim, v_head_dim,
                           fp8_context_mla, separate_q_and_kv_input, sparse_mla):
            args = (num_attn_heads, qk_rope_head_dim, qk_nope_head_dim, v_head_dim,
                    fp8_context_mla, separate_q_and_kv_input, sparse_mla)
            return int(subprocess.check_output([str(binary), *(str(int(value)) for value in args)], timeout=10))

        selector = native_function(source / "trtllm.py", "runtime_workspace_bytes_per_token", {
            "is_mla": lambda _: True, "get_sm_version": sm_version, "is_sm_100f": in_family,
            "_has_fp8_context_mla_fmha": lambda _: True, "has_sparse_mla_hooks": lambda name: name == "dsa",
            "_get_short_seq_mha_threshold": threshold, "thop": NS(get_context_mla_workspace_bytes_per_token=workspace_cost),
        }, "TrtllmAttention")
        sparse = selector(None, model, mapping)
        env[SHORT_SEQUENCE_ENV] = "1024"
        fallback = selector(None, model, mapping)
    estimator = (source / "_util.py").read_text()
    if (sparse != 0 or fallback <= 0 or "if w_bytes_per_token > 0 and kv_len_cap:" not in estimator
            or "kv_cache_manager.fp8_ctx_mla_kv_len_cap = self._fp8_ctx_mla_kv_len_cap" not in estimator):
        raise ValueError("the source replay did not distinguish sparse and dense workspace reservation")
    contexts = [{"nativeId": 1, "attended": 65536, "estimatedCompute": 2048},
                {"nativeId": 2, "attended": 98304, "estimatedCompute": 2048}]
    row = {"workspaceCap": None, "tokenBudget": 8192, "generationEstimate": 0,
           "candidates": contexts, "admitted": [1, 2], "issued": [1, 2]}
    verdict = verify(lean, [row], kind="prefill-workspace")
    return {"schemaVersion": 1, "kind": "glm-c640-workspace-engagement", "archivedJobId": "48819",
            "scope": "Source replay of the archived FP8 DSA recipe, with a short-sequence MHA counterexample",
            "sourceRevision": REVISION, "sourceSha256": observed, "prefillStartupReadbacks": log_hashes,
            "workspaceBytesPerToken": sparse, "shortSequenceMhaControlBytesPerToken": fallback,
            "inferredWorkspaceCap": None, "nativeWorkspaceReadback": False, "leanVerdict": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "source", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.archive, args.source, args.lean)))


if __name__ == "__main__":
    main()
