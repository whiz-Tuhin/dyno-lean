"""Stage and qualify a prefill recorder on the released ARM64 Ergo Python sources."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from . import ergo_prefill_trace
from .qualify_hybrid_window_reuse import SOURCE as SWA_SOURCE, qualify, validator_from_source


ARM64_MANIFEST = "sha256:2bbb1c9c8748a0693c4630c3033fa3693430e6d08fbefa057960f5d406b17863"
RUNTIME_SOURCE = "f27c133cb24dbfc9c139628b81582212ff533d83"
REQUEST = "python/sglang/srt/managers/req.py"
BATCH = "python/sglang/srt/managers/schedule_batch.py"
RECORDER = "python/sglang/srt/managers/dyno_lean_ergo_prefill.py"
EXACT_FILES = {
    REQUEST: "dedf80b55b753b803de105bb43a15740f81bd1328317c28467a9d34466ea7632",
    BATCH: "8f89088fc58c99ee9ab07462e07c7d8bea619a907b920e97d50419c4657b8a08",
    SWA_SOURCE: "68afed0580dbe0fabae10548697453c6b9b4819a162773d1efe3a6234cc91274",
}
TRACE_IMPORT = "from sglang.srt.managers.dyno_lean_ergo_prefill import TRACE as _DYNO_LEAN_ERGO_TRACE\n"
PATCHES = {
    REQUEST: (
        ("from sglang.srt.mem_cache.common import RetractionBackup, match_kv_cache\n", TRACE_IMPORT),
        ("            self.mamba_branching_seqlen = match_result.mamba_branching_seqlen\n",
         "            if _DYNO_LEAN_ERGO_TRACE is not None and is_scheduler_io_rank():\n"
         "                _DYNO_LEAN_ERGO_TRACE.matched(self, match_result, input_len, key_limit)\n"),
    ),
    BATCH: (
        ("from sglang.srt.managers.req import Req\n", TRACE_IMPORT),
        ("            if get_exec().mamba.enable_mamba_extra_buffer:\n"
         "                track_entry = self._mamba_radix_cache_v2_req_prepare_for_extend(req)\n",
         "            if (_DYNO_LEAN_ERGO_TRACE is not None and req.extend_batch_idx == 1\n"
         "                    and is_scheduler_io_rank()):\n"
         "                _DYNO_LEAN_ERGO_TRACE.prepared(req, get_parallel(), seq_len, pre_len)\n\n"),
    ),
}
RANK_IMPORT = "from sglang.srt.runtime_context import is_scheduler_io_rank\n"


def stage(source, directory):
    if source.resolve() == directory.resolve():
        raise ValueError("write the trace overlay to a separate directory")
    changed = {}
    for path in EXACT_FILES:
        native = (source / path).read_bytes()
        if sha256(native).hexdigest() != EXACT_FILES[path]:
            raise ValueError(f"{path} differs from the released ARM64 Ergo runtime")
        if path not in PATCHES:
            continue
        content = native.decode()
        for anchor, injection in PATCHES[path]:
            if content.count(anchor) != 1:
                raise ValueError(f"missing or ambiguous trace anchor in {path}")
            if injection == TRACE_IMPORT:
                injection += RANK_IMPORT
            content = content.replace(anchor, injection + anchor)
        compile(content, path, "exec")
        changed[path] = content.encode()
    changed[RECORDER] = Path(ergo_prefill_trace.__file__).read_bytes()
    for path, raw in changed.items():
        output = directory / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(raw)
    return {path: sha256(raw).hexdigest() for path, raw in changed.items()}


def compiled_hook(path, class_name, function, method):
    """Execute the staged call site independently of SGLang's GPU runtime."""
    owner, = [node for node in ast.parse(path.read_bytes()).body
              if isinstance(node, ast.ClassDef) and node.name == class_name]
    call_site, = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == function]
    hook, = [node for node in ast.walk(call_site) if isinstance(node, ast.If)
             and "_DYNO_LEAN_ERGO_TRACE" in ast.unparse(node.test)
             and any(isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                     and ast.unparse(statement.value.func) == f"_DYNO_LEAN_ERGO_TRACE.{method}"
                     for statement in node.body)]
    return compile(ast.Module(body=[hook], type_ignores=[]), str(path), "exec")


def exercise_staged_hooks(directory):
    match = compiled_hook(directory / REQUEST, "Req", "init_next_round_input", "matched")
    prepared = compiled_hook(directory / BATCH, "ScheduleBatch", "prepare_for_extend", "prepared")
    reporter = ergo_prefill_trace.PrefillTrace({"scope": "ergo-test-worker", "cacheSalt": "diagnostic", "maxRecords": 2})
    req = SimpleNamespace(rid="native-prefill-7", cache_salt="diagnostic", extend_batch_idx=0, extend_len=129,
                          cached_tokens_device=512, cached_tokens_host=384, cached_tokens_storage=0,
                          _cache_breakdown_computed=True)
    result = SimpleNamespace(full_kv_hit_length=1024, full_device_match_len=1024, device_prefix_len=256,
                             host_hit_length=384, window_host_hit_lengths={"swa": 128})
    rank = SimpleNamespace(world_rank=8, dp_rank=1, attn_dp_rank=0)
    ns = {"_DYNO_LEAN_ERGO_TRACE": reporter, "is_scheduler_io_rank": lambda: True, "get_parallel": lambda: rank,
          "req": req, "self": req, "match_result": result, "input_len": 1025, "key_limit": 1024,
          "seq_len": 1025, "pre_len": 896}
    rows = []
    with (patch.object(ergo_prefill_trace.LOGGER, "info", side_effect=lambda _, marker, row: rows.append(json.loads(row))),
          patch.object(ergo_prefill_trace, "monotonic_ns", side_effect=[10, 20, 25])):
        for worker, salt in ((False, "diagnostic"), (True, "other-namespace")):
            req.cache_salt = salt
            ns["is_scheduler_io_rank"] = lambda: worker
            exec(match, ns)
            req.extend_batch_idx = 1
            exec(prepared, ns)
            req.extend_batch_idx = 0
        if rows or hasattr(req, "_dyno_lean_ergo_match"):
            raise ValueError("a non-IO rank or a different cache namespace was traced")
        req.cache_salt = "diagnostic"
        ns["is_scheduler_io_rank"] = lambda: True
        exec(match, ns)
        result.device_prefix_len = 512
        exec(match, ns)
        req.extend_batch_idx = 1
        exec(prepared, ns)
        exec(prepared, ns)
        req.extend_batch_idx = 2
        exec(prepared, ns)
    row, = rows
    if (row["engineRequestId"] != req.rid or row["worldRank"] != 8
            or row["beforeLoad"]["devicePrefixTokens"] != 512 or row["firstPrepared"]["prefixTokens"] != 896
            or row["beforeLoad"]["matchedNs"] > row["firstPrepared"]["preparedNs"]):
        raise ValueError("the staged hooks failed to join pre-load match and first prepared extent")
    return row


def check_trace(checker, observed):
    expected = {"offerId": "offer-7", "attemptId": "attempt-21", "inputTokens": 1025,
                "scope": "ergo-test-worker", "engineRequestId": "native-prefill-7", "worldRank": 8,
                "replicaRank": 1, "attentionDpRank": 0}
    receipt = {"schemaVersion": 1, "kind": "ergo-prefill-trace", "expected": [expected], "observed": [observed]}

    def run(rows, reason, exit_code):
        with TemporaryDirectory(prefix="dyno-ergo-prefill-") as directory:
            path = Path(directory) / "receipt.json"
            path.write_text(json.dumps({**receipt, "observed": rows}))
            done = subprocess.run([checker, "check-ergo-prefill-trace", path], capture_output=True, text=True,
                                  timeout=10)
        verdict = json.loads(done.stdout)
        if (done.returncode, verdict.get("reason")) != (exit_code, reason):
            raise ValueError(f"expected {reason}: {verdict}")
        return verdict

    good = run([observed], "ergo_prefill_trace_checked", 0)
    bad = {"wrongRank": [{**observed, "worldRank": 9}],
           "wrongRequest": [{**observed, "engineRequestId": "other"}],
           "duplicate": [observed, observed],
           "invertedClock": [{**observed, "beforeLoad": {**observed["beforeLoad"], "matchedNs": 26}}],
           "inflatedMaterializedHost": [{**observed, "firstPrepared": {
               **observed["firstPrepared"], "loadedHostTokens": 512}}]}
    rejected = {key: run(rows, "invalid_ergo_prefill_trace", 1)["status"] for key, rows in bad.items()}
    return {"expected": expected, "observed": observed, "leanVerdict": good, "rejectedMutations": rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--oci-evidence", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--checker", default=Path(".lake/build/bin/dyno-lean"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    evidence = json.loads(args.oci_evidence.read_bytes())
    evidence = evidence.get("oci", evidence)
    if (evidence["arm64Manifest"] != ARM64_MANIFEST or evidence["effectiveSource"] != RUNTIME_SOURCE
            or any(evidence["files"].get(path) != digest for path, digest in EXACT_FILES.items())):
        raise ValueError("the OCI readback does not match the released ARM64 sources")
    staged = stage(args.source, args.directory)
    trace = check_trace(args.checker.resolve(), exercise_staged_hooks(args.directory))
    validator, _ = validator_from_source((args.source / SWA_SOURCE).read_bytes())
    controls = qualify(validator, args.checker.resolve())
    args.output.write_text(json.dumps({"schemaVersion": 1, "kind": "ergo-sglang-prefill-trace-qualification",
                                      "scope": "Released ARM64 source readback and CPU hook fixture. No GPU serving.",
                                      "oci": evidence, "patchedFiles": staged, "cpuHook": trace,
                                      "windowSweeps": controls["sweeps"],
                                      "rejectedOverrides": controls["rejectedOverrides"]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
