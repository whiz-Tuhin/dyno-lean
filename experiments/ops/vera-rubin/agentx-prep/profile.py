"""Validate or run the pinned full-corpus AgentX client for one Rubin arm."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
HARNESS = "1.0.14"
LOADER = "semianalysis_cc_traces_weka_062126"
REPO = "semianalysisai/cc-traces-weka-062126"
CANONICAL = {
    "scenario": "agentx", "duration": 3600, "concurrency": 16, "seed": 42, "entries": 393,
    "loader": LOADER, "timing": "agentic_replay", "trajectory_start": [0.25, 0.75],
    "warmup_per_lane": 10, "warmup_grace": 1800, "idle_caps": [10, 300], "cache_bust": "first_turn_prefix",
    "server_token_counts": True, "ignore_eos": True, "streaming": True, "unsafe_override": False,
    "input_filters": {}, "max_context_filter": None, "ignore_trace_delays": False, "inter_turn_delay_cap": None,
    "failure_threshold": 0.1, "think_time_only": False,
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def configure_cache(root: Path, writable_cache: Path) -> dict:
    lock = read_json(ROOT / "weka.lock.json")
    if lock.get("repo") != REPO or lock.get("loader") != LOADER or lock.get("traces") != CANONICAL["entries"]:
        raise ValueError("unexpected public Weka input lock")
    for item in [*lock["files"], *lock["prepared_files"]]:
        if Path(item["path"]).is_absolute() or ".." in Path(item["path"]).parts:
            raise ValueError("bad Weka input path")
        path = root / item["path"]
        if digest(path) != item["sha256"]:
            raise ValueError(f"the Weka cache file differs from the pin: {path}")
    for item in lock["prepared_files"]:
        source = root / item["path"]
        link = writable_cache / source.relative_to(root / "datasets")
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() and link.resolve() == source.resolve():
            continue
        link.symlink_to(source.resolve())
    os.environ.update(HF_HOME=str(root), HF_HUB_CACHE=str(root / "hub"), HF_HUB_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", HF_DATASETS_CACHE=str(writable_cache))
    return lock


def check_model(root: Path) -> dict:
    lock = read_json(ROOT / "checkpoint.lock.json")
    for name, expected in lock["files"].items():
        if digest(root / name) != expected:
            raise ValueError(f"checkpoint fingerprint differs from the pin: {name}")
    return lock["files"]


def profile_args(url: str, tokenizer: str, output: Path) -> list[str]:
    return [
        "profile", "--scenario", "agentx", "--url", url, "--endpoint", "/v1/chat/completions",
        "--model", MODEL, "--tokenizer", tokenizer, "--tokenizer-trust-remote-code",
        "--concurrency", "16", "--public-dataset", LOADER, "--random-seed", "42",
        "--benchmark-duration", "3600", "--output-artifact-dir", str(output), "--ui", "none",
    ]


def static_check(arguments: list[str], *, trace_tokenizer: str | None) -> dict:
    from agentx_cli import main
    from aiperf.cli_runner import _make_benchmark_run
    from aiperf.common.scenario import apply_scenario

    observed = []

    def resolve(plan):
        config, = plan.configs
        run = _make_benchmark_run(config, random_seed=plan.random_seed, benchmark_id="rubin-agentx-static-check")
        outcome = apply_scenario(run)
        effective = run.cfg.model_dump(mode="json")
        dataset, = effective["datasets"]
        phase, = effective["phases"]
        endpoint = effective["endpoint"]
        settings = {
            "scenario": effective["scenario"], "duration": phase["duration"],
            "concurrency": phase["concurrency"], "seed": run.random_seed, "entries": dataset["entries"],
            "loader": dataset["dataset"], "timing": phase["timing_mode"],
            "trajectory_start": [phase["trajectory_start_min_ratio"], phase["trajectory_start_max_ratio"]],
            "warmup_per_lane": phase["warmup_requests_per_lane"], "warmup_grace": phase["agentic_warmup_grace_period"],
            "idle_caps": [phase["system_idle_gap_cap_seconds"], dataset["trace_idle_gap_cap_seconds"]],
            "cache_bust": dataset["cache_bust"]["target"], "server_token_counts": endpoint["use_server_token_count"],
            "ignore_eos": endpoint["extra"]["ignore_eos"], "streaming": endpoint["streaming"],
            "unsafe_override": effective["unsafe_override"], "input_filters": dataset["filters"],
            "max_context_filter": dataset["max_context_length"], "ignore_trace_delays": dataset["ignore_trace_delays"],
            "inter_turn_delay_cap": dataset["inter_turn_delay_cap_seconds"],
            "failure_threshold": phase["failed_request_threshold"], "think_time_only": dataset["use_think_time_only"],
        }
        if not outcome.submission_valid or settings != CANONICAL:
            raise ValueError(f"the effective AgentX client configuration changed: {settings}")
        receipt = {"effective": settings, "applied_locks": outcome.applied_locks}
        if trace_tokenizer is not None:
            from aiperf.common.tokenizer import Tokenizer
            from aiperf.dataset.composer.public import PublicDatasetComposer
            from aiperf.plugin import plugins
            from aiperf.plugin.enums import PluginType

            preset = run.cfg.get_default_dataset().dataset
            loader_class = plugins.get_class(PluginType.PUBLIC_DATASET_LOADER, preset)
            tokenizer = Tokenizer.from_pretrained(trace_tokenizer, trust_remote_code=True, resolve_alias=False)
            composer = PublicDatasetComposer(run=run, tokenizer=tokenizer)
            loader = loader_class(run=run, tokenizer=tokenizer, **composer._build_loader_kwargs(preset, loader_class))
            traces = asyncio.run(loader.load_dataset())
            if len(traces) != CANONICAL["entries"] or any(len(group) != 1 for group in traces.values()):
                raise ValueError("AgentX did not accept the full pinned Weka corpus")
            receipt.update(agentx_loader=loader_class.__name__, agentx_traces=len(traces))
        observed.append(receipt)

    with patch("aiperf.cli_runner.run_benchmark", side_effect=resolve):
        try:
            main(arguments)
        except SystemExit as error:
            if error.code not in (0, None):
                raise
    if len(observed) != 1:
        raise ValueError("the official AgentX profile must resolve exactly once")
    return observed[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "run"))
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--tokenizer", default="/model")
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--hf-root", type=Path)
    parser.add_argument("--dataset-cache", type=Path)
    parser.add_argument("--parse-tokenizer", action="store_true")
    parser.add_argument("--validate-traces", action="store_true")
    args = parser.parse_args()
    if version("agentx-harness") != HARNESS:
        raise ValueError(f"expected official AgentX harness {HARNESS}")
    if bool(args.hf_root) != bool(args.dataset_cache) or (args.mode == "run" or args.validate_traces) and not args.hf_root:
        parser.error("supply both --hf-root and --dataset-cache when checking data or running")
    if any(key.startswith("AIPERF_") for key in os.environ):
        parser.error("run with a clean AIPERF environment so overrides cannot change the paired workload")
    lock = configure_cache(args.hf_root.resolve(), args.dataset_cache.resolve()) if args.hf_root else None
    model_lock = check_model(Path(args.tokenizer)) if args.parse_tokenizer or args.validate_traces or args.mode == "run" else None
    command = profile_args(args.url, args.tokenizer, args.artifacts)
    status = {"kind": "rubin-agentx-offline-preflight", "binary": HARNESS,
              **static_check(command, trace_tokenizer=args.tokenizer if args.validate_traces else None)}
    if lock is not None and not args.validate_traces:
        from datasets import load_dataset

        dataset = load_dataset(REPO, split="train", trust_remote_code=False, streaming=False)
        if len(dataset) != lock["traces"]:
            raise ValueError(f"the offline public loader opened {len(dataset)} rows")
        status["rows"] = len(dataset)
    if lock is not None:
        status.update(dataset_revision=lock["revision"], dataset_version=version("datasets"))
    if model_lock is not None:
        status["checkpoint_sha256"] = model_lock
    if args.parse_tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=True)
        status["tokenizer_class"] = type(tokenizer).__name__
        status["tokenizer_probe_ids"] = tokenizer.encode("A fixed request", add_special_tokens=False)
    if args.mode == "validate":
        print(json.dumps(status, indent=2))
    else:
        from agentx_cli import main as agentx

        agentx(command)


if __name__ == "__main__":
    main()
