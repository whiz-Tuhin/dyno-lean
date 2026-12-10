"""Bind the native AgentX loader to the sealed Weka workload revision."""

from hashlib import file_digest
import json
import os
from pathlib import Path
import sys


WORKLOAD = {"dataset": "semianalysisai/cc-traces-weka-062126", "revision": "23f152f6f0f9399a85901b89a6458def0ef16729",
            "traceSha256": "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276",
            "traceBytes": 1847151435}
MARKER = "DYNO_LEAN_GLM_AGENTX_WORKLOAD "


def install(datasets, download, job):
    load_dataset = datasets.load_dataset

    def load(path, *args, **kwargs):
        if path != WORKLOAD["dataset"]:
            return load_dataset(path, *args, **kwargs)
        if kwargs.get("revision") not in (None, WORKLOAD["revision"]) or kwargs.get("data_files") is not None:
            raise ValueError("the AgentX corpus differs from the sealed revision")
        kwargs["revision"] = WORKLOAD["revision"]
        raw = Path(download(repo_id=path, repo_type="dataset", filename="traces.jsonl", revision=WORKLOAD["revision"]))
        with raw.open("rb") as stream:
            if raw.stat().st_size != WORKLOAD["traceBytes"] or file_digest(stream, "sha256").hexdigest() != WORKLOAD["traceSha256"]:
                raise ValueError("the AgentX corpus bytes differ from the sealed revision")
        result = load_dataset(path, *args, **kwargs)
        print(MARKER + json.dumps({"slurmJobId": job, **WORKLOAD}, sort_keys=True), file=sys.stderr, flush=True)
        return result

    datasets.load_dataset = load


def install_native():
    try:
        import datasets
    except ModuleNotFoundError as error:
        # The SRT wrapper has a separate interpreter from the packaged AgentX client.
        if error.name != "datasets":
            raise
        return
    from huggingface_hub import hf_hub_download

    install(datasets, hf_hub_download, os.environ["SLURM_JOB_ID"])


def verify_log(path, job, expected):
    with path.open(errors="replace") as stream:
        verify_markers(stream, job, expected)


def verify_markers(stream, job, expected):
    matches = 0
    for line in stream:
        if MARKER in line:
            row = json.JSONDecoder().raw_decode(line.split(MARKER, 1)[1])[0]
            if row != {"slurmJobId": job, **expected}:
                raise ValueError("the benchmark client logged a different AgentX workload or job")
            matches += 1
    if not matches:
        raise ValueError("the benchmark client did not verify its AgentX workload")
