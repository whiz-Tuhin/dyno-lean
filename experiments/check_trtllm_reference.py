"""Check a terminal TensorRT-LLM reference capture and its live token-ID support."""

import csv
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .ops.trtllm_smoke import reference


PYXIS_IMAGE = reference.IMAGE.replace("nvcr.io/", "nvcr.io#", 1)
EXPECTED_INPUTS = {
    "decode.yaml", "prefill.yaml", "launch.sbatch", "serve.py", "reference.py", "reference-cases.json",
    "runner/dynosim/__init__.py", "runner/dynosim/capture.py",
    "runner/experiments/live_http_ab.py", "runner/experiments/live_transfer_worker.py",
}


def checked_stage(captures: Path, staging: Path, source: Path) -> tuple[Path, dict, bytes]:
    manifest = (captures / "inputs.sha256").read_bytes()
    if (manifest != (staging / "inputs.sha256").read_bytes()
            or (captures / "image.txt").read_text().strip() != PYXIS_IMAGE):
        raise ValueError("the TensorRT-LLM image or input manifest differs from the sealed stage")
    names = set()
    for row in manifest.decode().splitlines():
        digest, name = row.split(maxsplit=1)
        path = (staging / name).resolve()
        if name in names or not path.is_relative_to(staging.resolve()) or sha256(path.read_bytes()) != digest:
            raise ValueError(f"invalid or changed TensorRT-LLM stage input {name!r}")
        names.add(name)
    if names != EXPECTED_INPUTS:
        raise ValueError("the TensorRT-LLM manifest does not cover the exact reference inputs")
    with (captures / "gpus.csv").open() as stream:
        gpus = list(csv.DictReader(stream, skipinitialspace=True))
    if len(gpus) != 4 or len({gpu["uuid"] for gpu in gpus if "GB300" in gpu["name"] and gpu["uuid"]}) != 4:
        raise ValueError("the TensorRT-LLM reference requires four unique GB300 GPUs on one tray")

    cases = reference.build_cases(source / "plan.json" if source.is_dir() else source)
    cases_path = staging / "reference-cases.json"
    if (cases_path.read_bytes() != json_bytes(cases)
            or {role: sha256((staging / f"{role}.yaml").read_bytes()) for role in reference.ROLE_CONFIGS}
            != reference.ROLE_CONFIGS):
        raise ValueError("the TensorRT-LLM stage changed the workload or worker configs")
    return cases_path, cases, manifest


def missing_native_ids(cases: dict, observations: bytes) -> bool:
    rows = [json.loads(line) for line in observations.splitlines()]
    expected = reference.expected_order(cases)
    if len(rows) != len(expected):
        return False
    for (repeat, case), row in zip(expected, rows, strict=True):
        # The stock reader reaches this error with both terminal markers and full usage only when no ID chunk arrived.
        no_ids = {f"incomplete stream: done=True, finish={reason}, output={case['outputTokens']}"
                  for reason in ("length", "stop")}
        if (row.get("caseId") != case["id"] or type(row.get("repeat")) is not int or row["repeat"] != repeat
                or row.get("promptSha256") != case["promptSha256"] or row.get("status") != "failed"
                or row.get("error") not in no_ids or "tokenIds" in row or "tokenSha256" in row):
            return False
    return True


def check_trtllm_reference(captures: Path, staging: Path, source: Path, output: Path, _checker: Path) -> dict:
    try:
        cases_path, cases, manifest = checked_stage(captures, staging, source)
        serve = captures / "serve"
        smoke_raw = (serve / "smoke.json").read_bytes()
        reference.validate_smoke(json.loads(smoke_raw))
        observations = (serve / reference.OBSERVATIONS).read_bytes()
        native = serve / reference.RECEIPT
        if not native.exists() and missing_native_ids(cases, observations):
            receipt = {"schemaVersion": 1, "kind": reference.REFERENCE_KIND, "verified": False,
                       "collection": "native_ids_absent", "observations": len(observations.splitlines()),
                       "sourcePlanSha256": reference.SOURCE_PLAN_SHA256, "casesSha256": sha256(cases_path.read_bytes()),
                       "smokeSha256": sha256(smoke_raw), "observationsSha256": sha256(observations),
                       "tensorrtLlmVersion": reference.ENGINE_VERSION, "containerImage": reference.IMAGE}
        else:
            receipt = reference.summarize(cases_path, serve)
            if native.read_bytes() != json_bytes(receipt):
                raise ValueError("the TensorRT-LLM reference receipt differs from the raw capture")
            receipt["collection"] = "checked"
    except (AttributeError, IndexError, TypeError) as error:
        raise ValueError("malformed TensorRT-LLM reference artifact") from error

    receipt.update(slurmJobId=captures.parent.name, stageManifestSha256=sha256(manifest))
    output.mkdir(parents=True)
    (output / "results.json").write_bytes(json_bytes(receipt))
    return receipt
