"""Patch one Python wheel member and verify both policies load from the same wheel pair."""

import argparse
import base64
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

MEMBER = "dynamo/common/configuration/groups/kv_router_args.py"
STOCK_PY = "20bc28b01e19bf9e21b47c9cc316ef8a9ebb3b4c2f1f62a116fbc577676a6c1d"
STATIC = {"policy": "experimental_short_prompt", "decode_busy_threshold": 0.25}
LOAD = {"policy": "prefill_load", "prefill_busy_threshold": 0.05, "decode_busy_threshold": 0.25}


def digest(path: Path) -> str:
    with path.open("rb") as f:
        import hashlib
        return hashlib.file_digest(f, "sha256").hexdigest()


def repackage(stock: Path, source: Path, dest: Path) -> None:
    changed = source.read_bytes()
    with ZipFile(stock) as original, ZipFile(dest, "x") as out:
        record, = [n for n in original.namelist() if n.endswith(".dist-info/RECORD")]
        if sha256(original.read(MEMBER)).hexdigest() != STOCK_PY:
            raise ValueError("unexpected original Python router configuration")
        rows = list(csv.reader(io.StringIO(original.read(record).decode())))
        target, = (row for row in rows if row[0] == MEMBER)
        target[1] = "sha256=" + base64.urlsafe_b64encode(sha256(changed).digest()).decode().rstrip("=")
        target[2] = str(len(changed))
        encoded = io.StringIO(newline="")
        csv.writer(encoded, lineterminator="\n").writerows(rows)
        for member in original.infolist():
            replacement = {MEMBER: changed, record: encoded.getvalue().encode()}
            out.writestr(member, replacement[member.filename] if member.filename in replacement else original.read(member))
    with ZipFile(stock) as original, ZipFile(dest) as actual:
        if (original.namelist() != actual.namelist() or actual.testzip() is not None
                or set(n for n in original.namelist() if original.read(n) != actual.read(n)) != {MEMBER, record}):
            raise ValueError("Python wheel differs outside the intended member and its RECORD")


def readback(overlay: Path, output: Path, packet: Path) -> None:
    import dynamo._core as core
    import dynamo.common.configuration.groups.kv_router_args as args_module
    from dynamo.frontend.frontend_args import FrontendArgGroup, FrontendConfig

    prefix = overlay.resolve()
    native, python = (Path(m.__file__).resolve() for m in (core, args_module))
    if not native.is_relative_to(prefix) or not python.is_relative_to(prefix):
        raise ValueError("frontend package and native bindings must import from the private wheel overlay")
    parser = argparse.ArgumentParser()
    FrontendArgGroup().add_arguments(parser)
    default = FrontendConfig.from_cli_args(parser.parse_args(["--router-mode", "kv"]))
    if default.conditional_disagg_enabled or default.conditional_disagg_policy != "isl_bounding":
        raise ValueError("experimental private overlay changed the default routing choice")
    records = {}
    for name, request in (("static", STATIC), ("load", LOAD)):
        argv = ["--router-mode", "kv", "--router-conditional-disagg", "--router-conditional-disagg-config", json.dumps(request)]
        config = FrontendConfig.from_cli_args(parser.parse_args(argv))
        config.validate()
        kwargs = config.kv_router_kwargs()
        if (kwargs["conditional_disagg_enabled"] is not True or kwargs["use_kv_events"] is not True
                or any(kwargs["conditional_disagg_" + k] != v for k, v in request.items())):
            raise ValueError(f"effective Python config differs for {name}")
        core.KvRouterConfig(**kwargs)
        records[name] = request
    runtime, = output.glob("ai_dynamo_runtime-*.whl")
    frontend, = output.glob("ai_dynamo-*.whl")
    with ZipFile(runtime) as wheel:
        if sha256(wheel.read("dynamo/_core.abi3.so")).hexdigest() != digest(native):
            raise ValueError("imported native library differs from the built wheel")
    if digest(native) == "b9e78ccd9e6879c408eb31c6f346671a496b88e4666cd55d9dfb97af40a1e38e" or digest(python) != digest(packet / "kv_router_args.py"):
        raise ValueError("expected distinct experimental native code and matched Python parser")
    design = json.loads((packet / "design.json").read_bytes())
    recipes = {"kind": "conditional-length-arm64-build-and-recipe", "slurmJobId": output.parent.name.removeprefix("build-"),
               "nativeCoreSha256": digest(native), "frontendWheelSha256": digest(frontend),
               "runtimeWheelSha256": digest(runtime), "policyReadbacks": records, "requestsSha256": design["artifacts"]["offers.json"],
               "leanWorkloadSha256": design["artifacts"]["lean-workload.json"], "sourcePatchSha256": design["patchSha256"],
               "modelConfigSha256": design["sourceModelConfigSha256"], "servingImageSha256": design["sourceRuntimeInputSha256"]["image"],
               "armOrder": ["static", "load", "load", "static"], "workerRoleBudgets": {"prefill": 512, "decode": 512},
               "defaultConditionalEnabled": False, "defaultPolicy": "isl_bounding", "newServingJobSubmitted": False}
    (output / "same-wheel-recipe.json").write_text(json.dumps(recipes, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    args = list(map(Path, sys.argv[2:]))
    if sys.argv[1] == "package":
        repackage(*args)
    elif sys.argv[1] == "readback":
        readback(*args)
    else:
        raise SystemExit("expected package or readback")
