"""Check the idle-reset patch against the sealed Rubin serving image in place."""

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


IMAGE_SHA = "129e810e29106f3466ccbaab3f5820f7f43d1e36303ed56a5813a0cfa5042caf"
IMAGE_BYTES = 14643625984
PATCH_SHA = "b4cd760d51ed22659761c274b1b8d6a9736d6a52d021bd263d7b3df2352ab31c"
LIB = "usr/local/lib/python3.12/dist-packages"
SCHEDULER = "vllm/v1/core/sched/scheduler.py"
ASYNC_SCHEDULER = "vllm/v1/core/sched/async_scheduler.py"
BLOCK_POOL = "vllm/v1/core/block_pool.py"


def source_from_image(image: Path, path: str) -> bytes:
    return subprocess.run(["unsquashfs", "-cat", str(image), f"{LIB}/{path}"],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, check=True).stdout


def methods(source: bytes, name: str) -> dict:
    definition, = [item for item in ast.parse(source).body if isinstance(item, ast.ClassDef) and item.name == name]
    return {item.name: item for item in definition.body if isinstance(item, ast.FunctionDef)}


def calls(node: ast.AST, function: str) -> list:
    return [item for item in ast.walk(node) if isinstance(item, ast.Call) and ast.unparse(item.func) == function]


def compare(image: Path, patch: Path, image_check: Path, stage: Path | None) -> dict:
    if image.name != f"{IMAGE_SHA}.sqsh" or image.stat().st_size != IMAGE_BYTES:
        raise ValueError("Supply the image staged from the sealed Rubin crossover")
    image_check_bytes = image_check.read_bytes()
    if image_check_bytes != f"{image}: OK\n".encode():
        raise ValueError("The existing Rubin job must have verified this exact image path")
    patch_bytes = patch.read_bytes()
    if sha256(patch_bytes).hexdigest() != PATCH_SHA:
        raise ValueError("The patch differs from the CPU-qualified candidate")
    scheduler = source_from_image(image, SCHEDULER)
    async_scheduler = source_from_image(image, ASYNC_SCHEDULER)
    block_pool = source_from_image(image, BLOCK_POOL)
    stock_methods = methods(scheduler, "Scheduler")
    reset = stock_methods["reset_prefix_cache"]
    normal_step = stock_methods["update_from_output"]
    block_reset = methods(block_pool, "BlockPool")["reset_prefix_cache"]
    checks = {
        "stockResetChangesLocalCache": len(calls(reset, "self.kv_cache_manager.reset_prefix_cache")) == 1,
        "stockResetCallsConnectorSeparately": len(calls(reset, "self.reset_connector_cache")) == 1,
        "stockResetLeavesPublicationToSchedulerStep": not calls(reset, "self.kv_event_publisher.publish"),
        "schedulerStepDrainsLocalQueue": len(calls(normal_step, "self.kv_cache_manager.take_events")) == 1,
        "schedulerStepPublishesBatch": len(calls(normal_step, "self.kv_event_publisher.publish")) == 1,
        "blockPoolEmitsClear": any(calls(call, "AllBlocksCleared") for call in calls(block_reset, "self.kv_event_queue.append")),
        "asyncSchedulerInheritsReset": "reset_prefix_cache" not in methods(async_scheduler, "AsyncScheduler"),
    }
    if not all(checks.values()):
        raise ValueError("Stock reset contract differs from the candidate's assumptions")

    with TemporaryDirectory(prefix="dyno-rubin-reset-port-") as directory:
        local = Path(directory) / SCHEDULER
        local.parent.mkdir(parents=True)
        local.write_bytes(scheduler)
        subprocess.run(["git", "apply", "--whitespace=error", "-"], input=patch_bytes, cwd=directory,
                       capture_output=True, check=True, timeout=15)
        candidate = local.read_bytes()
    compile(candidate, SCHEDULER, "exec")
    candidate_methods = methods(candidate, "Scheduler")
    patched_reset = candidate_methods["reset_prefix_cache"]
    guard, = [node for node in patched_reset.body if isinstance(node, ast.If)
              and calls(node, "self.kv_event_publisher.publish")]
    guard_position = patched_reset.body.index(guard)
    checks.update({
        "onlyExpectedMethodChanges": stock_methods.keys() == candidate_methods.keys()
            and all(ast.dump(stock_methods[name]) == ast.dump(candidate_methods[name])
                    for name in stock_methods if name != "reset_prefix_cache"),
        "candidateFlushesOnlyAfterSuccessfulLocalReset": ast.unparse(guard.test) == "reset_successful"
            and guard_position > 0
            and len(calls(patched_reset.body[guard_position - 1], "self.kv_cache_manager.reset_prefix_cache")) == 1
            and len(calls(guard, "self.kv_cache_manager.take_events")) == 1
            and len(calls(guard, "KVEventBatch")) == 1,
        "candidateLeavesOriginalResetLogic": [ast.dump(node) for node in patched_reset.body if node is not guard]
            == [ast.dump(node) for node in reset.body],
    })
    if not all(checks.values()):
        raise ValueError("The patched scheduler changed reset behavior outside publication")
    receipt = {"schemaVersion": 1, "kind": "rubin-vllm-idle-reset-source-port", "status": "passed",
               "imageSha256": IMAGE_SHA, "imageBytes": IMAGE_BYTES, "patchSha256": PATCH_SHA,
               "imageCheckSha256": sha256(image_check_bytes).hexdigest(),
               "stockSchedulerSha256": sha256(scheduler).hexdigest(),
               "candidateSchedulerSha256": sha256(candidate).hexdigest(), "checks": checks}
    if stage is not None:
        files = {"scheduler-stock.py": scheduler, "scheduler-candidate.py": candidate}
        manifest = "".join(f"{sha256(content).hexdigest()}  {name}\n" for name, content in files.items()).encode()
        files["sources.sha256"] = manifest
        if stage.exists():
            if any((stage / name).read_bytes() != content for name, content in files.items()):
                raise ValueError("The existing stage differs from the verified sources")
        else:
            with TemporaryDirectory(dir=stage.parent, prefix=".rubin-reset-stage-") as temporary:
                prepared = Path(temporary) / "verified"
                prepared.mkdir()
                for name, content in files.items():
                    (prepared / name).write_bytes(content)
                prepared.rename(stage)
        receipt.update(stage=str(stage), stagedManifestSha256=sha256(manifest).hexdigest())
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("patch", type=Path)
    parser.add_argument("--image-check", type=Path, required=True)
    parser.add_argument("--stage", type=Path, help="new private directory on the cluster for the two read-only mounts")
    args = parser.parse_args()
    try:
        os.umask(0o077)
        result = compare(args.image, args.patch, args.image_check, args.stage)
    except (OSError, ValueError, LookupError, SyntaxError, subprocess.SubprocessError) as error:
        print(json.dumps({"kind": "rubin-vllm-idle-reset-source-port", "status": "failed",
                          "errorType": type(error).__name__}))
        raise SystemExit(1) from None
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
