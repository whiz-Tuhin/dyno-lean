"""Seal the native Rubin fixture for the pinned GLM c640 pair witness."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil

from .stage_glm_peer_overlap import stage


ROOT = Path(__file__).resolve().parents[1]
RUNNER = (
    "experiments/check_glm_prefill_trace.py", "experiments/glm_nsys_prefill.py",
    "experiments/glm_nixl_native_drain.py", "experiments/glm_nixl_native_peer_overlap.py", "experiments/glm_nixl_consumer.py",
    "experiments/glm_nixl_native_pool_peer_overlap.py", "experiments/qualify_glm_nixl_descriptor_drain.py",
    "experiments/stage_glm_peer_overlap.py", "experiments/vllm_nixl_receive_probe.py",
    "dynosim/__init__.py", "dynosim/capture.py",
)


def prepare(mover, adapter, output):
    stage(mover, adapter, output / "overlay")
    for relative in RUNNER:
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
        compile(target.read_bytes(), relative, "exec")
    (output / "experiments/__init__.py").write_text("")
    shutil.copyfile(mover, output / "nixl.py")
    shutil.copy2(ROOT / "experiments/ops/glm-nixl-native-peer-overlap.sbatch", output / "launch.sbatch")
    manifest = output / "inputs.sha256"
    manifest.write_text("".join(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(output)}\n"
                                for path in sorted(output.rglob("*")) if path.is_file()))
    return sha256(manifest.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mover", "adapter", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.mover, args.adapter, args.output))


if __name__ == "__main__":
    main()
