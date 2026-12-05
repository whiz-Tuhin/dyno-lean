"""Compare Dynamo's temperature-enabled worker-picker scan."""

from .paired_cpu import Experiment, PATCHES, main

SHAPES = ("early", "middle", "late", "uniform")
MATRIX = [(shape, workers) for shape in SHAPES for workers in (8, 64, 256, 1024, 4096)]


if __name__ == "__main__":
    main(Experiment(
        description=__doc__,
        default_patch=PATCHES / "fuse-picker-normalization.patch",
        binary="worker-picker",
        feature="picker-bench",
        artifact_kind="worker-picker-sampling",
        checker_command="check-picker",
        unit="workers",
        matrix=MATRIX,
    ))
