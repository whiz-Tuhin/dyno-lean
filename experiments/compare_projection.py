"""Compare slot-tracker projection allocation and CPU time at a pinned Dynamo revision."""

from .paired_cpu import Experiment, PATCHES, main

SHAPES = ("all-match", "sparse-match", "deep-narrowing", "interior-cutoffs", "miss", "empty")
MATRIX = [(shape, ranks) for shape in SHAPES for ranks in (8, 32, 128)]


if __name__ == "__main__":
    main(Experiment(
        description=__doc__,
        default_patch=PATCHES / "skip-terminal-projection-active-set.patch",
        binary="load-projection",
        feature="projection-bench",
        artifact_kind="slot-tracker-projections",
        checker_command="check-projections",
        unit="ranks",
        matrix=MATRIX,
    ))
