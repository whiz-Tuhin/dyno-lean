"""Compare the real Dynamo KV transfer constructor at one pinned revision."""

from .paired_cpu import Experiment, PATCHES, main

SHAPES = ("roots", "roots-first", "mixed", "continuations")
MATRIX = [("roots", 1)] + [(shape, count) for shape in SHAPES for count in (8, 64, 256)]


if __name__ == "__main__":
    main(Experiment(
        description=__doc__,
        default_patch=PATCHES / "stream-kv-transfer-roots.patch",
        binary="transfer-summary",
        feature="transfer-bench",
        artifact_kind="kv-transfer-source-choices",
        checker_command="check-transfer",
        unit="sources",
        matrix=MATRIX,
    ))
