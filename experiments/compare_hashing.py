"""Compare the public and keyed Dynamo hash paths at one pinned revision."""

from .paired_cpu import Experiment, PATCHES, main

SHAPES = ("text", "keyed", "eagle", "multimodal")
MATRIX = [(shape, tokens) for shape in SHAPES for tokens in (0, 16, 512, 2048)]


if __name__ == "__main__":
    main(Experiment(
        description=__doc__,
        default_patch=PATCHES / "skip-text-hash-scratch.patch",
        binary="request-hash",
        feature="hash-bench",
        artifact_kind="request-hash-layout",
        checker_command="check-hashes",
        unit="tokens",
        matrix=MATRIX,
    ))
