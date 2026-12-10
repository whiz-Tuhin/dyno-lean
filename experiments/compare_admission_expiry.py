"""Compare the shared-root expiry shortcut with pinned Dynamo on one CPU."""

from .paired_cpu import Experiment, PATCHES, main


MATRIX = [("root", 128), ("root", 2048), ("root", 8192),
          ("buried", 8192), ("mixed", 8192), ("multiple", 8192), ("not_due", 8192)]


if __name__ == "__main__":
    main(Experiment(
        description=__doc__,
        default_patch=PATCHES / "pop-single-expired-shared-queue-root.patch",
        binary="admission-expiry",
        feature=None,
        artifact_kind="admission-expiry-observations",
        checker_command="check-admission-expiry",
        unit="backlog",
        matrix=MATRIX,
    ))
