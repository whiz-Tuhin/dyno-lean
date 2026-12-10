"""Join the per-rank binary duration journals from the c640 stock trace."""

from hashlib import sha256
from struct import Struct


ROW = Struct("<QQQ")
WORLD = 32
LIMIT = 2_000_000


def join_rank_tapes(directory, files, targets, *, keep_partial=False):
    """Join same-ordinal durations, retaining absent ranks only for an optimistic bound."""
    if not targets or not set(files) <= set(range(WORLD)) or (not keep_partial and len(files) != WORLD):
        return {}, {}
    joined, hashes = {}, {}
    for rank, name in sorted(files.items()):
        path = directory / name
        if path.parent != directory or path.is_symlink() or not path.is_file():
            if keep_partial:
                continue
            return {}, {}
        digest = sha256()
        previous = 0
        with path.open('rb') as tape:
            while chunk := tape.read(ROW.size * 4096):
                digest.update(chunk)
                # A killed process can leave an incomplete last row. Its gather remains uncredited.
                complete = len(chunk) // ROW.size * ROW.size
                for ordinal, iteration, wait in ROW.iter_unpack(chunk[:complete]):
                    if not previous < ordinal <= LIMIT:
                        raise ValueError(f'rank timing tape {name} has invalid or repeated gather order')
                    previous = ordinal
                    key = ordinal, iteration
                    if key in targets:
                        waits = joined.get(key)
                        if waits is None:
                            waits = joined[key] = [None] * WORLD
                        waits[rank] = wait
        hashes[name] = digest.hexdigest()
    return {key: waits for key, waits in joined.items() if keep_partial or None not in waits}, hashes
