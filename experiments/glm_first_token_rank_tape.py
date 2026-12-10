"""Join the per-rank binary duration journals from the c640 stock trace."""

from hashlib import sha256
from struct import Struct


ROW = Struct("<QQQ")
CLOCK_ROW = Struct("<QQQQ")
WORLD = 32
LIMIT = 2_000_000


def join_rank_tapes(directory, files, targets, *, keep_partial=False, clock_rows=None):
    """Join same-ordinal durations, retaining absent ranks only for an optimistic bound."""
    if not targets or not set(files) <= set(range(WORLD)) or (not keep_partial and len(files) != WORLD):
        return {}, {}
    joined, hashes = {}, {}
    clock_rows = clock_rows or {}
    for rank, name in sorted(files.items()):
        path = directory / name
        if path.parent != directory or path.is_symlink() or not path.is_file():
            if keep_partial:
                continue
            return {}, {}
        digest = sha256()
        previous = 0
        row = CLOCK_ROW if rank in clock_rows else ROW
        with path.open('rb') as tape:
            while chunk := tape.read(row.size * 4096):
                digest.update(chunk)
                # A killed process can leave an incomplete last row. Its gather remains uncredited.
                complete = len(chunk) // row.size * row.size
                for fields in row.iter_unpack(chunk[:complete]):
                    ordinal, iteration, start_or_wait = fields[0], fields[1], fields[2]
                    if not previous < ordinal <= LIMIT:
                        raise ValueError(f'rank timing tape {name} has invalid or repeated gather order')
                    previous = ordinal
                    key = ordinal, iteration
                    if row is CLOCK_ROW and not 0 < start_or_wait <= fields[3]:
                        raise ValueError(f'rank timing tape {name} has a reversed or empty local interval')
                    if key in targets:
                        waits = joined.get(key)
                        if waits is None:
                            waits = joined[key] = [None] * WORLD
                        if row is CLOCK_ROW and clock_rows[rank]:
                            waits[rank] = (clock_rows[rank], start_or_wait, fields[3])
                        else:
                            waits[rank] = fields[3] - start_or_wait if row is CLOCK_ROW else start_or_wait
        hashes[name] = digest.hexdigest()
    return {key: waits for key, waits in joined.items() if keep_partial or None not in waits}, hashes
