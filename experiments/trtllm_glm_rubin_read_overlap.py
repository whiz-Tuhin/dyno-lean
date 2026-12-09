"""Opt-in paired reads for the pinned Rubin GLM pool adapter."""


def _read_with_peer_overlap(self, grant, dst):
    n = min(grant.n, dst.size)
    src, kind, slots = grant.src[:n], grant.kind[:n], grant.slot[:n]
    me = self.link.rank
    groups = []
    for rank in np.unique(src).tolist():
        for tier in (ON_GPU, ON_HOST):
            indices = np.flatnonzero((src == rank) & (kind == tier))
            if indices.size:
                groups.append((rank, tier, indices))

    total, paired = 0, 0
    groups = iter(groups)
    current = next(groups, None)
    while current is not None:
        rank, tier, indices = current
        following = next(groups, None)
        if following is not None and rank != me and following[0] not in (me, rank):
            prepared = [(self._peer(peer, memory), dst[index], slots[index]) for peer, memory, index in (current, following)]
            if completion := self.mover.read_peer_pair(self.gpu, prepared):
                total += sum(size for size, _ in completion)
                paired += 1
                current = next(groups, None)
                continue

        layout = self._peer(rank, tier)
        if rank == me:
            total += self._copier().copy(self.gpu, dst[indices], layout, slots[indices])
        else:
            total += self.mover.move(READ, self.gpu, dst[indices], layout, slots[indices])
        current = following

    if paired:
        with self._lock:
            self._stats.overlapped_peer_pairs += paired
    return total
