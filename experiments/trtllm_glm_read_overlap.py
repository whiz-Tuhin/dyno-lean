"""Method added to the pinned KV pool adapter by the opt-in candidate overlay."""


def _read_with_peer_overlap(self, grant, dst, pair_witness=None):
    n = min(grant.n, dst.size)
    src, kind, slots = grant.src[:n], grant.kind[:n], grant.slot[:n]
    me = self.link.rank
    groups = []
    for rank in np.unique(src).tolist():
        for tier in (ON_GPU, ON_HOST):
            indices = np.flatnonzero((src == rank) & (kind == tier))
            if indices.size:
                groups.append((rank, tier, indices))
    info = {}
    if pair_witness is not None:
        info["pairWitness"] = pair_witness
    part = dict(gpu=[0, 0.0], host=[0, 0.0], self=[0, 0.0])
    paired = 0

    def account(rank, tier, size, elapsed):
        where = "self" if rank == me else ("gpu" if tier == ON_GPU else "host")
        part[where][0] += size
        part[where][1] += elapsed

    groups = iter(groups)
    current = next(groups, None)
    while current is not None:
        rank, tier, indices = current
        following = next(groups, None)
        if following is not None and rank != me and following[0] not in (me, rank):
            pair = (current, following)
            prepared = [(self._peer(peer, memory), dst[index], slots[index]) for peer, memory, index in pair]
            if completion := self.mover.read_peer_pair(self.gpu, prepared, info):
                for (peer, memory, _), (size, elapsed) in zip(pair, completion, strict=True):
                    account(peer, memory, size, elapsed)
                paired += 1
                current = next(groups, None)
                continue

        layout = self._peer(rank, tier)
        start = time.monotonic()
        if rank == me:
            size = self._copier().copy(self.gpu, dst[indices], layout, slots[indices])
        else:
            size = self.mover.move(READ, self.gpu, dst[indices], layout, slots[indices], info=info)
        account(rank, tier, size, time.monotonic() - start)
        current = following

    with self._lock:
        stats = self._stats
        stats.from_gpu_bytes += part["gpu"][0]
        stats.from_gpu_s += part["gpu"][1]
        stats.from_host_bytes += part["host"][0]
        stats.from_host_s += part["host"][1]
        stats.from_self_bytes += part["self"][0]
        stats.from_self_s += part["self"][1]
        stats.first_touch += info.get("first_touch", 0)
        stats.import_wait_s += info.get("import_wait_s", 0.0)
        stats.overlapped_peer_pairs += paired
    return sum(size for size, _ in part.values())
