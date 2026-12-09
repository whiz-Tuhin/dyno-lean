"""Method added to the pinned NIXL mover by the opt-in candidate overlay."""


def read_peer_pair(self, local, groups, info=None):
    """Overlap at most two eligible descriptors. Return None to use normal serial reads."""
    if len(groups) != 2 or groups[0][0].owner == groups[1][0].owner:
        return None
    if info is not None and self._import_delay is not None:
        return None
    plans = []
    for remote, destinations, sources in groups:
        if remote.owner not in self.peers:
            return None
        local_addr, remote_addr, lengths = cut(
            *pieces(local, destinations, remote, sources), self.max_range
        )
        if not 0 < local_addr.size <= self.max_ranges:
            return None
        plans.append((remote, local_addr, remote_addr, lengths))
    spans = sorted((int(start), int(start) + int(size))
                   for _, local_addr, _, lengths in plans for start, size in zip(local_addr, lengths, strict=True))
    if any(end > next_start for (_, end), (next_start, _) in zip(spans, spans[1:])):
        return None

    binding = self._b
    pending = []
    completed = []
    first_touch = 0
    ranges = 0
    failed = None
    witness = info.get("pairWitness") if info is not None else None
    submitted_ns = []
    first_observation = None
    try:
        for remote, local_addr, remote_addr, lengths in plans:
            if info is not None and remote.kind == VRAM:
                first_touch += self._first_touch(remote, remote_addr, lengths)
            sizes = lengths.tolist()
            local_desc = binding.MemoryDescs(
                self._type(local.kind), list(zip(local_addr.tolist(), sizes, [int(local.device)] * len(sizes))))
            remote_desc = binding.MemoryDescs(
                self._type(remote.kind), list(zip(remote_addr.tolist(), sizes, [int(remote.device)] * len(sizes))))
            request = binding.TransferRequest(binding.TransferOp.READ, local_desc, remote_desc, remote.owner, None)
            start = time.perf_counter()
            handle = self.agent.submit_transfer_requests(request)
            pending.append((handle, int(lengths.sum()), start))
            if witness is not None:
                submitted_ns.append(time.monotonic_ns())
            ranges += len(sizes)
    except Exception as error:  # Drain work submitted before a descriptor or submission error.
        failed = repr(error)

    for index, (handle, size, start) in enumerate(pending):
        while True:
            try:
                state = handle.wait(0)
            except Exception as error:
                # An exception is no evidence that the transport stopped accessing the slots.
                failed = failed or repr(error)
            else:
                if (witness is not None and len(submitted_ns) == 2 and index == 0
                        and first_observation is None):
                    first_observation = (time.monotonic_ns(), state == binding.TransferState.IN_PROGRESS)
                if state != binding.TransferState.IN_PROGRESS:
                    break
            time.sleep(self.poll_s)
        if state != binding.TransferState.SUCCESS:
            failed = failed or f"transfer state {state}"
        completed.append((size, time.perf_counter() - start))

    if info is not None:
        info["first_touch"] = info.get("first_touch", 0) + first_touch
        self.stats["first_touch"] += first_touch
    self.stats["requests"] += len(pending)
    self.stats["ranges"] += ranges
    self.stats["reads"] += len(completed)
    self.stats["bytes_read"] += sum(size for size, _ in completed)
    self.stats["read_s"] += sum(elapsed for _, elapsed in completed)
    if failed:
        raise TransferFailed(f"{self.name}: paired KV read failed: {failed}")
    if first_observation is not None:
        observed_ns, in_progress = first_observation
        witness.append({"peers": [remote.owner for remote, *_ in plans], "submittedNs": submitted_ns,
                        "firstObservedNs": observed_ns, "firstStillInProgress": in_progress,
                        "bytes": [size for size, _ in completed]})
    return completed
