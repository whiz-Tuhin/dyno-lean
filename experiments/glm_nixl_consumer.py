"""Measure when a GPU consumer finishes after native peer reads."""

import time

import torch


PREDECESSOR_CYCLES = 800_000_000
POLL_US = 200
REPEATS = 3
SERIAL = "serial"
OVERLAP = "overlap"


def consumer_cell(local, peers, peer_values, size, regions, read_pool, gated, check_bytes):
    stream = torch.cuda.Stream(device=local.device)
    buffer = local[:2 * size]
    chunk = size // regions
    inputs = (buffer[:size:chunk], buffer[size::chunk])
    sums = torch.empty(2, dtype=torch.int64, device=local.device)
    outputs = tuple(sums.unbind())

    def trial(mode, sources):
        buffer.zero_()
        torch.cuda.synchronize(local.device)
        origin, predecessor, consumer_before, consumer_done = (
            torch.cuda.Event(enable_timing=True) for _ in range(4)
        )
        host_start = time.perf_counter_ns()
        origin.record(stream)
        origin.synchronize()
        origin_bracket = time.perf_counter_ns() - host_start
        with torch.cuda.stream(stream):
            if gated:
                torch.cuda._sleep(PREDECESSOR_CYCLES)
            predecessor.record(stream)

        read_start = time.perf_counter_ns() - host_start
        elapsed, cpu, events = read_pool(mode, sources, size, POLL_US)
        read_return = time.perf_counter_ns() - host_start
        with torch.cuda.stream(stream):
            consumer_before.record(stream)
            for data, output in zip(inputs, outputs, strict=True):
                torch.sum(data, dim=0, dtype=torch.int64, out=output)
            consumer_done.record(stream)
            issue_done = time.perf_counter_ns() - host_start
        consumer_done.synchronize()
        predecessor_ns, consumer_before_ns, consumer_done_ns = (
            round(origin.elapsed_time(event) * 1_000_000) for event in
            (predecessor, consumer_before, consumer_done)
        )
        consumer_sums = sums.tolist()
        exact = check_bytes(local, sources, peer_values, size)
        if not exact or consumer_sums != [regions * peer_values[source.owner] for source in sources]:
            raise ValueError("the GPU consumer or full destination readback saw different bytes")
        return {
            "transfer": {"mode": mode, "elapsedNs": elapsed, "cpuNs": cpu, "exactBytes": exact, "events": events},
            "hostOriginBracketNs": origin_bracket, "hostReadStartNs": read_start,
            "hostReadReturnNs": read_return, "hostIssueDoneNs": issue_done,
            "predecessorNs": predecessor_ns, "consumerBeforeNs": consumer_before_ns,
            "consumerDoneNs": consumer_done_ns, "consumerSums": consumer_sums,
        }

    blocks = []
    for peer_order, first_mode in (((1, 2), SERIAL), ((2, 1), OVERLAP)):
        sources = [peers[index - 1] for index in peer_order]
        other_mode = OVERLAP if first_mode == SERIAL else SERIAL
        for mode in (first_mode, other_mode):
            trial(mode, sources)
        rounds = []
        for _ in range(REPEATS):
            rounds.append({"control": [trial(SERIAL, sources) for _ in range(2)],
                           "pairs": [[trial(mode, sources) for mode in order]
                                     for order in ((first_mode, other_mode), (other_mode, first_mode))]})
        blocks.append({"peerOrder": peer_order, "rounds": rounds})
    return {"bytesPerPeer": size, "gated": gated, "blocks": blocks}
