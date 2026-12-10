"""Decode-leader journal for the stock DEP16 padding opportunity."""

import json
import os
from pathlib import Path
from time import monotonic_ns, time_ns
from zlib import crc32


BLOCK = 256
JOURNAL = "/logs/dyno-lean-dep16"
RECEIVE_SAMPLE_STRIDE = 16


def sample_receive_id(identifier):
    return crc32(str(identifier).encode()) % RECEIVE_SAMPLE_STRIDE == 0


def placement():
    return {"jobId": os.environ["SLURM_JOB_ID"], "host": os.uname().nodename,
            "bootId": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}


class Journal:
    def __init__(self):
        identity = placement()
        directory = Path(JOURNAL)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.output = (directory / f"{identity['host']}-{os.getpid()}-{monotonic_ns()}.jsonl").open("x")
        self.vote = None
        self.sequence = 0
        self.count = 0
        self.candidates = []
        diagnostic_host = "_".join((os.getenv("SLURMD_NODENAME") or identity["host"]).split())
        self.write({"event": "start", **identity, "pid": os.getpid(), "rank": 0, "world": 16,
                    "diagnosticHost": diagnostic_host})

    def write(self, row):
        self.output.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.output.flush()

    def begin(self, iteration, votes):
        if self.vote is not None:
            raise ValueError("DEP16 observer saw a new vote before the previous iteration ended")
        if self.count == 0:
            self.start = time_ns()
            self.start_tick = monotonic_ns()
        eligible = votes[0] == -1 and (votes == -1).all()
        self.vote = (iteration, votes.tolist() if eligible else None, monotonic_ns() if eligible else None)
        self.forward = None

    def finish(self, iteration):
        if self.vote is None:
            return
        voted_iteration, votes, vote_ns = self.vote
        if voted_iteration != iteration:
            raise ValueError("DEP16 observer saw an iteration change before the vote was finalized")
        self.vote = None
        if votes is not None:
            self.candidates.append({"index": self.count, "votes": votes, "hostForwardNs": self.forward,
                                    "voteNs": vote_ns, "iterationEndNs": monotonic_ns()})
        self.count += 1
        if self.count == BLOCK:
            end_tick = monotonic_ns()
            self.write({"event": "block", "sequence": self.sequence, "votes": self.count,
                        "startUnixNs": self.start, "endUnixNs": time_ns(),
                        "startMonoNs": self.start_tick, "endMonoNs": end_tick,
                        "elapsedNs": end_tick - self.start_tick, "candidates": self.candidates})
            self.sequence += 1
            self.count = 0
            self.candidates = []


def vote(executor, votes):
    if executor.dist.tp_rank == 0:
        if not hasattr(executor, "_dyno_dep16_journal"):
            executor._dyno_dep16_journal = Journal()
        executor._dyno_dep16_journal.begin(executor.iter_counter, votes)


def capture_fence(coordinator, request, diagnostics):
    if (diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED and coordinator._dist.tp_rank == 0
            and sample_receive_id(request.py_request_id)):
        return diagnostics.capture_timestamp()
    return None


def fence_result(coordinator, request, diagnostics, start, fence_present, ready):
    if start is not None:
        diagnostics.emit_request_event("dyno_dep16_receive_fence", request, side="gen", dist=coordinator._dist,
                                       timestamp=diagnostics.capture_timestamp(), query_before_ns=start[0],
                                       fence_present=fence_present, ready=ready)


def forward_begin(executor, batch, diagnostics):
    journal = getattr(executor, "_dyno_dep16_journal", None)
    if journal is not None and journal.vote is not None and journal.vote[1] is not None:
        journal.forward_started = monotonic_ns()
    if not diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED or executor.dist.tp_rank != 0:
        return
    coordinator = executor.__dict__.get("_disagg_coordinator")
    pending = getattr(coordinator, "_unpublished_gen_receives", {})
    sampled = [request for identifier, (request, _) in pending.items() if sample_receive_id(identifier)]
    if sampled:
        real_rows = sum(not request.is_attention_dp_dummy for request in batch.all_requests())
        if real_rows:
            executor._dyno_dep16_fence_forward = (diagnostics.capture_timestamp(), real_rows, sampled)


def forward_end(executor, completed, diagnostics):
    journal = getattr(executor, "_dyno_dep16_journal", None)
    if completed and journal is not None and journal.vote is not None and journal.vote[1] is not None:
        journal.forward = monotonic_ns() - journal.forward_started
    sample = executor.__dict__.pop("_dyno_dep16_fence_forward", None)
    if completed and sample is not None:
        start, real_rows, requests = sample
        end = diagnostics.capture_timestamp()
        for request in requests:
            diagnostics.emit_request_event("dyno_dep16_pending_during_forward", request, side="gen",
                                           dist=executor.dist, timestamp=end, forward_begin_ns=start[0],
                                           iteration=executor.iter_counter, real_rows=real_rows)


def iteration_end(executor):
    journal = getattr(executor, "_dyno_dep16_journal", None)
    if journal is not None:
        journal.finish(executor.iter_counter)
