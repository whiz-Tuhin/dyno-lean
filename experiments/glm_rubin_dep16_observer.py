"""Decode-leader journal for the stock DEP16 padding opportunity."""

import json
import os
from pathlib import Path
from time import monotonic_ns, time_ns


BLOCK = 256
JOURNAL = "/logs/dyno-lean-dep16"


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
        self.write({"event": "start", **identity, "pid": os.getpid(), "rank": 0, "world": 16})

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
        self.vote = (iteration, votes.tolist() if eligible else None)
        self.forward = None

    def finish(self, iteration):
        if self.vote is None:
            return
        voted_iteration, votes = self.vote
        if voted_iteration != iteration:
            raise ValueError("DEP16 observer saw an iteration change before the vote was finalized")
        self.vote = None
        if votes is not None:
            self.candidates.append({"index": self.count, "votes": votes, "hostForwardNs": self.forward})
        self.count += 1
        if self.count == BLOCK:
            self.write({"event": "block", "sequence": self.sequence, "votes": self.count,
                        "startUnixNs": self.start, "endUnixNs": time_ns(),
                        "elapsedNs": monotonic_ns() - self.start_tick, "candidates": self.candidates})
            self.sequence += 1
            self.count = 0
            self.candidates = []


def vote(executor, votes):
    if executor.dist.tp_rank == 0:
        if not hasattr(executor, "_dyno_dep16_journal"):
            executor._dyno_dep16_journal = Journal()
        executor._dyno_dep16_journal.begin(executor.iter_counter, votes)


def forward_begin(executor):
    journal = getattr(executor, "_dyno_dep16_journal", None)
    if journal is not None and journal.vote is not None and journal.vote[1] is not None:
        journal.forward_started = monotonic_ns()


def forward_end(executor, completed):
    journal = getattr(executor, "_dyno_dep16_journal", None)
    if completed and journal is not None and journal.vote is not None and journal.vote[1] is not None:
        journal.forward = monotonic_ns() - journal.forward_started


def iteration_end(executor):
    journal = getattr(executor, "_dyno_dep16_journal", None)
    if journal is not None:
        journal.finish(executor.iter_counter)
