"""Record diagnostic vLLM scheduling and KVCR promotions for the seeded synthetic workload."""

import hashlib
import json
import os
import sys
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path

from .kvcr_loaded_restore import inputs
from .kvcr_output_isolation import COHORTS

SCHEDULER = "vllm.v1.core.sched.scheduler"
MANAGER = "vllm.v1.kv_offload.tiering.manager"
MAX_TRACE_BYTES = 16 * 1024 * 1024


class Trace:
    def __init__(self, directory, *, group_admission=False):
        self.directory = Path(directory)
        self.sources = {}
        self.offers = {tuple(tokens): ordinal for ordinal, tokens in enumerate(inputs()[3])}
        self.requests = {}
        self.stream = None
        self.size = 0
        self.truncated = False
        self.cohorts = {offer: cohort for cohort in COHORTS for offer in cohort} if group_admission else {}
        self.pending = {}

    def ordinal(self, request):
        tokens = request.prompt_token_ids
        return self.offers.get(tuple(tokens)) if tokens is not None else None

    def bind(self, request, ordinal):
        if ordinal is None:
            return
        if self.stream is None:
            self.stream = (self.directory / f"trace-{os.getpid()}.jsonl").open("x", buffering=1, encoding="ascii")
            self.record("header", schemaVersion=1, sources=self.sources, groupedAdmission=bool(self.cohorts))
        self.requests[request.request_id] = ordinal
        self.record("offer", ordinal=ordinal)

    def record(self, event, **fields):
        if self.truncated:
            return
        line = json.dumps({"event": event, **fields}, separators=(",", ":")) + "\n"
        if self.size + len(line) > MAX_TRACE_BYTES:
            self.truncated = True
            self.stream.write('{"event":"truncated"}\n')
            return
        self.stream.write(line)
        self.size += len(line)

    def observe_scheduler(self, cls):
        add_request = cls.add_request
        schedule = cls.schedule

        def add(scheduler, request):
            ordinal = self.ordinal(request)
            cohort = self.cohorts.get(ordinal)
            if cohort is None:
                self.bind(request, ordinal)
                return add_request(scheduler, request)
            if ordinal in self.pending:
                raise ValueError("Duplicate pending offer in the KVCR diagnostic cohort")
            self.pending[ordinal] = request
            # Admit both members in a fixed order, then record the batches vLLM actually chose.
            if all(offer in self.pending for offer in cohort):
                for offer in cohort:
                    member = self.pending.pop(offer)
                    self.bind(member, offer)
                    add_request(scheduler, member)

        def step(scheduler, *args, **kwargs):
            output = schedule(scheduler, *args, **kwargs)
            if self.requests and output.num_scheduled_tokens:
                batch = [[self.requests.get(request_id), tokens]
                         for request_id, tokens in output.num_scheduled_tokens.items()]
                if any(ordinal is not None for ordinal, _ in batch):
                    self.record("batch", scheduled=batch)
            return output

        cls.add_request = add
        cls.schedule = step

    def observe_manager(self, cls):
        initiate = cls._initiate_promotion
        register = cls._register_job
        complete = cls._complete_promotion
        prepare_load = cls.prepare_load

        def reserve(manager, tier_idx, key, req_context):
            result = initiate(manager, tier_idx, key, req_context)
            ordinal = self.requests.get(req_context.req_id)
            if not result and ordinal is not None:
                self.record("allocation-failure", ordinal=ordinal, key=key.hex())
            return result

        def submit(manager, transfer_job, tier_idx):
            result = register(manager, transfer_job, tier_idx)
            if transfer_job.is_promotion and (ordinal := self.requests.get(transfer_job.req_context.req_id)) is not None:
                self.record("promotion", ordinal=ordinal, job=transfer_job.job_id,
                            keys=[key.hex() for key in transfer_job.keys])
            return result

        def finish(manager, job_metadata, completed_job):
            result = complete(manager, job_metadata, completed_job)
            job = job_metadata.transfer_job
            if (ordinal := self.requests.get(job.req_context.req_id)) is not None:
                successful = job.keys if completed_job.success else completed_job.successful_keys or ()
                self.record("promotion-completion", ordinal=ordinal, job=job.job_id,
                            keys=[key.hex() for key in successful])
            return result

        def load(manager, keys, req_context):
            result = prepare_load(manager, keys, req_context)
            if (ordinal := self.requests.get(req_context.req_id)) is not None:
                self.record("prepare-load", ordinal=ordinal, keys=[key.hex() for key in keys])
            return result

        cls._initiate_promotion = reserve
        cls._register_job = submit
        cls._complete_promotion = finish
        cls.prepare_load = load


class TraceLoader(SourceFileLoader):
    def __init__(self, name, path, trace):
        super().__init__(name, path)
        self.trace = trace

    def exec_module(self, module):
        super().exec_module(module)
        self.trace.sources[self.name] = hashlib.sha256(Path(self.path).read_bytes()).hexdigest()
        if self.name == SCHEDULER:
            self.trace.observe_scheduler(module.Scheduler)
        else:
            self.trace.observe_manager(module.TieringOffloadingManager)


class TraceFinder(MetaPathFinder):
    def __init__(self, trace):
        self.trace = trace

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (SCHEDULER, MANAGER):
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(spec.loader, SourceFileLoader) or not spec.origin:
            raise ImportError(f"Expected installed source for {fullname}")
        spec.loader = TraceLoader(fullname, spec.origin, self.trace)
        return spec


def install(directory):
    grouped = os.environ.get("DYNO_LEAN_KVCR_GROUP_ADMISSION") == "1"
    sys.meta_path.insert(0, TraceFinder(Trace(directory, group_admission=grouped)))
