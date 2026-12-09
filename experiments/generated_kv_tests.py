"""Replay Lean-generated KV read faults in the pinned pool and mover with CPU transport stand-ins."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import count
import json
from pathlib import Path
import subprocess
import tempfile
from threading import Lock
from types import SimpleNamespace as NS
from unittest.mock import patch

from dynosim.capture import json_bytes, sha256
from .generated_tests import DEFAULT_LEAN, run_process
from .qualify_glm_nixl_descriptor_drain import RUBIN_SOURCE_REVISION, native_method, pinned_sources
from .qualify_glm_peer_overlap import mover_module
from .vllm_nixl_receive_probe import patch_source


FAULTS = ("local-descriptor", "remote-descriptor", "request", "submit", "terminal-failure", "poll-interruption")
FAULT_GROUPS = {"drain": ("none", *FAULTS[:-1]), "poll-interruption": (FAULTS[-1],), "all": ("none", *FAULTS)}
SLOT_BYTES, SLOT_STRIDE, REMOTE_BASE = 4, 8, 64
MAX_HANDLE_POLLS = 8
POLL = "                state = st.wait(0)\n"
DRAIN_POLL_INTERRUPTION = (
    "                try:\n"
    "                    state = st.wait(0)\n"
    "                except Exception as error:\n"
    "                    # A poll exception gives no evidence that this handle is terminal.\n"
    "                    failed = failed or repr(error)\n"
    "                    time.sleep(self.poll_s)\n"
    "                    continue\n"
)


def validate_plan(plan):
    if not isinstance(plan, dict) or not isinstance(plan.get("pendingPolls"), list) or not isinstance(plan.get("fault"), dict):
        raise ValueError("invalid generated KV read replay plan")
    polls, fault = plan["pendingPolls"], plan["fault"]
    stage, transfer = fault["stage"], fault.get("transfer")
    known_fault = stage in FAULTS and type(transfer) is int and 1 <= transfer <= len(polls)
    if (type(plan["schemaVersion"]) is not int or plan["schemaVersion"] != 1 or plan["kind"] != "kv-read-drain-test"
            or not isinstance(plan["caseId"], str) or not plan["caseId"] or not 1 <= len(polls) <= 4
            or any(type(value) is not int or value not in (0, 1) for value in polls)
            or any(type(plan[key]) is not int or plan[key] <= 0 for key in ("leaseId", "requestId"))
            or plan["leaseId"] == plan["requestId"]
            or not (known_fault or (stage == "none" and transfer is None))):
        raise ValueError("invalid generated KV read replay plan")


def generated_plans(lean, max_transfers, fault_group):
    result = run_process([lean, "generate-kv-read-tests", max_transfers])
    if result.returncode:
        raise ValueError(f"Lean could not generate KV read plans: {result.stdout or result.stderr}")
    return [plan for line in result.stdout.splitlines() if (plan := json.loads(line))["fault"]["stage"]
            in FAULT_GROUPS[fault_group]]


class PollLimitExceeded(BaseException):
    """Abort an exhausted fixture even if the tested mover retries ordinary exceptions."""


class CpuTransport:
    def __init__(self, plan, module):
        self.plan = plan
        self.vram = module.VRAM
        self.events = []
        self.injected_faults = []
        self.poll_limit_error = None
        self.next_request = 1
        self.data = bytearray(2 * REMOTE_BASE)
        for index, _ in enumerate(plan["pendingPolls"]):
            address = REMOTE_BASE + index * SLOT_STRIDE
            self.data[address:address + SLOT_BYTES] = bytes([index + 1]) * SLOT_BYTES

    def inject(self, stage, transfer):
        fault = self.plan["fault"]
        if fault["stage"] != stage or fault.get("transfer") != transfer:
            return False
        observed = {"stage": stage, "transfer": transfer}
        if observed in self.injected_faults:
            return False
        self.injected_faults.append(observed)
        return True

    def fail_submission(self, stage, transfer):
        if self.inject(stage, transfer):
            self.events.append({"event": "submissionFailed"})
            raise RuntimeError(f"injected {stage} fault for transfer {transfer}")

    def descriptor(self, kind, ranges):
        stage = "local-descriptor" if kind == self.vram else "remote-descriptor"
        self.fail_submission(stage, self.next_request)
        return ranges

    def request(self, operation, local, remote, peer, _notification):
        if (operation, peer) != ("read", "remote"):
            raise ValueError("transport fixture expected a read from its configured peer")
        transfer = self.next_request
        self.next_request += 1
        self.fail_submission("request", transfer)
        return transfer, local, remote

    def submit(self, request):
        transfer, local, remote = request
        self.fail_submission("submit", transfer)
        self.events.append({"event": "submitted", "transfer": transfer})
        polls = count()
        pending_polls = self.plan["pendingPolls"][transfer - 1]

        def wait(_timeout):
            poll = next(polls)
            if poll >= MAX_HANDLE_POLLS:
                self.poll_limit_error = PollLimitExceeded(
                    f"{self.plan['caseId']} transfer {transfer} exhausted the CPU fixture poll budget")
                raise self.poll_limit_error
            if poll < pending_polls:
                self.events.append({"event": "inProgress", "transfer": transfer})
                return "pending"
            if self.inject("poll-interruption", transfer):
                self.events.append({"event": "pollInterrupted", "transfer": transfer})
                raise RuntimeError(f"injected transient handle observation error for transfer {transfer}")
            failed = self.inject("terminal-failure", transfer)
            if not failed:
                for (target, length, _), (source, remote_length, _) in zip(local, remote, strict=True):
                    if length != remote_length:
                        raise ValueError("transport fixture received mismatched descriptor lengths")
                    self.data[target:target + length] = self.data[source:source + length]
            self.events.append({"event": "terminal", "transfer": transfer, "failed": failed})
            return "failure" if failed else "success"

        return NS(wait=wait)

    def release(self, lease_id):
        if self.poll_limit_error is not None:
            # The pool is unwinding a harness abort. Leave the exhausted fixture uncaptured.
            raise self.poll_limit_error
        self.events.append({"event": "leaseReleased", "leaseId": lease_id})

    def destination(self):
        return [value for index, _ in enumerate(self.plan["pendingPolls"])
                for value in self.data[index * SLOT_STRIDE:index * SLOT_STRIDE + SLOT_BYTES]]


def capture_case(module, read, drain, scope, np, plan):
    chunks = len(plan["pendingPolls"])
    wire = CpuTransport(plan, module)
    events = wire.events
    ticks = count(1)
    clock = NS(monotonic=lambda: next(ticks) / 1000, perf_counter=lambda: next(ticks) / 1000,
               sleep=lambda _: None)
    mover = module.NixlMover.__new__(module.NixlMover)
    mover._b = NS(MemoryType=NS(VRAM=module.VRAM, DRAM=module.DRAM), TransferOp=NS(READ="read"),
                  TransferState=NS(IN_PROGRESS="pending", SUCCESS="success"),
                  MemoryDescs=wire.descriptor, TransferRequest=wire.request)
    mover.agent = NS(submit_transfer_requests=wire.submit)
    mover.name, mover.peers, mover.poll_s = "local", {"remote"}, 0
    mover.max_ranges, mover.max_range, mover._import_delay = 1, 0, None
    mover.stats = dict.fromkeys(("first_touch", "import_wait_s", "requests", "ranges", "reads", "bytes_read", "read_s"), 0)

    class Published(dict):
        def __setitem__(self, request, failed):
            events.append({"event": "published", "requestId": request, "failed": failed})
            super().__setitem__(request, failed)

    slots = np.arange(chunks)
    request_id = plan["requestId"]
    grant = NS(deadline=1, lease=plan["leaseId"], n=chunks, src=np.ones(chunks, dtype=int),
               kind=np.full(chunks, scope["ON_HOST"]), slot=slots)
    ready = NS(synchronize=lambda: events.append({"event": "ready"}))
    queue = iter(((0, 0, (request_id, grant, slots, ready, 0)), (0, 0, None)))
    stats_fields = ("loads", "load_failed", "load_bytes", "wait_s", "wait_max", "read_s", "read_max",
                    "from_gpu_bytes", "from_host_bytes", "from_self_bytes", "from_gpu_s", "from_host_s",
                    "from_self_s", "first_touch", "import_wait_s")
    stats = NS(**dict.fromkeys(stats_fields, 0))
    remote = module.Layout(module.DRAM, 0, [(REMOTE_BASE, SLOT_STRIDE, SLOT_BYTES)], chunks, "remote")

    def peer(rank, tier):
        if (rank, tier) != (1, scope["ON_HOST"]):
            raise ValueError("pool fixture expected its configured remote host tier")
        return remote

    pool = NS(link=NS(rank=0, read_done=wire.release),
              _lock=Lock(), _device=0, _loads_waiting=1, _load_q=NS(get=lambda: next(queue)),
              _load_pending={request_id}, _load_done=Published(), _stats=stats, check=False, _views=None, mover=mover,
              gpu=module.Layout(module.VRAM, 0, [(0, SLOT_STRIDE, SLOT_BYTES)], chunks), _peer=peer)
    pool._read = read.__get__(pool)
    scope["time"] = clock
    with patch.object(module, "time", clock):
        drain(pool)
    return {"plan": plan, "events": events, "injectedFaults": wire.injected_faults,
            "done": [{"requestId": request, "failed": failed} for request, failed in pool._load_done.items()],
            "destination": wire.destination(), "publishedBytes": stats.load_bytes, "loads": stats.loads,
            "failedLoads": stats.load_failed, "pendingRequests": len(pool._load_pending),
            "waitingLoads": pool._loads_waiting}


def capture_cases(mover_path, mover, pool, plans):
    import numpy as np

    with mover_module(mover_path, mover) as module:
        scope = {"np": np, "torch": NS(cuda=NS(set_device=lambda _: None)), "READ": module.READ,
                 "ON_GPU": 1, "ON_HOST": 2, "_ParkJob": type("Park", (), {}), "_LEASE_MARGIN_S": 0,
                 "logger": NS(warning=lambda _: None)}
        read = native_method(pool, "KvPoolAdapter", "_read", scope)
        drain = native_method(pool, "KvPoolAdapter", "_drain_loads", scope)
        return [capture_case(module, read, drain, scope, np, plan) for plan in plans]


def check_captures(lean, plans, captures):
    if [capture["plan"] for capture in captures] != plans:
        raise ValueError("the KV read adapter did not capture the exact generated plans in order")
    with tempfile.TemporaryDirectory(prefix="dyno-generated-kv-tests-") as temp:
        path = Path(temp) / "captures.json"
        path.write_bytes(json_bytes({"schemaVersion": 1, "kind": "kv-read-drain-captures", "rows": captures}))
        check = run_process([lean, "check-generated-kv-read-tests", path])
    result = json.loads(check.stdout)
    if result["reason"] != "kv_read_batch_checked" or check.returncode not in (0, 1):
        raise ValueError(f"Lean could not check the KV read captures: {result}")
    return result["details"]["results"]


def run_suite(lean, mover_path, adapter_path, source, variant, plans):
    for plan in plans:
        validate_plan(plan)
    ids = [plan["caseId"] for plan in plans]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("the KV read suite must contain distinct case IDs")
    stock, adapter, fixed = pinned_sources(mover_path, adapter_path, rubin=source == "rubin")
    movers = {"stock": stock, "descriptor-fixed": fixed}
    if variant == "drain-fixed":
        movers[variant] = patch_source(fixed.decode(), ((POLL, DRAIN_POLL_INTERRUPTION),), "NixlMover.move")
    mover = movers[variant]
    captures = capture_cases(mover_path, mover, adapter, deepcopy(plans))
    checked = check_captures(lean, plans, captures)

    by_fault = defaultdict(Counter)
    counts = Counter()
    failures = []
    for capture, row in zip(captures, checked, strict=True):
        plan, verdict = capture["plan"], row["verdict"]
        if plan["caseId"] != row["caseId"] or verdict["status"] not in {"accepted", "rejected"}:
            raise ValueError("Lean returned an invalid KV read verdict")
        status = verdict["status"]
        stage = plan["fault"]["stage"]
        counts[status] += 1
        by_fault[stage][status] += 1
        if status == "rejected":
            failures.append({"caseId": plan["caseId"], "reason": verdict["reason"], "details": verdict["details"],
                             "events": capture["events"], "injectedFaults": capture["injectedFaults"], "replay": plan})
    failures.sort(key=lambda failure: len(failure["replay"]["pendingPolls"]))
    first_by_fault = {}
    for failure in failures:
        first_by_fault.setdefault(failure["replay"]["fault"]["stage"], failure)
    statuses = ("accepted", "rejected")
    report = {"schemaVersion": 1, "kind": "dyno-lean-test-report", "component": "kv-read-drain",
              "status": "failed" if failures else "passed", "cases": len(plans),
              "maxTransfers": max(len(plan["pendingPolls"]) for plan in plans),
              "counts": {status: counts[status] for status in statuses},
              "byFault": {fault: {status: totals[status] for status in statuses} for fault, totals in by_fault.items()},
              "totalFailures": len(failures),
              "source": {"pin": source, "revision": RUBIN_SOURCE_REVISION if source == "rubin" else None,
                         "variant": variant, "stockMoverSha256": sha256(stock), "moverSha256": sha256(mover),
                         "adapterSha256": sha256(adapter)},
              "scope": {"execution": "single-peer pinned Python KV pool and NIXL mover with CPU transport fixtures",
                        "pollInterruption": "one thrown poll per selected handle, followed by a terminal result if polled again"},
              "counterexamples": list(first_by_fault.values())}
    if len(captures) == 1:
        report["observation"] = {**captures[0], "verdict": checked[0]["verdict"]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", type=Path, default=DEFAULT_LEAN)
    parser.add_argument("--mover", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--source", choices=("rubin", "c640"), default="rubin")
    parser.add_argument("--variant", choices=("stock", "descriptor-fixed", "drain-fixed"), default="stock",
                        help="drain-fixed adds an in-memory fix for transient poll interruption")
    parser.add_argument("--max-transfers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--faults", choices=FAULT_GROUPS, default="all")
    parser.add_argument("--replay", type=Path, help="run the saved replay plan as supplied")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        plans = ([json.loads(args.replay.read_bytes())] if args.replay else
                 generated_plans(args.lean, args.max_transfers, args.faults))
        report = run_suite(args.lean, args.mover, args.adapter, args.source, args.variant, plans)
    except (PollLimitExceeded, ImportError, OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError) as error:
        report = {"schemaVersion": 1, "kind": "dyno-lean-test-report", "component": "kv-read-drain",
                  "status": "infrastructure_error", "error": str(error)}
    if args.json:
        print(json_bytes(report).decode(), end="")
    elif report["status"] == "infrastructure_error":
        print(f"Infrastructure error. {report['error']}")
    else:
        print(f"KV read drain {report['status']}. Lean accepted {report['counts'].get('accepted', 0)} "
              f"of {report['cases']} cases on {args.source} {args.variant}.")
        if args.replay:
            print("Observed events", json.dumps(report["observation"]["events"]))
        for failure in report["counterexamples"]:
            print(f"{failure['caseId']} {failure['replay']['fault']['stage']} {failure['reason']}")
            print(json.dumps(failure["details"]))
            print("Replay case", json.dumps(failure["replay"]))
    return {"passed": 0, "failed": 1, "infrastructure_error": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
