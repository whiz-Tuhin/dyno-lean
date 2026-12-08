"""Join NIXL poll bounds to validated decode-readiness observations."""

import argparse
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256


QUEUE_INTERVALS = ("workerPublishToSubmitExecuteReturnNs", "submitExecuteReturnToEnqueueNs", "enqueueToConsumeStepNs",
                   "consumeStepToScheduleReturnNs", "consumeScheduleToExecuteReturnNs", "consumeExecuteToDequeueNs",
                   "dequeueToWaitNs")


def queue_sample(observed: dict, published: int, wait: int, offer: str) -> dict:
    phases = observed.get("queuePhases")
    if not isinstance(phases, dict) or observed["engineStepPath"] != "batch-queue":
        raise ValueError(f"missing batch-queue timing for {offer}")
    submitted, returned, enqueued, step, scheduled, executed, dequeued = (phases.get(name) for name in
        ("submitStepNs", "submitExecuteReturnedNs", "futureEnqueuedNs", "consumeStepNs", "consumeScheduleReturnedNs",
         "consumeExecuteReturnedNs", "futureDequeuedNs"))
    if (any(type(value) is not int for value in (submitted, returned, enqueued, step, scheduled, executed, dequeued))
            or not 0 < submitted <= published <= enqueued or not submitted <= returned <= enqueued <= dequeued <= wait
            or not submitted <= step <= scheduled <= executed <= dequeued
            or (step == submitted and executed != returned) or (step != submitted and enqueued > step)):
        raise ValueError(f"inconsistent batch-queue timing for {offer}")
    edges = (published, max(published, returned), enqueued, max(enqueued, step), max(enqueued, scheduled),
             max(enqueued, executed), dequeued, wait)
    return {"queuePhases": {**phases, "outputWaitStartedNs": wait},
            **dict(zip(QUEUE_INTERVALS, [later - earlier for earlier, later in zip(edges, edges[1:])], strict=True))}


def core_sample(observed: dict, published: int, ready: int, offer: str) -> dict:
    wait, retrieved, entered, consumed = (observed.get(name) for name in
        ("outputWaitStartedNs", "modelOutputRetrievedNs", "schedulerUpdateEnteredNs", "connectorConsumeNs"))
    path, queued, tokens = (observed.get(name) for name in ("engineStepPath", "queuedBatches", "scheduledTokens"))
    if (any(type(value) is not int for value in (wait, retrieved, entered, consumed, queued, tokens))
            or path not in ("direct", "batch-queue") or not 0 < wait <= retrieved or queued < 0 or tokens < 0
            or (path == "direct" and queued != 0) or not published <= retrieved <= entered <= consumed <= ready):
        raise ValueError(f"missing or out-of-order execution boundary for {offer}")
    return {"engineStepPath": path, "queuedBatches": queued, "scheduledTokens": tokens,
            "workerPublishNs": published, "modelOutputRetrievedNs": retrieved,
            "schedulerUpdateEnteredNs": entered, "connectorConsumeNs": consumed, "readyNs": ready,
            "workerPublishToOutputWaitStartNs": max(wait - published, 0),
            "outputWaitAfterPublicationNs": retrieved - max(wait, published),
            "workerPublishToModelOutputNs": retrieved - published, "modelOutputToSchedulerUpdateNs": entered - retrieved,
            "schedulerUpdateToConnectorConsumeNs": consumed - entered, "connectorConsumeToReadyNs": ready - consumed}


def join(readiness: Path, scheduler_receipt: Path, receives: Path, receive_receipt: Path, *, require_core: bool = False,
         require_queue: bool = False) -> dict:
    if require_queue and not require_core:
        raise ValueError("batch-queue timing requires EngineCore boundaries")
    observations = json.loads(readiness.read_bytes())
    engine = json.loads(scheduler_receipt.read_bytes())
    worker = json.loads(receive_receipt.read_bytes())
    raw = receives.read_bytes()
    events = [json.loads(line) for line in raw.splitlines()]
    domain = engine.get("clockDomain")
    if (not isinstance(domain, dict) or set(domain) != {"clock", "bootId", "timeNamespace", "monotonicOffset"}
            or domain["clock"] != "CLOCK_MONOTONIC" or any(not isinstance(value, str) or not value for value in domain.values())
            or worker.get("clockDomain") != domain or type(engine.get("enginePid")) is not int or engine["enginePid"] <= 0):
        raise ValueError("scheduler and NIXL worker must share a verified monotonic clock")
    if (observations.get("kind") != "decode-readiness-observations" or observations.get("schemaVersion") != 1
            or worker.get("schemaVersion") != 1 or worker.get("kind") != "nixl-receive-poll-bracket"
            or type(worker.get("workerPid")) is not int or worker["workerPid"] <= 0
            or worker.get("traceSha256") != sha256(raw) or worker.get("eventCount") != len(events)
            or worker.get("invalidObservations") != 0 or worker.get("overflow") is not False
            or worker.get("pendingAttempts") != 0 or not observations["samples"]):
        raise ValueError("incomplete or unsealed receive and readiness inputs")
    if require_core and engine["enginePid"] != worker["workerPid"]:
        raise ValueError("the EngineCore timing capture must use the same receive and scheduler process")
    indexed = {}
    for row in events:
        identity = row["engineRequestId"]
        if (not isinstance(identity, str) or not identity or identity in indexed or row["workerPid"] != worker["workerPid"]
                or type(row["workerPublishNs"]) is not int or row["workerPublishNs"] <= 0 or type(row["success"]) is not bool
                or type(row["handlesDone"]) is not int or row["handlesDone"] < 0):
            raise ValueError("invalid or duplicate receive record")
        indexed[identity] = row

    samples, offers, matched = [], set(), set()
    prefix = f"{engine['enginePid']}:"
    for row in observations["samples"]:
        offer = row["offerId"]
        qualified_id = row["engineAttemptId"]
        identity = qualified_id.removeprefix(prefix)
        observed = indexed.get(identity)
        if (not isinstance(offer, str) or not offer or offer in offers or identity == qualified_id or identity in matched
                or observed is None or observed["success"] is not True or observed["handlesDone"] == 0):
            raise ValueError("each scored decode attempt needs one successful NIXL receive")
        ready, scheduled = row["readyNs"], row["firstScheduledNs"]
        pending, done, published = (observed[name] for name in ("lastPendingPollStartNs", "allDoneObservedNs", "workerPublishNs"))
        if (any(type(time) is not int for time in (done, ready, scheduled)) or not 0 < done <= published <= ready <= scheduled
                or (pending is not None and (type(pending) is not int or not 0 < pending < done))):
            raise ValueError(f"invalid completion, usability or scheduling order for {offer}")
        offers.add(offer)
        matched.add(identity)
        core = core_sample(observed, published, ready, offer) if require_core else {}
        queue = queue_sample(observed, published, observed["outputWaitStartedNs"], offer) if require_queue else {}
        samples.append({"offerId": offer, "engineAttemptId": qualified_id, "handlesDone": observed["handlesDone"],
                        "pollIntervalNs": None if pending is None else done - pending,
                        "doneObservedToWorkerPublishNs": published - done,
                        "workerPublishToReadyNs": ready - published,
                        "readyToFirstScheduleNs": scheduled - ready,
                        "transferCompletionToFirstScheduleLowerNs": scheduled - done,
                        "transferCompletionToFirstScheduleUpperNs": None if pending is None else scheduled - pending,
                        **core, **queue})
    return {"schemaVersion": 1, "kind": "nixl-receive-to-schedule-join", "clockDomain": domain,
            "offers": len(samples), "boundedOffers": sum(row["pollIntervalNs"] is not None for row in samples),
            "unscoredReceiveRecords": len(events) - len(samples), "samples": samples,
            **({"queuePhases": True} if require_queue else {})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("readiness", "scheduler_receipt", "receive_trace", "receive_receipt", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(join(args.readiness, args.scheduler_receipt, args.receive_trace, args.receive_receipt)))


if __name__ == "__main__":
    main()
