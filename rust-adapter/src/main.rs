use std::collections::HashMap;
use std::error::Error;
use std::io::{self, BufRead, Write};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use dynamo_router_protocol::attempt::AttemptId;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_slot_tracker::{
    ActiveSequenceEvent, ActiveSequenceEventData, ActiveSequencesMultiWorker,
    LifecycleMutationOutcome, LocalWorkerLoad, NoopSequencePublisher, SchedulerLoadSnapshot,
    SequencePublisher, SequenceRequest,
};
use serde_json::json;

fn capture_stale_release() -> Result<serde_json::Value, Box<dyn Error>> {
    let worker = WorkerWithDpRank::new(1, 0);
    let request_id = "dyno-lean-stale-attempt".to_owned();
    let tracker = ActiveSequencesMultiWorker::new_without_expiry(
        NoopSequencePublisher,
        16,
        HashMap::from([(worker.worker_id, (0, 1))]),
        false,
        0,
        "test",
    );
    let request = || SequenceRequest {
        request_id: request_id.clone(),
        token_sequence: None,
        track_prefill_tokens: false,
        expected_output_tokens: None,
        prefill_load_hint: None,
        worker,
    };
    let now = Instant::now().into();
    let mut events = Vec::new();
    let mut record = |event: &str, attempt: usize, admitted: &[AttemptId]| -> io::Result<()> {
        let booking_after = tracker
            .request_booking(&request_id)
            .map(|booking| {
                if booking.worker != worker {
                    return Err(io::Error::other(
                        "booking moved outside the captured worker key",
                    ));
                }
                admitted
                    .iter()
                    .position(|id| *id == booking.attempt_id)
                    .ok_or_else(|| io::Error::other("booking contains an unobserved attempt"))
            })
            .transpose()?;
        events.push(json!({
            "sequence": events.len(), "event": event, "attempt": attempt, "bookingAfter": booking_after
        }));
        Ok(())
    };

    let first = tracker.add_request_admitted(request(), now)?;
    record("book", 0, &[first])?;
    tracker.free_if_booking(&request_id, worker, first, now)?;
    record("applyRelease", 0, &[first])?;

    let second = tracker.add_request_admitted(request(), now)?;
    let admitted = [first, second];
    record("book", 1, &admitted)?;
    tracker.free_if_booking(&request_id, worker, first, now)?;
    record("applyRelease", 0, &admitted)?;
    tracker.free_if_booking(&request_id, worker, second, now)?;
    record("applyRelease", 1, &admitted)?;

    Ok(json!({
        "schemaVersion": 1,
        "kind": "router-lease",
        "capture": {
            "source": "dynamo-slot-tracker",
            "revision": env!("DYNAMO_BUILD_REVISION"),
            "trackedChanges": env!("DYNAMO_BUILD_TRACKED_CHANGES") == "true",
            "initialState": "empty", "complete": true
        },
        "key": {"requestId": request_id, "workerId": worker.worker_id, "rank": worker.dp_rank},
        "events": events
    }))
}

#[derive(Clone)]
struct RecordingPublisher(Arc<PublishedFrees>);

struct PublishedFrees {
    request_id: String,
    workers: Vec<WorkerWithDpRank>,
    frees: Mutex<Option<Vec<u64>>>,
}

impl RecordingPublisher {
    fn new(request_id: String, workers: Vec<WorkerWithDpRank>) -> Self {
        Self(Arc::new(PublishedFrees {
            request_id,
            workers,
            frees: Mutex::new(Some(Vec::new())),
        }))
    }

    fn free_workers(&self) -> io::Result<Vec<u64>> {
        self.0.frees.lock().unwrap().clone().ok_or_else(|| {
            io::Error::other("replica Free published for an unknown request or worker")
        })
    }
}

impl SequencePublisher for RecordingPublisher {
    fn enqueue_event(&self, event: ActiveSequenceEvent) -> anyhow::Result<()> {
        if matches!(event.data, ActiveSequenceEventData::Free) {
            let mut frees = self.0.frees.lock().unwrap();
            if event.request_id == self.0.request_id && self.0.workers.contains(&event.worker) {
                if let Some(workers) = frees.as_mut() {
                    workers.push(event.worker.worker_id);
                }
            } else {
                *frees = None;
            }
        }
        Ok(())
    }

    fn publish_scheduler_load(&self, _snapshot: SchedulerLoadSnapshot) {}

    fn observe_load(&self, _worker: &WorkerWithDpRank, _worker_type: &str, _load: LocalWorkerLoad) {
    }
}

fn attempt_number(attempt: AttemptId) -> Result<u64, Box<dyn Error>> {
    Ok(attempt.to_string().parse()?)
}

fn outcome_name(outcome: LifecycleMutationOutcome) -> &'static str {
    match outcome {
        LifecycleMutationOutcome::Applied => "applied",
        LifecycleMutationOutcome::NoChange => "no_change",
    }
}

#[derive(Clone, Copy)]
enum ExpiryAction {
    Admit,
    Expire(usize),
    Free(usize),
}

fn capture_expiry_scenario(
    request_id: String,
    actions: &[ExpiryAction],
) -> Result<serde_json::Value, Box<dyn Error>> {
    let worker = WorkerWithDpRank::new(1, 0);
    let actions: Vec<_> = actions.iter().map(|&action| (worker, action)).collect();
    capture_lifecycle(request_id, &actions, false)
}

fn capture_lifecycle(
    request_id: String,
    actions: &[(WorkerWithDpRank, ExpiryAction)],
    routed: bool,
) -> Result<serde_json::Value, Box<dyn Error>> {
    let mut workers = vec![WorkerWithDpRank::new(1, 0)];
    if routed {
        workers.push(WorkerWithDpRank::new(2, 0));
    }
    let publisher = RecordingPublisher::new(request_id.clone(), workers.clone());
    let tracker = ActiveSequencesMultiWorker::new_without_expiry(
        publisher.clone(),
        16,
        workers
            .iter()
            .map(|worker| (worker.worker_id, (0, 1)))
            .collect(),
        true,
        0,
        "test",
    );
    let request = |worker| SequenceRequest {
        request_id: request_id.clone(),
        token_sequence: None,
        track_prefill_tokens: false,
        expected_output_tokens: None,
        prefill_load_hint: None,
        worker,
    };
    let now = Instant::now().into();
    let mut events = Vec::new();
    let mut record = |worker: WorkerWithDpRank,
                      event: &str,
                      attempt: u64,
                      outcome: &str|
     -> Result<(), Box<dyn Error>> {
        let booking = tracker.request_booking(&request_id);
        if booking
            .as_ref()
            .is_some_and(|booking| !workers.contains(&booking.worker))
        {
            return Err(io::Error::other("booking moved outside the captured worker keys").into());
        }
        let booking_attempt = booking
            .as_ref()
            .map(|booking| attempt_number(booking.attempt_id))
            .transpose()?;
        let free_workers = publisher.free_workers()?;
        let mut row = json!({
            "sequence": events.len(),
            "event": event,
            "attempt": attempt,
            "outcome": outcome,
            "bookingAfter": booking_attempt,
            "publishedFreeCount": free_workers.len()
        });
        if routed {
            let counts = tracker.active_request_counts();
            let occupancy: Vec<_> = workers
                .iter()
                .map(|worker| counts.get(worker).copied().unwrap_or(0))
                .collect();
            row["workerId"] = json!(worker.worker_id);
            row["bookingWorkerAfter"] = json!(booking.map(|booking| booking.worker.worker_id));
            row["publishedFreeWorkers"] = json!(free_workers);
            row["activeWorkerCounts"] = json!(occupancy);
        }
        events.push(row);
        Ok(())
    };
    let mut attempts = Vec::new();

    for &(worker, action) in actions {
        match action {
            ExpiryAction::Admit => {
                if tracker.request_booking(&request_id).is_some() {
                    return Err(
                        io::Error::other("sweep attempted admission with a live booking").into(),
                    );
                }
                let attempt = tracker.add_request_admitted(request(worker), now)?;
                if attempts.contains(&attempt) {
                    return Err(io::Error::other("slot tracker reused an attempt id").into());
                }
                let id = attempt_number(attempt)?;
                attempts.push(attempt);
                record(worker, "book", id, "applied")?;
            }
            ExpiryAction::Expire(index) => {
                let attempt = *attempts
                    .get(index)
                    .ok_or_else(|| io::Error::other("sweep refers to an unadmitted attempt"))?;
                let id = attempt_number(attempt)?;
                let outcome = tracker.expire_if_booking(&request_id, worker, attempt, now)?;
                record(worker, "expireLocal", id, outcome_name(outcome))?;
            }
            ExpiryAction::Free(index) => {
                let attempt = *attempts
                    .get(index)
                    .ok_or_else(|| io::Error::other("sweep refers to an unadmitted attempt"))?;
                let id = attempt_number(attempt)?;
                let outcome = tracker.free_if_booking(&request_id, worker, attempt, now)?;
                record(worker, "free", id, outcome_name(outcome))?;
            }
        }
    }

    Ok(json!({
        "schemaVersion": 1,
        "kind": if routed { "router-expiry-routed" } else { "router-expiry" },
        "capture": {
            "source": "dynamo-slot-tracker",
            "revision": env!("DYNAMO_BUILD_REVISION"),
            "trackedChanges": env!("DYNAMO_BUILD_TRACKED_CHANGES") == "true",
            "initialState": "empty",
            "expectedEvents": actions.len(),
            "complete": true
        },
        "key": {"requestId": request_id, "workerId": workers[0].worker_id, "rank": workers[0].dp_rank},
        "events": events
    }))
}

fn capture_expiry() -> Result<serde_json::Value, Box<dyn Error>> {
    capture_expiry_scenario(
        "dyno-lean-expiry".to_owned(),
        &[
            ExpiryAction::Admit,
            ExpiryAction::Expire(0),
            ExpiryAction::Admit,
            ExpiryAction::Expire(0),
            ExpiryAction::Free(1),
        ],
    )
}

fn permutations_three(actions: [ExpiryAction; 3]) -> Vec<[ExpiryAction; 3]> {
    vec![
        [actions[0], actions[1], actions[2]],
        [actions[0], actions[2], actions[1]],
        [actions[1], actions[0], actions[2]],
        [actions[1], actions[2], actions[0]],
        [actions[2], actions[0], actions[1]],
        [actions[2], actions[1], actions[0]],
    ]
}

fn capture_sweep() -> Result<Vec<serde_json::Value>, Box<dyn Error>> {
    let mut artifacts = Vec::new();
    artifacts.push(capture_expiry_scenario(
        "dyno-lean-sweep-duplicates".to_owned(),
        &[
            ExpiryAction::Admit,
            ExpiryAction::Expire(0),
            ExpiryAction::Expire(0),
            ExpiryAction::Admit,
            ExpiryAction::Free(1),
            ExpiryAction::Free(1),
            ExpiryAction::Admit,
            ExpiryAction::Free(2),
            ExpiryAction::Free(2),
        ],
    )?);

    let mut case = 0;
    for replacements in 1..=4 {
        for current_release in [
            ExpiryAction::Expire(replacements),
            ExpiryAction::Free(replacements),
        ] {
            let operations = permutations_three([
                ExpiryAction::Expire(0),
                ExpiryAction::Free(0),
                current_release,
            ]);
            for ordering in operations {
                let mut actions = vec![ExpiryAction::Admit];
                for attempt in 0..replacements {
                    actions.push(ExpiryAction::Expire(attempt));
                    actions.push(ExpiryAction::Admit);
                }
                actions.extend(ordering);
                let replacement = replacements + 1;
                actions.push(ExpiryAction::Admit);
                actions.push(ExpiryAction::Free(replacement));
                actions.push(ExpiryAction::Free(replacement));
                artifacts.push(capture_expiry_scenario(
                    format!("dyno-lean-sweep-case-{case:02}"),
                    &actions,
                )?);
                case += 1;
            }
        }
    }
    Ok(artifacts)
}

fn generated_case(
    plan: &serde_json::Value,
    case_id: &str,
) -> Result<serde_json::Value, Box<dyn Error>> {
    let kind = plan["kind"].as_str();
    if plan["schemaVersion"].as_u64() != Some(1)
        || !matches!(kind, Some("slot-lifecycle-test" | "slot-routing-test"))
    {
        return Err(io::Error::other("expected a version-1 slot lifecycle test").into());
    }
    let routed = kind == Some("slot-routing-test");
    let rows = plan["actions"]
        .as_array()
        .filter(|rows| (1..=8).contains(&rows.len()))
        .ok_or_else(|| io::Error::other("expected one to eight generated actions"))?;
    let mut actions = Vec::with_capacity(rows.len());
    let mut issued = 0;
    for row in rows {
        let attempt = row["attempt"]
            .as_u64()
            .and_then(|attempt| usize::try_from(attempt).ok())
            .filter(|attempt| *attempt > 0)
            .ok_or_else(|| io::Error::other("expected a positive attempt number"))?;
        let action = match row["event"].as_str() {
            Some("book") if attempt == issued + 1 => {
                issued += 1;
                ExpiryAction::Admit
            }
            Some("expireLocal") if attempt <= issued => ExpiryAction::Expire(attempt - 1),
            Some("free") if attempt <= issued => ExpiryAction::Free(attempt - 1),
            _ => return Err("invalid generated action or unissued attempt".into()),
        };
        let worker = if routed {
            row["workerId"]
                .as_u64()
                .filter(|worker| matches!(worker, 1 | 2))
                .ok_or_else(|| io::Error::other("expected worker ID 1 or 2"))?
        } else {
            1
        };
        actions.push((WorkerWithDpRank::new(worker, 0), action));
    }
    capture_lifecycle(case_id.to_owned(), &actions, routed)
}

fn capture_generated() -> Result<(), Box<dyn Error>> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let plan: serde_json::Value = serde_json::from_str(&line?)?;
        let case_id = plan["caseId"]
            .as_str()
            .filter(|id| !id.is_empty())
            .ok_or_else(|| io::Error::other("a generated test needs a caseId"))?;
        let result = generated_case(&plan, case_id).unwrap_or_else(|error| {
            json!({"schemaVersion": 1, "kind": "slot-lifecycle-capture-error",
                   "caseId": case_id, "error": error.to_string()})
        });
        serde_json::to_writer(&mut output, &result)?;
        writeln!(output)?;
    }
    output.flush()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let artifact = match args.as_slice() {
        [] => capture_stale_release()?,
        [mode] if mode == "--expiry" => capture_expiry()?,
        [mode] if mode == "--generated-jsonl" => return capture_generated(),
        [mode] if mode == "--sweep-jsonl" => {
            for artifact in capture_sweep()? {
                serde_json::to_writer(io::stdout().lock(), &artifact)?;
                println!();
            }
            return Ok(());
        }
        _ => {
            return Err(io::Error::other(
                "usage: dyno-lean-slot-trace [--expiry|--sweep-jsonl|--generated-jsonl]",
            )
            .into());
        }
    };
    serde_json::to_writer_pretty(io::stdout().lock(), &artifact)?;
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publisher_refuses_wrong_booking_key() {
        let worker = WorkerWithDpRank::new(1, 0);
        let publisher = RecordingPublisher::new("ours".to_string(), vec![worker]);
        publisher
            .enqueue_event(ActiveSequenceEvent {
                request_id: "other".to_string(),
                worker,
                data: ActiveSequenceEventData::Free,
                router_id: 0,
                origin: dynamo_slot_tracker::host::ActiveSequenceEventOrigin::Router,
            })
            .unwrap();
        assert!(publisher.free_workers().is_err());
    }
}
