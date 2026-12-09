use std::collections::HashMap;
use std::error::Error;
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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
    worker: WorkerWithDpRank,
    count: AtomicUsize,
    wrong_key: AtomicBool,
}

impl RecordingPublisher {
    fn new(request_id: String, worker: WorkerWithDpRank) -> Self {
        Self(Arc::new(PublishedFrees {
            request_id,
            worker,
            count: AtomicUsize::new(0),
            wrong_key: AtomicBool::new(false),
        }))
    }

    fn free_count(&self) -> io::Result<usize> {
        if self.0.wrong_key.load(Ordering::SeqCst) {
            return Err(io::Error::other(
                "replica Free published for a different booking key",
            ));
        }
        Ok(self.0.count.load(Ordering::SeqCst))
    }
}

impl SequencePublisher for RecordingPublisher {
    fn enqueue_event(&self, event: ActiveSequenceEvent) -> anyhow::Result<()> {
        if matches!(event.data, ActiveSequenceEventData::Free) {
            if event.request_id == self.0.request_id && event.worker == self.0.worker {
                self.0.count.fetch_add(1, Ordering::SeqCst);
            } else {
                self.0.wrong_key.store(true, Ordering::SeqCst);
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

fn booking_after(
    tracker: &ActiveSequencesMultiWorker<RecordingPublisher>,
    request_id: &str,
    worker: WorkerWithDpRank,
) -> Result<Option<u64>, Box<dyn Error>> {
    let Some(booking) = tracker.request_booking(request_id) else {
        return Ok(None);
    };
    if booking.worker != worker {
        return Err(io::Error::other("booking moved outside the captured worker key").into());
    }
    Ok(Some(attempt_number(booking.attempt_id)?))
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
    let publisher = RecordingPublisher::new(request_id.clone(), worker);
    let tracker = ActiveSequencesMultiWorker::new_without_expiry(
        publisher.clone(),
        16,
        HashMap::from([(worker.worker_id, (0, 1))]),
        true,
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
    let mut record = |event: &str, attempt: u64, outcome: &str| -> Result<(), Box<dyn Error>> {
        events.push(json!({
            "sequence": events.len(),
            "event": event,
            "attempt": attempt,
            "outcome": outcome,
            "bookingAfter": booking_after(&tracker, &request_id, worker)?,
            "publishedFreeCount": publisher.free_count()?
        }));
        Ok(())
    };
    let mut attempts = Vec::new();

    for action in actions {
        match *action {
            ExpiryAction::Admit => {
                if tracker.request_booking(&request_id).is_some() {
                    return Err(
                        io::Error::other("sweep attempted admission with a live booking").into(),
                    );
                }
                let attempt = tracker.add_request_admitted(request(), now)?;
                if attempts.contains(&attempt) {
                    return Err(io::Error::other("slot tracker reused an attempt id").into());
                }
                let id = attempt_number(attempt)?;
                attempts.push(attempt);
                record("book", id, "applied")?;
            }
            ExpiryAction::Expire(index) => {
                let attempt = *attempts
                    .get(index)
                    .ok_or_else(|| io::Error::other("sweep refers to an unadmitted attempt"))?;
                let id = attempt_number(attempt)?;
                let outcome = tracker.expire_if_booking(&request_id, worker, attempt, now)?;
                record("expireLocal", id, outcome_name(outcome))?;
            }
            ExpiryAction::Free(index) => {
                let attempt = *attempts
                    .get(index)
                    .ok_or_else(|| io::Error::other("sweep refers to an unadmitted attempt"))?;
                let id = attempt_number(attempt)?;
                let outcome = tracker.free_if_booking(&request_id, worker, attempt, now)?;
                record("free", id, outcome_name(outcome))?;
            }
        }
    }

    Ok(json!({
        "schemaVersion": 1,
        "kind": "router-expiry",
        "capture": {
            "source": "dynamo-slot-tracker",
            "revision": env!("DYNAMO_BUILD_REVISION"),
            "trackedChanges": env!("DYNAMO_BUILD_TRACKED_CHANGES") == "true",
            "initialState": "empty",
            "expectedEvents": actions.len(),
            "complete": true
        },
        "key": {"requestId": request_id, "workerId": worker.worker_id, "rank": worker.dp_rank},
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
    if plan["schemaVersion"].as_u64() != Some(1)
        || plan["kind"].as_str() != Some("slot-lifecycle-test")
    {
        return Err(io::Error::other("expected a version-1 slot lifecycle test").into());
    }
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
            _ => {
                return Err(io::Error::other("invalid generated action or unissued attempt").into());
            }
        };
        actions.push(action);
    }
    capture_expiry_scenario(case_id.to_owned(), &actions)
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
        let publisher = RecordingPublisher::new("ours".to_string(), worker);
        publisher
            .enqueue_event(ActiveSequenceEvent {
                request_id: "other".to_string(),
                worker,
                data: ActiveSequenceEventData::Free,
                router_id: 0,
                origin: dynamo_slot_tracker::host::ActiveSequenceEventOrigin::Router,
            })
            .unwrap();
        assert!(publisher.free_count().is_err());
    }
}
