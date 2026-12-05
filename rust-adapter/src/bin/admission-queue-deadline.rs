use std::error::Error;
use std::io;
use std::time::Duration;

use dynamo_admission::{
    BlockReason, LaneCheck, PolicyProfile, PolicyQueue, QueueLane, QueueMetadata, QueueSnapshot,
    RouterQueuePolicy,
};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use serde_json::{Value, json};
use tokio::time::Instant;

#[derive(Clone, Copy)]
enum EventOrder {
    ExpiryThenCapacity,
    CapacityThenExpiry,
}

impl EventOrder {
    fn name(self) -> &'static str {
        match self {
            Self::ExpiryThenCapacity => "expiry_then_capacity",
            Self::CapacityThenExpiry => "capacity_then_expiry",
        }
    }
}

fn capture_case(deadline_delta_ns: i64, event_order: EventOrder) -> Result<Value, Box<dyn Error>> {
    let worker = WorkerWithDpRank::new(1, 0);
    let profile = PolicyProfile::synthetic(None, RouterQueuePolicy::Edf);
    let mut queue = PolicyQueue::new(&profile);

    // This experiment advances the queue's clock by passing an explicit `now` to
    // `take_expired`; it does not sleep. The deadline is one nanosecond before or
    // exactly at the virtual capacity release.
    let release_at = Instant::now() + Duration::from_secs(1);
    let deadline_at = match deadline_delta_ns {
        -1 => release_at - Duration::from_nanos(1),
        0 => release_at,
        _ => return Err(io::Error::other("scenario deadline delta must be -1 or 0").into()),
    };
    queue
        .enqueue_with_due_at(
            QueueMetadata {
                class_index: 0,
                snapshot: QueueSnapshot::new(1, 0),
                due_at: Some(deadline_at),
                class_due_at: None,
                arrival_offset_secs: 0.0,
                lane_key: None,
            },
            1,
            0.0,
            0,
            QueueLane::Exact(worker),
            "request",
        )
        .map_err(|(rejection, _)| io::Error::other(rejection.to_string()))?;

    // First model the request waiting while its only worker has no room. The
    // later worker recheck is the actual PolicyQueue capacity-recheck path.
    if queue
        .pop_next(|_, _, _| LaneCheck::Blocked(BlockReason::Capacity))
        .is_some()
    {
        return Err(io::Error::other("request dispatched while capacity was blocked").into());
    }

    let (expired_count, dispatched) = match event_order {
        EventOrder::ExpiryThenCapacity => {
            let expired_count = queue.take_expired(0, release_at).len();
            queue.recheck_worker(worker);
            let dispatched = queue.pop_next(|_, _, _| LaneCheck::Dispatch).is_some();
            (expired_count, dispatched)
        }
        EventOrder::CapacityThenExpiry => {
            queue.recheck_worker(worker);
            let dispatched = queue.pop_next(|_, _, _| LaneCheck::Dispatch).is_some();
            let expired_count = queue.take_expired(0, release_at).len();
            (expired_count, dispatched)
        }
    };

    Ok(json!({
        "deadlineDeltaNs": deadline_delta_ns,
        "eventOrder": event_order.name(),
        "expiredCount": expired_count,
        "dispatched": dispatched,
        "pendingAfter": queue.pending_count(),
    }))
}

fn main() -> Result<(), Box<dyn Error>> {
    let scenarios = [
        capture_case(-1, EventOrder::ExpiryThenCapacity)?,
        capture_case(-1, EventOrder::CapacityThenExpiry)?,
        capture_case(0, EventOrder::ExpiryThenCapacity)?,
        capture_case(0, EventOrder::CapacityThenExpiry)?,
    ];
    println!(
        "{}",
        json!({
            "schemaVersion": 1,
            "kind": "dynamo-policy-queue-deadline-boundary",
            "capture": {
                "source": "dynamo-admission::PolicyQueue",
                "revision": env!("DYNAMO_BUILD_REVISION"),
                "trackedChanges": env!("DYNAMO_BUILD_TRACKED_CHANGES") == "true",
                "timeMode": "synthetic_instant_no_sleep",
                "complete": true,
            },
            "scenarios": scenarios,
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expiry_is_inclusive_when_processed_before_capacity_recheck() {
        for delta in [-1, 0] {
            let result = capture_case(delta, EventOrder::ExpiryThenCapacity).unwrap();
            assert_eq!(result["expiredCount"], 1);
            assert_eq!(result["dispatched"], false);
            assert_eq!(result["pendingAfter"], 0);
        }
    }

    #[test]
    fn capacity_recheck_can_dispatch_before_the_expiry_event() {
        for delta in [-1, 0] {
            let result = capture_case(delta, EventOrder::CapacityThenExpiry).unwrap();
            assert_eq!(result["expiredCount"], 0);
            assert_eq!(result["dispatched"], true);
            assert_eq!(result["pendingAfter"], 0);
        }
    }
}
