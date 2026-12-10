use std::error::Error;
use std::hint::black_box;
use std::io;
use std::time::{Duration, Instant as Clock};

use dynamo_admission::{
    PolicyProfile, PolicyQueue, QueueLane, QueueMetadata, QueueSnapshot, RouterQueuePolicy,
};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use serde_json::{Value, json};
use tokio::time::Instant;

const EXPIRING: u64 = 10_000;
const SECOND_EXPIRING: u64 = 10_001;
const CLASS_ONLY: u64 = 10_002;
const SHAPES: [&str; 4] = ["root", "buried", "mixed", "multiple"];

fn add(
    queue: &mut PolicyQueue<u64>,
    id: u64,
    explicit: Option<Instant>,
    class_due: Option<Instant>,
    lane: QueueLane,
) {
    queue
        .enqueue_with_due_at(
            QueueMetadata {
                class_index: 0,
                snapshot: QueueSnapshot::new(17, 8),
                due_at: explicit,
                class_due_at: class_due,
                arrival_offset_secs: 0.0,
                lane_key: None,
            },
            1,
            0.0,
            0,
            lane,
            id,
        )
        .expect("unlimited queue rejected an entry");
}

fn stock(shape: &str, backlog: u64, now: Instant) -> PolicyQueue<u64> {
    let profile = PolicyProfile::synthetic(None, RouterQueuePolicy::Edf);
    let mut queue = PolicyQueue::new(&profile);
    for id in 0..backlog {
        add(&mut queue, id, None, None, QueueLane::Shared);
    }
    if shape == "buried" {
        add(
            &mut queue,
            CLASS_ONLY,
            None,
            Some(now - Duration::from_millis(1)),
            QueueLane::Shared,
        );
    }
    queue
}

fn offer(queue: &mut PolicyQueue<u64>, shape: &str, due: Instant) {
    let lane = if shape == "mixed" {
        QueueLane::Exact(WorkerWithDpRank::new(1, 0))
    } else {
        QueueLane::Shared
    };
    add(queue, EXPIRING, Some(due), None, lane);
    if shape == "multiple" {
        add(queue, SECOND_EXPIRING, Some(due), None, QueueLane::Shared);
    }
}

fn expired_ids(queue: &mut PolicyQueue<u64>, now: Instant) -> Vec<u64> {
    let mut ids: Vec<_> = queue
        .take_expired(0, now)
        .into_iter()
        .map(|entry| entry.into_payload())
        .collect();
    ids.sort_unstable();
    ids
}

fn scenario(shape: &str, backlog: u64, offset: i64) -> Value {
    let now = Instant::now() + Duration::from_secs(1);
    let delta = Duration::from_nanos(offset.unsigned_abs());
    let due = if offset < 0 { now - delta } else { now + delta };
    let mut queue = stock(shape, backlog, now);
    offer(&mut queue, shape, due);
    assert!(
        queue.pop_next(|_, _, _| false).is_none(),
        "blocked queue dispatched"
    );
    let expired = expired_ids(&mut queue, now);
    let stats = queue.class_stats(0);
    let pending = queue.pending_count();
    let explicit_deadline_still_indexed = queue.next_expiry().is_some();
    queue.recheck_worker(WorkerWithDpRank::new(1, 0));
    let mut dispatched = Vec::new();
    while let Some(entry) = queue.pop_next(|_, _, _| true) {
        dispatched.push(entry.into_payload());
    }
    json!({
        "shape": shape,
        "backlog": backlog,
        "deadlineOffsetNs": offset,
        "expired": expired,
        "pending": pending,
        "queuedRawTokens": stats.raw_isl_tokens,
        "queuedCachedTokens": stats.cached_tokens,
        "explicitDeadlineStillIndexed": explicit_deadline_still_indexed,
        "dispatchOrder": dispatched,
    })
}

fn observe() -> Value {
    let mut cases = Vec::new();
    for shape in SHAPES {
        for backlog in [0, 2, 9] {
            for offset in [-1, 0, 1] {
                cases.push(scenario(shape, backlog, offset));
            }
        }
    }
    json!({"cases": cases})
}

fn bench(shape: &str, backlog: u64, iterations: u64) -> Value {
    let now = Instant::now() + Duration::from_secs(1);
    let mut queue = stock(shape, backlog, now);
    let not_due = shape == "not_due";
    let expected_count = if not_due {
        0
    } else if shape == "multiple" {
        2
    } else {
        1
    };
    if not_due {
        offer(&mut queue, shape, now + Duration::from_nanos(1));
    }
    let mut elapsed_ns = 0;
    let mut checksum = 0u64;
    for _ in 0..iterations {
        if !not_due {
            offer(&mut queue, shape, now);
        }
        let start = Clock::now();
        let expired = black_box(queue.take_expired(0, now));
        elapsed_ns += start.elapsed().as_nanos();
        assert_eq!(expired.len(), expected_count);
        checksum += expired
            .into_iter()
            .map(|entry| entry.into_payload())
            .sum::<u64>();
    }
    let expected_pending = backlog as usize + usize::from(shape == "buried" || not_due);
    assert_eq!(queue.pending_count(), expected_pending);
    json!({"iterations": iterations, "elapsedNs": elapsed_ns, "checksum": checksum})
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let result = match args.as_slice() {
        [mode] if mode == "--observe" => observe(),
        [mode, shape, count, iterations] if mode == "--bench" => {
            if !SHAPES.contains(&shape.as_str()) && shape != "not_due" {
                return Err(io::Error::other("invalid benchmark shape").into());
            }
            bench(shape, count.parse()?, iterations.parse()?)
        }
        _ => {
            return Err(
                io::Error::other("expected --observe or --bench SHAPE COUNT ITERATIONS").into(),
            );
        }
    };
    println!("{result}");
    Ok(())
}
