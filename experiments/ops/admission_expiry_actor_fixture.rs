// Included in dynamo-scheduler's queue::tests module in the two isolated builds.
use std::collections::VecDeque;

type ExpiryQueue = SchedulerQueue<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>;
type ExpirySlots = ActiveSequencesMultiWorker<NoopSequencePublisher>;
type ExpiryReceiver = tokio::sync::oneshot::Receiver<Result<SchedulingResponse, KvSchedulerError>>;

struct ExpiryActorFixture {
    queue: Arc<ExpiryQueue>,
    slots: Arc<ExpirySlots>,
    active: String,
    later: VecDeque<(String, ExpiryReceiver)>,
    next_tail: usize,
}

impl ExpiryActorFixture {
    async fn new(backlog: usize) -> Self {
        let (queue, slots) = make_queue(1, 16, 64, Some(0.0));
        let (active, active_rx) = make_request("active", 64);
        queue.enqueue(active).await;
        active_rx.await.unwrap().unwrap();
        let mut fixture = Self {
            queue,
            slots,
            active: "active".to_owned(),
            later: VecDeque::with_capacity(backlog),
            next_tail: 0,
        };
        for _ in 0..backlog {
            fixture.enqueue_tail().await;
        }
        fixture
    }

    async fn enqueue_tail(&mut self) {
        let id = format!("tail-{}", self.next_tail);
        self.next_tail += 1;
        let (request, receiver) = make_request(&id, 64);
        self.queue.enqueue(request).await;
        self.later.push_back((id, receiver));
    }

    async fn step(
        &mut self,
        wake: &str,
        lane: &str,
        due_offset_ms: i64,
        turn: usize,
    ) -> (serde_json::Value, u128) {
        let backlog = self.later.len();
        let before = self.queue.class_queue_stats(0).unwrap();
        let deadline_id = format!("deadline-{turn}");
        let worker = WorkerWithDpRank::new(0, 0);
        let (mut request, mut reply) = make_request(&deadline_id, 64);
        if lane == "exact" {
            request.pinned_worker = Some(worker);
        }
        let separation = Duration::from_millis(20);
        let release_at = Instant::now() + separation;
        let delta = Duration::from_millis(due_offset_ms.unsigned_abs());
        let due_at = if due_offset_ms < 0 {
            release_at - delta
        } else {
            release_at + delta
        };
        self.queue
            .enqueue_with_due_at_for_test(request, due_at)
            .await;
        assert_eq!(self.queue.pending_count(), backlog + 1);

        advance_paused_clock(separation);
        if wake == "capacity" {
            self.slots
                .mark_prefill_completed(&self.active, decay_now())
                .unwrap();
            self.slots.free(&self.active, decay_now()).unwrap();
            self.queue.capacity_changed(Some(worker));
        }
        // Moving Tokio's clock and freeing the worker are setup. Wall time measures
        // the actor's ready turn through the observed outcomes.
        let start = std::time::Instant::now();
        let (deadline_outcome, dispatch) = match (wake, due_offset_ms <= 0) {
            ("capacity", true) => {
                assert!(matches!(
                    reply.await.unwrap(),
                    Err(KvSchedulerError::DeadlineExceeded)
                ));
                let (id, receiver) = self.later.pop_front().unwrap();
                assert_eq!(
                    receiver.await.unwrap().unwrap().best_worker,
                    worker
                );
                self.active = id;
                ("expired", "oldest")
            }
            ("capacity", false) => {
                assert_eq!(reply.await.unwrap().unwrap().best_worker, worker);
                self.active = deadline_id;
                ("admitted", "deadline")
            }
            ("timer", true) => {
                assert!(matches!(
                    reply.await.unwrap(),
                    Err(KvSchedulerError::DeadlineExceeded)
                ));
                ("expired", "none")
            }
            ("timer", false) => {
                self.queue.admission_barrier().await.unwrap();
                assert_eq!(Instant::now(), release_at);
                assert!(matches!(
                    reply.try_recv(),
                    Err(tokio::sync::oneshot::error::TryRecvError::Empty)
                ));
                ("pending", "none")
            }
            _ => panic!("unknown wake source {wake}"),
        };
        let elapsed_ns = start.elapsed().as_nanos();

        // The barrier and bookkeeping stay outside the measured turn.
        self.queue.admission_barrier().await.unwrap();
        let after = self.queue.class_queue_stats(0).unwrap();
        assert_eq!(after.received_total, before.received_total + 1);
        assert_eq!(
            after.rejected_queue_size_exceeded_total,
            before.rejected_queue_size_exceeded_total
        );
        let outcome = serde_json::json!({
            "wake": wake,
            "lane": lane,
            "backlog": backlog,
            "deadlineOffsetMs": due_offset_ms,
            "deadlineOutcome": deadline_outcome,
            "dispatch": dispatch,
            "pending": after.pending_count,
            "pendingTokens": after.pending_isl_tokens,
            "newExpiryRejections": after.rejected_due_time_passed_total - before.rejected_due_time_passed_total,
        });
        (outcome, elapsed_ns)
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dyno_lean_admission_expiry_actor() {
    let mode =
        std::env::var("DYNO_LEAN_EXPIRY_ACTOR_MODE").unwrap_or_else(|_| "observe".to_owned());
    if mode == "observe" {
        let mut cases = Vec::new();
        for wake in ["timer", "capacity"] {
            for lane in ["shared", "exact"] {
                for backlog in [2, 9] {
                    for offset in [-1, 0, 1] {
                        let mut fixture = ExpiryActorFixture::new(backlog).await;
                        cases.push(fixture.step(wake, lane, offset, 0).await.0);
                    }
                }
            }
        }
        println!(
            "DYNO_LEAN_EXPIRY_ACTOR {}",
            serde_json::json!({"cases": cases})
        );
        return;
    }
    assert_eq!(mode, "bench");
    let wake = std::env::var("DYNO_LEAN_EXPIRY_ACTOR_WAKE").unwrap();
    let lane = std::env::var("DYNO_LEAN_EXPIRY_ACTOR_LANE").unwrap();
    let backlog = std::env::var("DYNO_LEAN_EXPIRY_ACTOR_BACKLOG")
        .unwrap()
        .parse()
        .unwrap();
    let iterations: usize = std::env::var("DYNO_LEAN_EXPIRY_ACTOR_ITERATIONS")
        .unwrap()
        .parse()
        .unwrap();
    let mut fixture = ExpiryActorFixture::new(backlog).await;
    let mut samples = Vec::with_capacity(iterations);
    let warmup = 8;
    for turn in 0..warmup + iterations {
        let (row, elapsed_ns) = fixture.step(&wake, &lane, 0, turn).await;
        assert_eq!(row["newExpiryRejections"], 1);
        if wake == "capacity" {
            assert_eq!(row["pending"], backlog - 1);
            fixture.enqueue_tail().await;
        } else {
            assert_eq!(row["pending"], backlog);
        }
        if turn >= warmup {
            samples.push(elapsed_ns);
        }
    }
    println!(
        "DYNO_LEAN_EXPIRY_ACTOR {}",
        serde_json::json!({"samplesNs": samples})
    );
}
