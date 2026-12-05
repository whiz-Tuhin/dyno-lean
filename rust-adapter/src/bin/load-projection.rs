#[path = "../allocation_count.rs"]
mod allocation_count;

use std::hint::black_box;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_slot_tracker::{
    ActiveSequencesMultiWorker, NoopSequencePublisher, SequenceRequest, WorkerDpRange,
    WorkerLoadProjection,
};
use serde_json::{Value, json};

type Tracker = ActiveSequencesMultiWorker<NoopSequencePublisher>;

struct Prompt {
    id: String,
    worker: WorkerWithDpRank,
    sequence: Vec<u64>,
}

fn book(tracker: &Tracker, prompt: &Prompt, now: Instant) -> Result<()> {
    tracker.add_request_if_registered(
        SequenceRequest {
            request_id: prompt.id.clone(),
            token_sequence: Some(prompt.sequence.clone()),
            track_prefill_tokens: false,
            expected_output_tokens: None,
            prefill_load_hint: None,
            worker: prompt.worker,
        },
        now.into(),
    )?;
    Ok(())
}

fn observed_rows(
    rows: impl IntoIterator<Item = (WorkerWithDpRank, WorkerLoadProjection)>,
    query_len: usize,
) -> Vec<Value> {
    let mut rows: Vec<_> = rows.into_iter().collect();
    rows.sort_unstable_by_key(|(worker, _)| (worker.worker_id, worker.dp_rank));
    rows.into_iter()
        .map(|(worker, load)| {
            json!({
                "workerId": worker.worker_id, "rank": worker.dp_rank,
                "overlapBlocks": query_len.saturating_sub(load.additional_active_blocks),
                "additionalActiveBlocks": load.additional_active_blocks,
                "activePrefillTokens": load.active_prefill_tokens,
                "activeDecodeBlocks": load.active_decode_blocks,
                "activeRequests": load.active_requests,
            })
        })
        .collect()
}

fn observation(
    ranks: &[WorkerWithDpRank],
    prompts: &[Prompt],
    query: Option<&[u64]>,
    rows: Vec<Value>,
) -> Value {
    let registered_ranks: Vec<_> = ranks
        .iter()
        .map(|worker| json!({"workerId": worker.worker_id, "rank": worker.dp_rank}))
        .collect();
    let active_prompts: Vec<_> = prompts
        .iter()
        .map(|prompt| {
            json!({
                "workerId": prompt.worker.worker_id, "rank": prompt.worker.dp_rank,
                "sequence": prompt.sequence,
            })
        })
        .collect();
    json!({
        "registeredRanks": registered_ranks, "activePrompts": active_prompts,
        "query": query, "projections": rows,
    })
}

fn observe() -> Result<Value> {
    let tracker = Tracker::new_without_expiry(
        NoopSequencePublisher,
        16,
        [(1, (0, 2)), (2, (3, 1)), (3, (0, 1))].into(),
        false,
        0,
        "dyno-lean",
    );
    let now = Instant::now();
    let mut ranks = vec![
        WorkerWithDpRank::new(1, 0),
        WorkerWithDpRank::new(1, 1),
        WorkerWithDpRank::new(2, 3),
        WorkerWithDpRank::new(3, 0),
    ];
    let mut active = Vec::new();
    let mut cases = Vec::new();
    let mut projections = Default::default();
    let mut capture = |ranks: &[WorkerWithDpRank], active: &[Prompt], query: Option<&[u64]>| {
        tracker.project_worker_loads_into(query, now.into(), &mut projections, None);
        let rows = observed_rows(
            projections.iter().map(|(&worker, &load)| (worker, load)),
            query.map_or(0, <[u64]>::len),
        );
        cases.push(observation(ranks, active, query, rows));
    };

    capture(&ranks, &active, None);
    capture(&ranks, &active, Some(&[11, 22, 33]));
    for (index, (rank_index, sequence)) in [
        (0, vec![11, 22, 33, 44, 55, 66]),
        (0, vec![11, 22, 33, 44, 55, 66]),
        (0, vec![11, 22, 93]),
        (1, vec![11, 22, 33]),
        (2, vec![11, 24, 34, 45]),
        (2, vec![91]),
        (3, vec![]),
        (3, vec![11, 22, 33, 44, 95, 96]),
    ]
    .into_iter()
    .enumerate()
    {
        let prompt = Prompt {
            id: format!("prompt-{index}"),
            worker: ranks[rank_index],
            sequence,
        };
        book(&tracker, &prompt, now)?;
        active.push(prompt);
        capture(&ranks, &active, Some(&[11, 22, 33, 44, 55, 66, 77]));
    }

    for query in [
        vec![],
        vec![91],
        vec![1, 12, 13],
        vec![11],
        vec![11, 23, 35, 46],
        vec![11, 22, 93],
        vec![11, 22, 33, 44, 95, 96, 99],
    ] {
        capture(&ranks, &active, Some(&query));
    }
    for index in [0, 0, 2] {
        let prompt = active.remove(index);
        tracker.free(&prompt.id, now.into())?;
        capture(&ranks, &active, Some(&[11, 22, 33, 44, 55, 66]));
    }

    // Replace a worker while preserving map cardinality to exercise caller-storage reuse.
    tracker.unregister_worker(2)?;
    tracker.register_worker(WorkerDpRange::new(4, 2, 1))?;
    ranks[2] = WorkerWithDpRank::new(4, 2);
    active.retain(|prompt| prompt.worker.worker_id != 2);
    capture(&ranks, &active, Some(&[11, 24, 34, 45]));
    for prompt in active.drain(..) {
        tracker.free(&prompt.id, now.into())?;
    }
    capture(&ranks, &active, Some(&[11, 22, 33, 44, 55, 66]));
    Ok(json!({"cases": cases}))
}

fn benchmark_route(shape: &str, rank_count: usize, iterations: usize) -> Result<Value> {
    if !(1..=1024).contains(&rank_count) || iterations == 0 {
        bail!("expected 1–1,024 ranks and positive iterations");
    }
    let rank_count = u64::try_from(rank_count)?;
    let tracker = Tracker::new_without_expiry(
        NoopSequencePublisher,
        16,
        (0..rank_count).map(|id| (id + 1, (0, 1))).collect(),
        false,
        0,
        "dyno-lean",
    );
    let query: Vec<u64> = (1..=32).collect();
    let now = Instant::now();
    for id in 0..rank_count {
        let mut sequence = query.clone();
        match shape {
            "all-match" | "empty" => {}
            "miss" => sequence.iter_mut().for_each(|hash| *hash += 900),
            "deep-narrowing" => sequence.truncate((id as usize % 31) + 1),
            // A full edge exists before the other ranks end at its interior depths.
            "interior-cutoffs" if id == 0 => {}
            "interior-cutoffs" => sequence.truncate(((id as usize - 1) % 31) + 1),
            "sparse-match" if id % 8 == 0 => {}
            "sparse-match" => sequence.iter_mut().for_each(|hash| *hash += 900),
            _ => bail!("unknown projection shape {shape:?}"),
        }
        book(
            &tracker,
            &Prompt {
                id: format!("bench-{id}"),
                worker: WorkerWithDpRank::new(id + 1, 0),
                sequence,
            },
            now,
        )?;
    }

    let query = (shape != "empty").then_some(query.as_slice());
    let mut projections = Default::default();
    tracker.project_worker_loads_into(query, now.into(), &mut projections, None);
    let allocations = allocation_count::count_allocations(|| {
        black_box(tracker.project_worker_loads_into(query, now.into(), &mut projections, None));
    });
    let start = Instant::now();
    for _ in 0..iterations {
        black_box(tracker.project_worker_loads_into(
            black_box(query),
            now.into(),
            &mut projections,
            None,
        ));
    }
    let elapsed_ns = u64::try_from(start.elapsed().as_nanos())?;
    let mut checksum = 0_u64;
    for worker_id in 1..=rank_count {
        let worker = WorkerWithDpRank::new(worker_id, 0);
        let load = projections.get(&worker).context("missing projected rank")?;
        for value in [
            load.active_prefill_tokens,
            load.active_decode_blocks,
            load.active_requests,
            load.additional_active_blocks,
        ] {
            checksum = checksum.rotate_left(7).wrapping_add(value as u64);
        }
    }

    Ok(json!({
        "elapsedNs": elapsed_ns,
        "iterations": iterations,
        "checksum": checksum,
        "allocationsPerOperation": allocations,
    }))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let report = match args.as_slice() {
        [mode] if mode == "--observe" => observe()?,
        [mode, shape, ranks, iterations] if mode == "--bench" => {
            benchmark_route(shape, ranks.parse()?, iterations.parse()?)?
        }
        _ => bail!("usage: load-projection --observe | --bench <shape> <ranks> <iterations>"),
    };
    println!("{report}");
    Ok(())
}
