use std::hint::black_box;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use dynamo_kv_hints::{
    KvTransferScope, KvTransferSourceChoice, KvTransferSourceSummary, ResolvedTransferSource,
    WorkerKvTransferKeys,
};
use dynamo_kv_indexer::KvTransferCandidateSource;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use serde_json::{Value, json};

const WORKER_TYPE: u64 = 7;
const BATCH_SIZE: usize = 8;

#[derive(Clone, Copy)]
struct SourceSpec {
    id: u64,
    start: usize,
    end: usize,
}

impl SourceSpec {
    const fn new(id: u64, start: usize, end: usize) -> Self {
        Self { id, start, end }
    }

    fn resolve(self) -> ResolvedTransferSource {
        ResolvedTransferSource {
            source: KvTransferCandidateSource::Worker(WorkerWithDpRank::from_worker_id(self.id)),
            start: self.start,
            prefix_blocks: self.end,
            worker_type: WORKER_TYPE,
            attachment: None,
            topology: Vec::new(),
        }
    }
}

fn target() -> dynamo_kv_hints::KvTransferTarget {
    WorkerKvTransferKeys::from_parts(Some(WORKER_TYPE), Vec::new(), Vec::new(), None, false)
        .target()
        .expect("the benchmark target has a worker type")
}

fn choice_key(choice: Option<KvTransferSourceChoice>) -> Result<Option<(u64, usize)>> {
    choice
        .map(|choice| match choice.source {
            KvTransferCandidateSource::Worker(worker) => {
                Ok((worker.worker_id, choice.prefix_blocks))
            }
            KvTransferCandidateSource::CacheOwner(_) => {
                bail!("the generated transfer corpus contains a cache-owner source")
            }
        })
        .transpose()
}

fn observe_corpus() -> Vec<(Vec<SourceSpec>, Vec<usize>)> {
    vec![
        (vec![], vec![0, 1, 5]),
        (
            vec![
                SourceSpec::new(0, 0, 5),
                SourceSpec::new(1, 0, 8),
                SourceSpec::new(2, 0, 8),
                SourceSpec::new(3, 0, 3),
            ],
            vec![0, 1, 3, 5, 7, 8],
        ),
        (
            vec![
                SourceSpec::new(0, 3, 9),
                SourceSpec::new(1, 0, 4),
                SourceSpec::new(2, 2, 7),
                SourceSpec::new(3, 3, 9),
                SourceSpec::new(4, 0, 7),
                SourceSpec::new(5, 5, 10),
                SourceSpec::new(6, 1, 4),
            ],
            vec![0, 1, 2, 3, 4, 5, 9, 10],
        ),
        (
            vec![
                SourceSpec::new(5, 0, 8),
                SourceSpec::new(2, 1, 8),
                SourceSpec::new(3, 4, 8),
                SourceSpec::new(0, 0, 8),
                SourceSpec::new(1, 2, 8),
            ],
            vec![0, 1, 2, 4, 7, 8],
        ),
        (
            vec![
                SourceSpec::new(3, 5, 9),
                SourceSpec::new(0, 2, 5),
                SourceSpec::new(4, 7, 11),
                SourceSpec::new(1, 2, 5),
                SourceSpec::new(2, 5, 8),
            ],
            vec![0, 1, 2, 4, 5, 6, 7, 8, 9, 11],
        ),
    ]
}

fn observe() -> Result<Value> {
    let worker = WorkerWithDpRank::new(u64::MAX, 0);
    let target = target();
    let mut cases = Vec::new();

    for (specs, local_prefixes) in observe_corpus() {
        let sources = specs.iter().copied().map(SourceSpec::resolve);
        let summary = KvTransferSourceSummary::new(sources, KvTransferScope::all());
        let mut answers = Vec::with_capacity(local_prefixes.len());

        for local_prefix in local_prefixes {
            let selected = choice_key(summary.source_for(worker, target, local_prefix))?;
            let (selected_id, prefix_blocks) = selected
                .map(|(id, prefix)| (Some(id), Some(prefix)))
                .unwrap_or((None, None));
            answers.push(json!({
                "localPrefix": local_prefix,
                "selected": selected_id,
                "prefixBlocks": prefix_blocks,
            }));
        }

        let sources_json: Vec<_> = specs
            .into_iter()
            .map(|source| {
                json!({
                    "id": source.id,
                    "start": source.start,
                    "end": source.end,
                })
            })
            .collect();
        cases.push(json!({ "sources": sources_json, "answers": answers }));
    }

    Ok(json!({ "cases": cases }))
}

#[derive(Clone, Copy)]
enum Shape {
    Roots,
    Mixed,
    RootsFirst,
    Continuations,
}

impl Shape {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "roots" => Ok(Self::Roots),
            "mixed" => Ok(Self::Mixed),
            "roots-first" => Ok(Self::RootsFirst),
            "continuations" => Ok(Self::Continuations),
            _ => bail!(
                "unknown shape {value:?}; expected roots, mixed, roots-first, or continuations"
            ),
        }
    }

    fn local_prefix(self, sources: usize) -> usize {
        match self {
            Self::Roots => sources / 2,
            Self::Mixed | Self::RootsFirst => sources / 4,
            Self::Continuations => (sources / 2).max(1),
        }
    }
}

struct Fixture {
    sources: Vec<ResolvedTransferSource>,
    expected: Option<(u64, usize)>,
}

fn bench_specs(shape: Shape, source_count: usize) -> Result<Vec<SourceSpec>> {
    let mut specs = Vec::new();
    specs
        .try_reserve_exact(source_count)
        .context("could not allocate source fixtures")?;

    if matches!(shape, Shape::Roots) {
        for id in 0..source_count {
            let end = source_count.saturating_add(64).saturating_add(id % 17);
            specs.push(SourceSpec::new(id as u64, 0, end));
        }
        return Ok(specs);
    }

    if matches!(shape, Shape::Continuations) {
        for id in 0..source_count {
            specs.push(continuation_spec(id, source_count, 0));
        }
        return Ok(specs);
    }

    let root_count = source_count - source_count / 5;
    let mut roots = Vec::new();
    let mut continuations = Vec::new();
    roots
        .try_reserve_exact(root_count)
        .context("could not allocate root fixtures")?;
    continuations
        .try_reserve_exact(source_count - root_count)
        .context("could not allocate continuation fixtures")?;

    for id in 0..root_count {
        let end = (source_count / 2).saturating_add(8).saturating_add(id % 17);
        roots.push(SourceSpec::new(id as u64, 0, end));
    }
    for id in root_count..source_count {
        continuations.push(continuation_spec(id, source_count, source_count / 2));
    }

    if matches!(shape, Shape::RootsFirst) {
        specs.extend(roots);
        specs.extend(continuations);
    } else {
        let mut root_index = 0;
        let mut continuation_index = 0;
        while root_index < roots.len() || continuation_index < continuations.len() {
            for _ in 0..4 {
                if let Some(root) = roots.get(root_index) {
                    specs.push(*root);
                    root_index += 1;
                }
            }
            if let Some(continuation) = continuations.get(continuation_index) {
                specs.push(*continuation);
                continuation_index += 1;
            }
        }
    }

    Ok(specs)
}

fn continuation_spec(id: usize, source_count: usize, extension: usize) -> SourceSpec {
    let max_start = source_count.max(1);
    let start = 1 + id
        .wrapping_mul(37)
        .wrapping_add(source_count.wrapping_mul(11))
        % max_start;
    let end = start.saturating_add(1 + id % 17).saturating_add(extension);
    SourceSpec::new(id as u64, start, end)
}

fn expected_choice(specs: &[SourceSpec], local_prefix: usize) -> Option<(u64, usize)> {
    let mut best: Option<SourceSpec> = None;
    for source in specs {
        if source.start > local_prefix || source.end <= local_prefix {
            continue;
        }
        let outranks = best.is_none_or(|other| {
            source.end > other.end || (source.end == other.end && source.id < other.id)
        });
        if outranks {
            best = Some(*source);
        }
    }
    best.map(|source| (source.id, source.end))
}

fn fixture(specs: &[SourceSpec], expected: Option<(u64, usize)>) -> Result<Fixture> {
    let mut sources = Vec::new();
    sources
        .try_reserve_exact(specs.len())
        .context("could not allocate resolved source fixtures")?;
    sources.extend(specs.iter().copied().map(SourceSpec::resolve));
    Ok(Fixture { sources, expected })
}

fn add_to_checksum(checksum: &mut u64, choice: Option<(u64, usize)>) {
    let value = match choice {
        Some((id, prefix_blocks)) => id
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(prefix_blocks as u64),
        None => u64::MAX,
    };
    *checksum = checksum.rotate_left(13) ^ value;
}

fn bench(shape: Shape, source_count: usize, iterations: usize) -> Result<Value> {
    let local_prefix = shape.local_prefix(source_count);
    let specs = bench_specs(shape, source_count)?;
    let expected_choice = expected_choice(&specs, local_prefix);
    let worker = WorkerWithDpRank::new(u64::MAX, 0);
    let target = target();
    let mut elapsed_ns = 0_u128;
    let mut checksum = 0_u64;
    let mut remaining = iterations;

    while remaining > 0 {
        let batch_len = remaining.min(BATCH_SIZE);
        let mut inputs = Vec::with_capacity(batch_len);
        let mut expected = Vec::with_capacity(batch_len);
        for _ in 0..batch_len {
            let fixture = fixture(&specs, expected_choice)?;
            inputs.push(fixture.sources);
            expected.push(fixture.expected);
        }
        let scopes: Vec<_> = (0..batch_len).map(|_| KvTransferScope::all()).collect();
        let mut input_iter = inputs.into_iter();
        let mut scope_iter = scopes.into_iter();
        let mut summaries = Vec::with_capacity(batch_len);

        let started = Instant::now();
        while let Some(sources) = input_iter.next() {
            let scope = scope_iter.next().context("missing source summary scope")?;
            let summary = KvTransferSourceSummary::new(sources, scope);
            summaries.push(black_box(summary));
        }
        elapsed_ns = elapsed_ns.saturating_add(started.elapsed().as_nanos());
        black_box(&summaries);
        drop(input_iter);
        drop(scope_iter);

        for (summary, expected_choice) in summaries.iter().zip(expected) {
            let actual = choice_key(summary.source_for(worker, target, local_prefix))?;
            if actual != expected_choice {
                bail!(
                    "summary query mismatch at local prefix {local_prefix}: expected {expected_choice:?}, got {actual:?}"
                );
            }
            add_to_checksum(&mut checksum, actual);
        }
        drop(summaries);
        remaining -= batch_len;
    }

    Ok(json!({
        "elapsedNs": elapsed_ns,
        "iterations": iterations,
        "checksum": checksum,
    }))
}

fn run() -> Result<Value> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode] if mode == "--observe" => observe(),
        [mode, shape, sources, iterations] if mode == "--bench" => {
            let shape = Shape::parse(shape)?;
            let sources = sources
                .parse::<usize>()
                .with_context(|| format!("invalid source count {sources:?}"))?;
            let iterations_u64 = iterations
                .parse::<u64>()
                .with_context(|| format!("invalid iteration count {iterations:?}"))?;
            let iterations = usize::try_from(iterations_u64)
                .context("iteration count does not fit this platform")?;
            bench(shape, sources, iterations)
        }
        _ => bail!(
            "usage: transfer-summary --observe | --bench <roots|mixed|roots-first|continuations> <sources> <iterations>"
        ),
    }
}

fn main() {
    match run().and_then(|value| Ok(serde_json::to_string(&value)?)) {
        Ok(output) => println!("{output}"),
        Err(error) => {
            eprintln!("{error:#}");
            std::process::exit(2);
        }
    }
}
