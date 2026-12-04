use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use dynamo_kv_hashing::multimodal::{BlockExtraInfo, BlockMmObjectInfo};
use dynamo_kv_hashing::routing::{
    BlockHashOptions, complete_block_count, compute_block_hash_for_seq,
    compute_block_hash_for_seq_with_seed, compute_seq_hash_for_tokens_with_seeds,
};
use dynamo_kv_hashing::{LocalBlockHash, SequenceHash, compute_salt_hash};
use serde_json::{Value, json};
use xxhash_rust::xxh3::xxh3_64_with_seed;

const BLOCK_SIZE: u32 = 16;
const KEYED_CHAIN_SEED: u64 = 1337;
const TOKEN_WORDS: [u32; 8] = [
    0x0000_0000,
    0x0102_0304,
    0x7fff_ffff,
    0x8000_0000,
    0x1122_3344,
    0xaabb_ccdd,
    0xffff_fffe,
    0xffff_ffff,
];

static COUNT_ALLOCATIONS: AtomicBool = AtomicBool::new(false);
static ALLOCATION_COUNT: AtomicUsize = AtomicUsize::new(0);

struct CountingAllocator;

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: forwarding the caller-provided layout to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: forwarding the caller-provided layout to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarding the original pointer and layout to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: forwarding the caller-provided pointer and layouts to the system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[derive(Clone, Copy)]
enum Shape {
    Text,
    Keyed,
    Eagle,
    Multimodal,
}

impl Shape {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "text" => Ok(Self::Text),
            "keyed" => Ok(Self::Keyed),
            "eagle" => Ok(Self::Eagle),
            "multimodal" => Ok(Self::Multimodal),
            _ => bail!("unknown shape {value:?}; expected text, keyed, eagle, or multimodal"),
        }
    }

    fn eagle(self) -> bool {
        matches!(self, Self::Eagle)
    }

    fn has_mm(self) -> bool {
        matches!(self, Self::Multimodal)
    }
}

struct BenchInput {
    shape: Shape,
    tokens: Vec<u32>,
    mm_infos: Option<Vec<Option<BlockExtraInfo>>>,
    keyed_block_seed: u64,
}

enum HashOutput {
    Blocks(Vec<LocalBlockHash>),
    Sequence(Vec<SequenceHash>),
}

fn keyed_block_seed() -> Result<u64> {
    Ok(compute_salt_hash(
        Some("dyno-lean-hash-bench-cache"),
        Some("dyno-lean-hash-bench-lora"),
    )?)
}

fn make_tokens(count: usize) -> Vec<u32> {
    (0..count)
        .map(|index| TOKEN_WORDS[index % TOKEN_WORDS.len()])
        .collect()
}

#[derive(Clone, Copy)]
enum MmPattern {
    None,
    Sparse,
    Empty,
    FirstLast,
}

fn mm_object(mm_hash: u64, block_index: usize, block_size: usize) -> BlockMmObjectInfo {
    let offset = (block_index.wrapping_mul(7).wrapping_add(3)) % block_size;
    BlockMmObjectInfo {
        mm_hash,
        offsets: vec![(offset, offset + 1)],
    }
}

fn put_mm_info(
    infos: &mut [Option<BlockExtraInfo>],
    block_index: usize,
    hashes: &[u64],
    block_size: usize,
) {
    infos[block_index] = Some(BlockExtraInfo {
        mm_objects: hashes
            .iter()
            .map(|&hash| mm_object(hash, block_index, block_size))
            .collect(),
    });
}

fn make_mm_infos(
    token_count: usize,
    block_size: u32,
    eagle: bool,
    pattern: MmPattern,
) -> Vec<Option<BlockExtraInfo>> {
    let count = complete_block_count(token_count, block_size, eagle);
    let mut infos = vec![None; count];
    let size = block_size as usize;
    if size == 0 || count == 0 {
        return infos;
    }

    match pattern {
        MmPattern::None => {}
        MmPattern::Sparse => {
            put_mm_info(&mut infos, 0, &[u64::MAX, 0, 0], size);
            if count > 2 {
                put_mm_info(&mut infos, count - 1, &[0x8000_0000_0000_0001], size);
            }
        }
        MmPattern::Empty => {
            infos[0] = Some(BlockExtraInfo { mm_objects: vec![] });
            if count > 1 {
                infos[count - 1] = Some(BlockExtraInfo { mm_objects: vec![] });
            }
        }
        MmPattern::FirstLast => {
            put_mm_info(&mut infos, 0, &[u64::MAX, 0x0102_0304_0506_0708], size);
            if count > 1 {
                put_mm_info(
                    &mut infos,
                    count - 1,
                    &[u64::MAX, 0, 0x8000_0000_0000_0000],
                    size,
                );
            }
        }
    }

    infos
}

fn block_options(input: &BenchInput) -> BlockHashOptions<'_> {
    BlockHashOptions {
        block_mm_infos: input.mm_infos.as_deref(),
        is_eagle: Some(input.shape.eagle()),
        ..BlockHashOptions::default()
    }
}

fn stable_checksum(hashes: impl IntoIterator<Item = u64>) -> u64 {
    let mut checksum = 0xcbf2_9ce4_8422_2325_u64;
    let mut count = 0_u64;
    for hash in hashes {
        checksum = (checksum ^ hash).wrapping_mul(0x0000_0100_0000_01b3);
        count += 1;
    }
    checksum ^ count.rotate_left(17)
}

#[inline(never)]
fn hash_once(input: &BenchInput) -> HashOutput {
    let tokens = black_box(&input.tokens);
    let options = black_box(block_options(input));
    match input.shape {
        Shape::Keyed => {
            let sequences = compute_seq_hash_for_tokens_with_seeds(
                tokens,
                BLOCK_SIZE,
                options,
                input.keyed_block_seed,
                KEYED_CHAIN_SEED,
            );
            HashOutput::Sequence(sequences)
        }
        Shape::Text | Shape::Eagle | Shape::Multimodal => {
            let blocks = compute_block_hash_for_seq(tokens, BLOCK_SIZE, options);
            HashOutput::Blocks(blocks)
        }
    }
}

fn output_checksum(output: &HashOutput) -> u64 {
    match output {
        HashOutput::Blocks(blocks) => stable_checksum(blocks.iter().map(|hash| hash.0)),
        HashOutput::Sequence(sequences) => stable_checksum(sequences.iter().copied()),
    }
}

struct CountGuard;

impl Drop for CountGuard {
    fn drop(&mut self) {
        COUNT_ALLOCATIONS.store(false, Ordering::SeqCst);
    }
}

fn count_one_operation(input: &BenchInput) -> usize {
    COUNT_ALLOCATIONS.store(false, Ordering::SeqCst);
    ALLOCATION_COUNT.store(0, Ordering::SeqCst);
    COUNT_ALLOCATIONS.store(true, Ordering::SeqCst);
    let guard = CountGuard;
    black_box(hash_once(input));
    drop(guard);
    ALLOCATION_COUNT.load(Ordering::SeqCst)
}

fn bench(shape_name: &str, token_count: usize, iterations: usize) -> Result<Value> {
    if iterations == 0 {
        bail!("iterations must be positive");
    }
    let shape = Shape::parse(shape_name)?;
    let tokens = make_tokens(token_count);
    let mm_infos = shape
        .has_mm()
        .then(|| make_mm_infos(token_count, BLOCK_SIZE, shape.eagle(), MmPattern::FirstLast));
    let input = BenchInput {
        shape,
        tokens,
        mm_infos,
        keyed_block_seed: keyed_block_seed()?,
    };

    let allocations_per_operation = count_one_operation(&input);
    let checksum = output_checksum(&hash_once(&input));
    let start = Instant::now();
    for _ in 0..iterations {
        black_box(hash_once(&input));
    }
    let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;

    Ok(json!({
        "elapsedNs": elapsed_ns,
        "iterations": iterations,
        "checksum": black_box(checksum),
        "allocationsPerOperation": allocations_per_operation,
    }))
}

struct ObserveCase {
    token_count: usize,
    block_size: u32,
    eagle: bool,
    mm: MmPattern,
}

fn observe_corpus() -> Vec<ObserveCase> {
    vec![
        ObserveCase {
            token_count: 17,
            block_size: 0,
            eagle: false,
            mm: MmPattern::None,
        },
        ObserveCase {
            token_count: 15,
            block_size: BLOCK_SIZE,
            eagle: false,
            mm: MmPattern::None,
        },
        ObserveCase {
            token_count: 16,
            block_size: BLOCK_SIZE,
            eagle: false,
            mm: MmPattern::None,
        },
        ObserveCase {
            token_count: 65,
            block_size: BLOCK_SIZE,
            eagle: false,
            mm: MmPattern::None,
        },
        ObserveCase {
            token_count: 16,
            block_size: BLOCK_SIZE,
            eagle: true,
            mm: MmPattern::None,
        },
        ObserveCase {
            token_count: 17,
            block_size: BLOCK_SIZE,
            eagle: true,
            mm: MmPattern::None,
        },
        ObserveCase {
            token_count: 49,
            block_size: BLOCK_SIZE,
            eagle: true,
            mm: MmPattern::None,
        },
        ObserveCase {
            token_count: 64,
            block_size: BLOCK_SIZE,
            eagle: false,
            mm: MmPattern::Sparse,
        },
        ObserveCase {
            token_count: 32,
            block_size: BLOCK_SIZE,
            eagle: false,
            mm: MmPattern::Empty,
        },
    ]
}

fn options_for_observe<'a>(
    mm_infos: &'a [Option<BlockExtraInfo>],
    include_mm: bool,
    eagle: bool,
) -> BlockHashOptions<'a> {
    BlockHashOptions {
        block_mm_infos: include_mm.then_some(mm_infos),
        is_eagle: Some(eagle),
        ..BlockHashOptions::default()
    }
}

fn reference_blocks(
    tokens: &[u32],
    block_size: u32,
    eagle: bool,
    mm_infos: &[Option<BlockExtraInfo>],
    block_seed: u64,
) -> Vec<u64> {
    if block_size == 0 {
        return Vec::new();
    }

    let stride = block_size as usize;
    let window = stride + usize::from(eagle);
    let count = complete_block_count(tokens.len(), block_size, eagle);
    let mut hashes = Vec::with_capacity(count);
    let mut bytes = Vec::with_capacity(window * std::mem::size_of::<u32>() + 32);

    for (block_index, chunk) in tokens.windows(window).step_by(stride).enumerate() {
        bytes.clear();
        for token in chunk {
            bytes.extend_from_slice(&token.to_le_bytes());
        }

        if let Some(Some(info)) = mm_infos.get(block_index) {
            let mut mm_hashes: Vec<_> = info
                .mm_objects
                .iter()
                .map(|object| object.mm_hash)
                .collect();
            mm_hashes.sort_unstable();
            for mm_hash in mm_hashes {
                bytes.extend_from_slice(&mm_hash.to_le_bytes());
            }
        }

        hashes.push(xxh3_64_with_seed(&bytes, block_seed));
    }

    hashes
}

fn reference_sequences(blocks: &[u64], chain_seed: u64) -> Vec<u64> {
    let mut sequences = Vec::with_capacity(blocks.len());
    if let Some((&first, rest)) = blocks.split_first() {
        sequences.push(first);
        for &block in rest {
            let parent = *sequences
                .last()
                .expect("the first sequence hash is present");
            let mut bytes = [0_u8; 16];
            bytes[..8].copy_from_slice(&parent.to_le_bytes());
            bytes[8..].copy_from_slice(&block.to_le_bytes());
            sequences.push(xxh3_64_with_seed(&bytes, chain_seed));
        }
    }
    sequences
}

fn observe() -> Result<Value> {
    let block_seed = keyed_block_seed()?;
    let mut cases = Vec::new();
    for case in observe_corpus() {
        let tokens = make_tokens(case.token_count);
        let mm_infos = make_mm_infos(case.token_count, case.block_size, case.eagle, case.mm);
        let options =
            options_for_observe(&mm_infos, !matches!(case.mm, MmPattern::None), case.eagle);
        let blocks: Vec<u64> =
            compute_block_hash_for_seq_with_seed(&tokens, case.block_size, options, block_seed)
                .into_iter()
                .map(|hash| hash.0)
                .collect();
        let sequences: Vec<u64> = compute_seq_hash_for_tokens_with_seeds(
            &tokens,
            case.block_size,
            options,
            block_seed,
            KEYED_CHAIN_SEED,
        );
        let expected_blocks =
            reference_blocks(&tokens, case.block_size, case.eagle, &mm_infos, block_seed);
        let expected_sequences = reference_sequences(&expected_blocks, KEYED_CHAIN_SEED);

        cases.push(json!({
            "tokenCount": case.token_count,
            "blockSize": case.block_size,
            "eagle": case.eagle,
            "blocks": blocks,
            "sequence": sequences,
            "referenceBlocks": expected_blocks,
            "referenceSequence": expected_sequences,
        }));
    }
    Ok(json!({ "cases": cases }))
}

fn parse_usize(value: &str, name: &str) -> Result<usize> {
    value
        .parse::<usize>()
        .with_context(|| format!("{name} must be a non-negative integer"))
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let output = match args.as_slice() {
        [mode] if mode == "--observe" => observe()?,
        [mode, shape, tokens, iterations] if mode == "--bench" => bench(
            shape,
            parse_usize(tokens, "tokens")?,
            parse_usize(iterations, "iterations")?,
        )?,
        _ => bail!(
            "usage: request-hash --observe | --bench <text|keyed|eagle|multimodal> <tokens> <iterations>"
        ),
    };
    println!("{output}");
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:#}");
        std::process::exit(2);
    }
}
