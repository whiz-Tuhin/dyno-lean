use std::hint::black_box;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

include!(concat!(env!("OUT_DIR"), "/softmax_sample_index.rs"));

fn raw_weights(costs: &[f64], temperature: f64) -> Vec<f64> {
    assert!(!costs.is_empty());

    let (min_cost, max_cost) = costs
        .iter()
        .map(|cost| *cost)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), cost| {
            (lo.min(cost), hi.max(cost))
        });

    let mut weights = Vec::with_capacity(costs.len());
    if min_cost == max_cost {
        weights.resize(costs.len(), 1.0 / costs.len() as f64);
    } else {
        let range = max_cost - min_cost;
        let magnitude = if range.is_finite() {
            1.0
        } else {
            min_cost.abs().max(max_cost.abs())
        };
        let min_normalized = min_cost / magnitude;
        let scale = -1.0 / ((max_cost / magnitude - min_normalized) * temperature);
        let max_scaled = min_normalized * scale;
        weights.extend(
            costs
                .iter()
                .map(|cost| (*cost / magnitude * scale - max_scaled).exp()),
        );
    }
    weights
}

fn sample_at_boundary(weights: &[f64], boundary_row: usize) -> f64 {
    let mut probabilities = weights.to_vec();
    let sum: f64 = probabilities.iter().sum();
    for probability in probabilities.iter_mut() {
        *probability /= sum;
    }

    let mut cumulative = 0.0;
    for (row, probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if row == boundary_row {
            return cumulative;
        }
    }
    unreachable!("requested boundary row is out of range")
}

fn observation_case(costs: &[f64], temperature: f64, sample: f64) -> Value {
    let weights = raw_weights(costs, temperature);
    let mut probabilities = Vec::with_capacity(costs.len());
    let selected =
        softmax_sample_index(costs, |cost| *cost, temperature, sample, &mut probabilities);

    json!({
        "weights": weights.iter().map(|weight| weight.to_bits()).collect::<Vec<_>>(),
        "sample": sample.to_bits(),
        "selected": selected,
    })
}

fn observe() -> Value {
    let mut cases = Vec::with_capacity(10);

    cases.push(observation_case(&[2.0, 2.0, 2.0, 2.0], 1.0, 0.5));
    cases.push(observation_case(&[0.0, 0.5, 1.5, 3.5], 0.5, 0.5));

    let ordinary_costs = [0.0, 1.0, 2.0, 3.0, 4.0];
    cases.push(observation_case(&ordinary_costs, 1.0, 0.01));
    cases.push(observation_case(&ordinary_costs, 1.0, 0.99));

    let boundary_costs = [0.0, 1.0, 2.0];
    let boundary_weights = raw_weights(&boundary_costs, 1.0);
    cases.push(observation_case(
        &boundary_costs,
        1.0,
        sample_at_boundary(&boundary_weights, 0),
    ));
    cases.push(observation_case(
        &boundary_costs,
        1.0,
        sample_at_boundary(&boundary_weights, 1),
    ));

    // All costs are finite, but max_cost - min_cost overflows. The source function
    // normalizes by the largest magnitude before calculating the nonuniform weights.
    let extremes = [-f64::MAX, -f64::MAX / 2.0, f64::MAX / 2.0, f64::MAX];
    cases.push(observation_case(&extremes, 1.0, 0.9));

    cases.push(observation_case(&[0.0, 1.0], 1.0e-308, 0.5));
    cases.push(observation_case(&[42.0], 1.0, 0.314));

    // After the source function's second normalization, nine equal rows have a
    // final cumulative value below this valid finite draw, so it uses the
    // final-row fallback.
    let fallback_draw = f64::from_bits(1.0f64.to_bits() - 2);
    cases.push(observation_case(&[5.0; 9], 1.0, fallback_draw));

    json!({ "cases": cases })
}

#[derive(Clone, Copy)]
enum Shape {
    Early,
    Middle,
    Late,
    Uniform,
}

impl Shape {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "early" => Ok(Self::Early),
            "middle" => Ok(Self::Middle),
            "late" => Ok(Self::Late),
            "uniform" => Ok(Self::Uniform),
            _ => bail!("unknown shape {value:?}; expected early, middle, late, or uniform"),
        }
    }

    fn inputs(self, worker_count: usize) -> Result<(Vec<f64>, f64, f64)> {
        let mut costs = Vec::new();
        costs
            .try_reserve_exact(worker_count)
            .context("could not allocate picker costs")?;

        let sample = match self {
            Self::Early => 0.1,
            Self::Middle | Self::Uniform => 0.5,
            Self::Late => 0.9,
        };
        if matches!(self, Self::Uniform) {
            costs.resize(worker_count, 0.0);
        } else {
            for row in 0..worker_count {
                let cost = if worker_count == 1 {
                    0.0
                } else {
                    row as f64 / (worker_count - 1) as f64
                };
                costs.push(cost);
            }
        }
        Ok((costs, 0.5, sample))
    }
}

fn update_checksum(checksum: u64, selected: usize) -> u64 {
    checksum
        .rotate_left(9)
        .wrapping_add(selected as u64 ^ 0x9e37_79b9_7f4a_7c15)
}

fn bench(shape: Shape, worker_count: usize, iterations: usize) -> Result<Value> {
    if !(1..=1_000_000).contains(&worker_count) || iterations == 0 {
        bail!("expected 1–1,000,000 workers and positive iterations");
    }

    let (costs, temperature, sample) = shape.inputs(worker_count)?;
    let mut probabilities = Vec::new();
    probabilities
        .try_reserve_exact(worker_count)
        .context("could not allocate reusable picker probabilities")?;

    // Warm the reusable vector and the sampling path before measuring.
    let warm_choice = softmax_sample_index(
        &costs,
        |cost| *cost,
        temperature,
        sample,
        &mut probabilities,
    );
    black_box(warm_choice);

    let started = Instant::now();
    for _ in 0..iterations {
        let selected = softmax_sample_index(
            black_box(costs.as_slice()),
            |cost| *cost,
            black_box(temperature),
            black_box(sample),
            &mut probabilities,
        );
        black_box(selected);
    }
    let elapsed_ns = started.elapsed().as_nanos();

    // Inputs and the draw are fixed, so every invocation has this exact choice.
    // Fold the repeated choices after timing to keep checksum work out of elapsedNs.
    let selected = softmax_sample_index(
        &costs,
        |cost| *cost,
        temperature,
        sample,
        &mut probabilities,
    );
    if selected != warm_choice {
        bail!("fixed picker input produced inconsistent choices");
    }
    let checksum = (0..iterations).fold(0xcbf2_9ce4_8422_2325, |sum, _| {
        update_checksum(sum, selected)
    });

    Ok(json!({
        "elapsedNs": elapsed_ns,
        "iterations": iterations,
        "checksum": checksum,
    }))
}

fn run() -> Result<Value> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode] if mode == "--observe" => Ok(observe()),
        [mode, shape, workers, iterations] if mode == "--bench" => bench(
            Shape::parse(shape)?,
            workers
                .parse::<usize>()
                .with_context(|| format!("invalid worker count {workers:?}"))?,
            iterations
                .parse::<usize>()
                .with_context(|| format!("invalid iteration count {iterations:?}"))?,
        ),
        _ => bail!(
            "usage: worker-picker --observe | --bench <early|middle|late|uniform> <workerCount> <iterations>"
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
