//! `classifier`: whether the best token can be found without scoring every
//! token in binary64.
//!
//! The plan it measures: score every token in integers, with a bound
//! proved on how far each integer score can be from the score binary64
//! computes; keep the tokens whose bound reaches the best lower bound; and
//! score only those in binary64. The best of them is binary64's best.
//!
//! With the embedding's weights `w_ti` and the final normalised stream
//! `x_i` (binary64), the score binary64 computes is `f_t`, a sum of the
//! `n` products `w_ti · x_i` in some order, and the exact score is
//! `s_t = Σ_i w_ti x_i`. The stream is rounded to `q` fractional bits,
//! `X_i = round(2^q x_i)`, so `|2^q x_i − X_i| ≤ 1/2`, and the weights are
//! integers at one common scale `2^L`, `W_ti = round(w_ti / 2^L)`:
//!
//! * when `L` is the lowest bit any weight has, every `W_ti = w_ti / 2^L`
//!   is exact, the integer score `S_t = Σ_i W_ti X_i` is exact, and the
//!   rounding of the stream is the only step that is not:
//!   `|2^(q−L) s_t − S_t| ≤ R_t / 2`, where `R_t = Σ_i |W_ti|` is a
//!   constant of the model;
//! * when the weights are rounded to `w` bits, `|W_ti| < 2^w`, each moves
//!   by at most `2^(L−1)`, and
//!   `|2^(q−L) s_t − S_t| ≤ (R_t + ‖X‖₁ + n/2) / 2`, where `‖X‖₁` is the
//!   rounded stream's, one sum a position. The scale is the one at which
//!   the largest weight of the embedding takes `w` bits, or, with a scale
//!   a row, the one at which the largest of row `t` does, `L_t`; then
//!   every score and its bound are moved up by `L_t − min L` bits to be
//!   compared, which is exact.
//!
//! Binary64's own rounding adds `|f_t − s_t| ≤ γ_n Σ_i |w_ti x_i|`, with
//! `γ_n = n u / (1 − n u)` and `u = 2^−53`, which is at most
//! `γ_n ‖x‖_∞ Σ_i |w_ti|`: a part in 10⁶ of the bound or less, added to it
//! here (twice over, so that evaluating it in binary64 cannot make it too
//! small). With `D_t` twice the whole bound, in units of `2^(L−q)`, token
//! `t` is a candidate when `2 S_t + D_t ≥ max_u (2 S_u − D_u)`; binary64's
//! best token is always one, because its `f` is at least every other's.
//!
//! The mode reports the embedding's exponents and the bits its weights need
//! as integers at one scale, then, for the exact weights and for each width
//! of `--widths`, at one scale and at a scale a row, and for each `q` of
//! `--fractions`: the bits the rounded
//! stream needs, the bits the integer sums can reach, the bound in score
//! units, how many candidates there are at the positions of the reference's
//! cases (as `compare` counts them: every position of the prompt, then
//! every step), whether binary64's best was always among them, and whether
//! the greatest integer score alone was binary64's best.

use std::collections::BTreeMap;
use std::time::Instant;

use lambda_emulate::TokenId;
use lambda_emulate::bitnet::{BitNetForward, BitNetModel, StreamStage};

use crate::compare::best;
use crate::reading::{case_names, gigabytes, memory, read_ids, with_model};
use crate::threads::run_on_threads;

/// How many rows of the embedding a job scores.
const ROWS_A_JOB: usize = 256;

struct Options {
    threads: usize,
    fractions: Vec<u32>,
    widths: Vec<u32>,
    cases: Option<Vec<String>>,
}

fn numbers(value: &str, what: &str) -> Result<Vec<u32>, String> {
    value
        .split(',')
        .map(|word| word.parse().map_err(|_| format!("`{word}` is no {what}")))
        .collect()
}

fn options(arguments: &[String]) -> Result<Options, String> {
    let mut options = Options {
        threads: 1,
        fractions: vec![6, 8, 10, 12, 14],
        widths: vec![8, 10, 12],
        cases: None,
    };
    let mut arguments = arguments.iter();
    while let Some(option) = arguments.next() {
        let value = arguments.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--threads" => {
                options.threads = value
                    .parse()
                    .ok()
                    .filter(|&threads| threads > 0)
                    .ok_or_else(|| format!("`{value}` is no number of threads"))?;
            }
            "--fractions" => {
                options.fractions = numbers(value, "number of fractional bits")?;
                if let Some(&fraction) = options.fractions.iter().find(|&&fraction| fraction > 24) {
                    return Err(format!(
                        "{fraction} fractional bits is past the 24 this mode allows"
                    ));
                }
            }
            "--widths" => {
                options.widths = numbers(value, "width")?;
                if let Some(&width) =
                    options.widths.iter().find(|&&width| !(2..=30).contains(&width))
                {
                    return Err(format!("a width of {width} bits is outside 2 to 30"));
                }
            }
            "--cases" => options.cases = Some(value.split(',').map(str::to_owned).collect()),
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    Ok(options)
}

/// `2^exponent` in binary64, exactly.
fn power_of_two(exponent: i32) -> f64 {
    assert!((-1022..=1023).contains(&exponent), "2^{exponent} is not a normal binary64");
    f64::from_bits(u64::try_from(1023 + exponent).expect("a normal exponent") << 52)
}

/// The number of bits of `magnitude`: 0 for 0.
fn bits(magnitude: u128) -> u32 {
    u128::BITS - magnitude.leading_zeros()
}

/// A weight's magnitude as `significand · 2^exponent` with an odd
/// significand; `None` for zero.
fn dyadic(weight: f32) -> Option<(u32, i32)> {
    let raw = weight.to_bits();
    let biased = (raw >> 23) & 0xff;
    let fraction = raw & 0x7f_ffff;
    let (significand, exponent) = if biased == 0 {
        (fraction, -149)
    } else {
        (fraction | 0x80_0000, i32::try_from(biased).expect("eight bits") - 150)
    };
    if significand == 0 {
        return None;
    }
    let zeros = significand.trailing_zeros();
    Some((significand >> zeros, exponent + i32::try_from(zeros).expect("under 32")))
}

/// `⌊log₂ |w|⌋` of a weight given by [`dyadic`].
fn top((significand, exponent): (u32, i32)) -> i32 {
    exponent + i32::try_from(bits(u128::from(significand))).expect("under 32") - 1
}

/// What the embedding's weights are, as dyadic numbers.
struct Survey {
    weights: usize,
    zeros: usize,
    /// How many weights have each `⌊log₂ |w|⌋`.
    by_exponent: BTreeMap<i32, usize>,
    /// How many weights have each number of significant bits.
    by_significant: BTreeMap<u32, usize>,
    /// How many weights have each lowest bit.
    by_lowest: BTreeMap<i32, usize>,
    /// How many weights need each number of bits to be exact at the scale
    /// that holds their row's largest magnitude.
    by_row_bits: BTreeMap<i32, usize>,
    /// The lowest bit any weight has: at the scale `2^lowest` every weight
    /// is an integer.
    lowest: i32,
    /// The largest `⌊log₂ |w|⌋` of each row.
    row_largest: Vec<i32>,
}

impl Survey {
    fn new(model: &BitNetModel<'_>) -> Self {
        let mut survey = Self {
            weights: 0,
            zeros: 0,
            by_exponent: BTreeMap::new(),
            by_significant: BTreeMap::new(),
            by_lowest: BTreeMap::new(),
            by_row_bits: BTreeMap::new(),
            lowest: i32::MAX,
            row_largest: Vec::new(),
        };
        for token in 0..model.shape().vocabulary() {
            let row = model.embedding_row(token);
            let largest = row.iter().filter_map(|&weight| dyadic(weight)).map(top).max();
            for &weight in row {
                survey.weights += 1;
                let Some((significand, exponent)) = dyadic(weight) else {
                    survey.zeros += 1;
                    continue;
                };
                let significant = bits(u128::from(significand));
                *survey.by_exponent.entry(top((significand, exponent))).or_default() += 1;
                *survey.by_significant.entry(significant).or_default() += 1;
                *survey.by_lowest.entry(exponent).or_default() += 1;
                if let Some(largest) = largest {
                    *survey.by_row_bits.entry(largest + 1 - exponent).or_default() += 1;
                }
                survey.lowest = survey.lowest.min(exponent);
            }
            survey.row_largest.push(largest.unwrap_or(survey.lowest));
        }
        survey
    }

    fn largest(&self) -> i32 {
        self.by_exponent.keys().next_back().copied().unwrap_or(0)
    }

    /// The bits of the largest magnitude at the common scale.
    fn exact_bits(&self) -> u32 {
        u32::try_from(self.largest() - self.lowest + 1).unwrap_or(0)
    }

    fn print(&self) {
        let smallest = self.by_exponent.keys().next().copied().unwrap_or(0);
        println!(
            "embedding: {} weights, {} of them zero; ⌊log₂ |w|⌋ from {smallest} to {}; the lowest bit of any weight is 2^{}, so at one common scale every weight is an integer of {} bits and a sign",
            self.weights,
            self.zeros,
            self.largest(),
            self.lowest,
            self.exact_bits()
        );
        let counts: Vec<String> = self
            .by_exponent
            .iter()
            .map(|(exponent, count)| format!("{exponent}: {count}"))
            .collect();
        println!("weights by ⌊log₂ |w|⌋: {}", counts.join(", "));
        let counts: Vec<String> = self
            .by_significant
            .iter()
            .map(|(significant, count)| format!("{significant}: {count}"))
            .collect();
        println!("weights by significant bits: {}", counts.join(", "));
        let nonzero = self.weights - self.zeros;
        let limits = [8, 10, 12, 16, 20, 24, 32];
        let shares = |counts: &BTreeMap<i32, usize>| -> String {
            let over = |limit: i32| -> usize {
                counts.iter().filter(|&(&bits, _)| bits > limit).map(|(_, count)| count).sum()
            };
            limits
                .iter()
                .map(|&limit| {
                    let count = over(limit);
                    format!(
                        "over {limit}: {count} ({:.4} %)",
                        100.0 * count as f64 / nonzero.max(1) as f64
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let global: BTreeMap<i32, usize> = self
            .by_lowest
            .iter()
            .map(|(&lowest, &count)| (self.largest() + 1 - lowest, count))
            .collect();
        println!(
            "bits a weight needs to be exact at the one scale that holds the largest: {}",
            shares(&global)
        );
        println!(
            "bits a weight needs to be exact at the scale that holds its row's largest: {}",
            shares(&self.by_row_bits)
        );
        let mut rows = self.row_largest.clone();
        rows.sort_unstable();
        println!(
            "each row's largest ⌊log₂ |w|⌋: smallest {}, median {}, largest {}",
            rows.first().copied().unwrap_or(0),
            rows.get(rows.len() / 2).copied().unwrap_or(0),
            rows.last().copied().unwrap_or(0)
        );
    }
}

/// A position compared, as binary64 sees it.
#[derive(Clone)]
struct Position {
    /// The final normalised stream.
    stream: Vec<f64>,
    /// Binary64's best token, the first greatest score.
    best: usize,
    /// The best score less the second best.
    gap: f64,
}

/// The positions of one case, as `compare` counts them: every position
/// of the prompt, then every step, the first of which is the prompt's
/// last position again.
fn positions(
    model: &BitNetModel<'_>,
    prompt: &[TokenId],
    generated: &[TokenId],
) -> Result<Vec<Position>, String> {
    let mut forward = BitNetForward::<f64>::new(model);
    let mut found = Vec::new();
    let feed = |forward: &mut BitNetForward<'_, f64>, token: TokenId| {
        let mut stream = Vec::new();
        let scores = forward
            .step_observed(token, |stage, normalised| {
                if stage == StreamStage::Final {
                    stream = normalised.to_vec();
                }
            })
            .map_err(|error| error.to_string())?;
        let best = best(scores);
        let second = scores
            .iter()
            .enumerate()
            .filter(|&(token, _)| token != best)
            .map(|(_, &score)| score)
            .fold(f64::NEG_INFINITY, f64::max);
        Ok::<_, String>(Position { stream, best, gap: scores[best] - second })
    };
    for &token in prompt {
        found.push(feed(&mut forward, token)?);
    }
    let last = found.len() - 1;
    found.push(found[last].clone());
    for &token in &generated[..generated.len() - 1] {
        found.push(feed(&mut forward, token)?);
    }
    Ok(found)
}

/// The embedding as integers, row `t` at the scale `2^(scale + shifts_t)`.
struct IntegerWeights<W> {
    /// `exact`, or the width.
    name: String,
    /// Row after row.
    weights: Vec<W>,
    /// The smallest scale of a row.
    scale: i32,
    /// How far each row's scale is above the smallest.
    shifts: Vec<u32>,
    /// `R_t = Σ_i |W_ti|`.
    row_sums: Vec<i64>,
    /// Whether the weights were rounded, which widens the bound.
    rounded: bool,
    /// The bits of the largest magnitude.
    bits: u32,
}

impl<W: Copy + Into<i64> + TryFrom<i64>> IntegerWeights<W>
where
    <W as TryFrom<i64>>::Error: std::fmt::Debug,
{
    /// Every weight of row `t` at the scale `2^scales_t`, rounded to the
    /// nearest integer, ties to even.
    fn new(model: &BitNetModel<'_>, name: String, scales: &[i32], rounded: bool) -> Self {
        let width = model.shape().width();
        let tokens = model.shape().vocabulary();
        let scale = scales.iter().copied().min().unwrap_or(0);
        let shifts =
            scales.iter().map(|&row| u32::try_from(row - scale).expect("at or above")).collect();
        let mut weights = Vec::with_capacity(tokens * width);
        let mut row_sums = Vec::with_capacity(tokens);
        let mut largest = 0;
        for (token, &row_scale) in scales.iter().enumerate() {
            let factor = power_of_two(-row_scale);
            let mut sum = 0_i64;
            for &weight in model.embedding_row(token) {
                let integer = (f64::from(weight) * factor).round_ties_even();
                assert!(integer.abs() < 2_f64.powi(62), "a weight past 62 bits at 2^{row_scale}");
                #[allow(clippy::cast_possible_truncation)]
                let integer = integer as i64;
                sum += integer.abs();
                largest = largest.max(integer.unsigned_abs());
                weights.push(W::try_from(integer).expect("the weight fits its type"));
            }
            row_sums.push(sum);
        }
        Self { name, weights, scale, shifts, row_sums, rounded, bits: bits(u128::from(largest)) }
    }
}

/// The scale at which `row`, whose largest `⌊log₂ |w|⌋` is `largest`, is
/// held in integers of `width` bits: one up if the largest rounds to
/// `2^width`.
fn scale_of_width(row: &[f32], largest: i32, width: u32) -> i32 {
    let width = i32::try_from(width).expect("at most 30");
    let scale = largest + 1 - width;
    let factor = power_of_two(-scale);
    let reaches = row
        .iter()
        .any(|&weight| (f64::from(weight) * factor).round_ties_even().abs() >= power_of_two(width));
    if reaches { scale + 1 } else { scale }
}

/// An accumulator of integer products.
trait Accumulator: Copy + Send + std::iter::Sum + Into<i128> {
    fn product(weight: i64, entry: i32) -> Self;
}

impl Accumulator for i64 {
    fn product(weight: i64, entry: i32) -> Self {
        weight * Self::from(entry)
    }
}

impl Accumulator for i128 {
    fn product(weight: i64, entry: i32) -> Self {
        Self::from(weight) * Self::from(entry)
    }
}

/// `S_tp = Σ_i W_ti X_pi` for every token `t` and position `p`, token after
/// token.
fn integer_scores<W: Copy + Into<i64> + Sync, A: Accumulator>(
    weights: &[W],
    width: usize,
    streams: &[i32],
    threads: usize,
) -> Vec<i128> {
    let tokens = weights.len() / width;
    let positions = streams.len() / width;
    run_on_threads(tokens.div_ceil(ROWS_A_JOB), threads, |job| {
        let rows = job * ROWS_A_JOB..((job + 1) * ROWS_A_JOB).min(tokens);
        let mut scores = Vec::with_capacity(rows.len() * positions);
        for token in rows {
            let row = &weights[token * width..(token + 1) * width];
            for stream in streams.chunks_exact(width) {
                let sum: A = row
                    .iter()
                    .zip(stream)
                    .map(|(&weight, &entry)| A::product(weight.into(), entry))
                    .sum();
                scores.push(sum.into());
            }
        }
        scores
    })
    .concat()
}

/// What one form of the weights and one `q` give over the positions.
struct Row {
    weights: String,
    fraction: u32,
    stream_bits: u32,
    /// The bits the sums can reach, from the row sums and the largest
    /// entry, and the bits they reached.
    accumulator_bound_bits: u32,
    accumulator_bits: u32,
    /// The bound in score units: the median over tokens, then over
    /// positions.
    bound: f64,
    candidates: Vec<usize>,
    kept: usize,
    integer_best: usize,
}

/// The candidates at every position for one form of the weights and one
/// number of fractional bits.
fn measure<W: Copy + Into<i64> + Sync>(
    weights: &IntegerWeights<W>,
    positions: &[Position],
    fraction: u32,
    threads: usize,
) -> Row {
    let width = positions.first().map_or(0, |position| position.stream.len());
    let factor = power_of_two(i32::try_from(fraction).expect("at most 24"));
    let mut streams = Vec::with_capacity(positions.len() * width);
    let mut largest_entry = 0_u64;
    for position in positions {
        for &x in &position.stream {
            let entry = (x * factor).round_ties_even();
            assert!(entry.abs() < 2_f64.powi(31), "an entry of the stream past 31 bits");
            #[allow(clippy::cast_possible_truncation)]
            let entry = entry as i32;
            largest_entry = largest_entry.max(u64::from(entry.unsigned_abs()));
            streams.push(entry);
        }
    }
    let largest_row = weights.row_sums.iter().copied().max().unwrap_or(0);
    let reach = u128::from(largest_row.unsigned_abs()) * u128::from(largest_entry);
    let scores = if reach < 1 << 63 {
        integer_scores::<W, i64>(&weights.weights, width, &streams, threads)
    } else {
        integer_scores::<W, i128>(&weights.weights, width, &streams, threads)
    };
    let count = positions.len();
    let elements = width as f64;
    let gamma = elements * f64::EPSILON / 2.0 / (1.0 - elements * f64::EPSILON / 2.0);
    let half = i128::try_from(width.div_ceil(2)).expect("a width");
    let unit = power_of_two(weights.scale - i32::try_from(fraction).expect("at most 24"));
    let mut row = Row {
        weights: format!("{}, {} bits from 2^{}", weights.name, weights.bits, weights.scale),
        fraction,
        stream_bits: bits(u128::from(largest_entry)),
        accumulator_bound_bits: bits(reach),
        accumulator_bits: bits(scores.iter().map(|score| score.unsigned_abs()).max().unwrap_or(0)),
        bound: 0.0,
        candidates: Vec::with_capacity(count),
        kept: 0,
        integer_best: 0,
    };
    let mut bounds = Vec::with_capacity(count);
    let mut doubled = vec![0_i128; weights.row_sums.len()];
    for (number, position) in positions.iter().enumerate() {
        let stream = &streams[number * width..(number + 1) * width];
        let stream_sum: i128 = stream.iter().map(|&entry| i128::from(entry.unsigned_abs())).sum();
        let largest = position.stream.iter().fold(0.0_f64, |largest, x| largest.max(x.abs()));
        let eta = 2.0 * gamma * largest * 2.0 * factor;
        for ((bound, &sum), &shift) in
            doubled.iter_mut().zip(&weights.row_sums).zip(&weights.shifts)
        {
            let sum = i128::from(sum);
            let (widened, magnitudes) =
                if weights.rounded { (sum + stream_sum + half, sum + half) } else { (sum, sum) };
            #[allow(clippy::cast_possible_truncation)]
            let margin = (eta * magnitudes as f64).ceil() as i128 + 1;
            *bound = (widened + margin) << shift;
        }
        let score = |token: usize| scores[token * count + number] << weights.shifts[token];
        let floor =
            (0..doubled.len()).map(|token| 2 * score(token) - doubled[token]).max().unwrap_or(0);
        let candidates =
            (0..doubled.len()).filter(|&token| 2 * score(token) + doubled[token] >= floor).count();
        row.candidates.push(candidates);
        if 2 * score(position.best) + doubled[position.best] >= floor {
            row.kept += 1;
        }
        let integer_best = (0..doubled.len())
            .fold(0, |best, token| if score(token) > score(best) { token } else { best });
        if integer_best == position.best {
            row.integer_best += 1;
        }
        let mut sorted = doubled.clone();
        sorted.sort_unstable();
        bounds.push(sorted[sorted.len() / 2] as f64 / 2.0 * unit);
    }
    bounds.sort_by(f64::total_cmp);
    row.bound = bounds.get(bounds.len() / 2).copied().unwrap_or(0.0);
    row
}

fn print_row(row: &Row) {
    let mut sorted = row.candidates.clone();
    sorted.sort_unstable();
    let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0);
    let single = sorted.iter().filter(|&&count| count == 1).count();
    println!(
        "| {} | {} | {} | {} ({}) | {:.3e} | {median} | {} | {:.1} % | {} of {} | {} of {} |",
        row.weights,
        row.fraction,
        row.stream_bits,
        row.accumulator_bound_bits,
        row.accumulator_bits,
        row.bound,
        sorted.last().copied().unwrap_or(0),
        100.0 * single as f64 / sorted.len().max(1) as f64,
        row.kept,
        sorted.len(),
        row.integer_best,
        sorted.len()
    );
}

fn report(model: &BitNetModel<'_>, reference: &str, options: &Options) -> Result<(), String> {
    let started = Instant::now();
    let survey = Survey::new(model);
    survey.print();
    eprintln!("surveyed the embedding in {:.2?}", started.elapsed());
    let started = Instant::now();
    let names = case_names(reference, options.cases.as_deref())?;
    let cases = names
        .iter()
        .map(|name| read_ids(&format!("{reference}/{name}")))
        .collect::<Result<Vec<_>, _>>()?;
    let positions: Vec<Position> = run_on_threads(cases.len(), options.threads, |case| {
        positions(model, &cases[case].0, &cases[case].1)
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?
    .concat();
    let mut gaps: Vec<f64> = positions.iter().map(|position| position.gap).collect();
    gaps.sort_by(f64::total_cmp);
    let largest_entry = positions
        .iter()
        .flat_map(|position| &position.stream)
        .fold(0.0_f64, |largest, x| largest.max(x.abs()));
    println!(
        "{} positions; the best score less the second, smallest {:.3e}, median {:.3e}; the largest entry of a stream {largest_entry:.3e}",
        positions.len(),
        gaps.first().copied().unwrap_or(0.0),
        gaps.get(gaps.len() / 2).copied().unwrap_or(0.0)
    );
    eprintln!("ran the binary64 pass in {:.2?}", started.elapsed());
    println!(
        "| weights | q | stream bits | sum bits, bound (reached) | bound, median | candidates, median | largest | one candidate | binary64's best kept | greatest integer score binary64's best |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let tokens = model.shape().vocabulary();
    let exact_bits = survey.exact_bits();
    let lowest = vec![survey.lowest; tokens];
    if exact_bits <= 31 {
        let weights = IntegerWeights::<i32>::new(model, "exact".to_owned(), &lowest, false);
        for &fraction in &options.fractions {
            print_row(&measure(&weights, &positions, fraction, options.threads));
        }
    } else if exact_bits <= 62 {
        let weights = IntegerWeights::<i64>::new(model, "exact".to_owned(), &lowest, false);
        for &fraction in &options.fractions {
            print_row(&measure(&weights, &positions, fraction, options.threads));
        }
    } else {
        println!(
            "| exact | | {exact_bits} bits a weight is past the 62 this mode holds | | | | | | | |"
        );
    }
    for (each_row, &width) in [false, true]
        .into_iter()
        .flat_map(|each_row| options.widths.iter().map(move |width| (each_row, width)))
    {
        let largest =
            |token: usize| if each_row { survey.row_largest[token] } else { survey.largest() };
        let scales: Vec<i32> = (0..tokens)
            .map(|token| scale_of_width(model.embedding_row(token), largest(token), width))
            .collect();
        let scales =
            if each_row { scales } else { vec![scales.iter().copied().max().unwrap_or(0); tokens] };
        let name =
            if each_row { format!("{width} bits, a scale a row") } else { format!("{width} bits") };
        let weights = IntegerWeights::<i32>::new(model, name, &scales, true);
        for &fraction in &options.fractions {
            print_row(&measure(&weights, &positions, fraction, options.threads));
        }
    }
    eprintln!("measured in {:.2?}", started.elapsed());
    if let Some((peak, _)) = memory() {
        println!("peak resident memory {:.2} GB", gigabytes(peak));
    }
    Ok(())
}

pub fn classifier(directory: &str, reference: &str, arguments: &[String]) -> Result<(), String> {
    let options = options(arguments)?;
    with_model(directory, |model| report(model, reference, &options))
}
