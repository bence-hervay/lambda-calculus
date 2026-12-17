//! `bitnet classifier`: whether the best token can be found without scoring every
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
//! A first pass may be narrow and leave many candidates: a second pass
//! scores only those, with exact weights at `q` of `--second` (14 by
//! default), by the same rule among them, and binary64 scores what it
//! leaves. Binary64's best survives both, for the reason it survives one.
//!
//! The mode reports the embedding's exponents and the bits its weights need
//! as integers at one scale, then a line of the table for the exact weights
//! at each `q` of `--fractions`, and for each width of `--widths` (at one
//! scale) and of `--row-widths` (at a scale a row) at each `q`: the bits
//! the rounded stream needs, the bits the integer sums can reach, the bound
//! in score units, how many candidates there are at the positions of the
//! reference's cases (as `compare` counts them: every position of the
//! prompt, then every step), their median, 90th centile and largest,
//! whether binary64's best was always among them, the same for what the
//! second pass leaves, and how often the greatest integer score alone was
//! binary64's best. With `--sizes` it also writes every 64th row of each
//! form as lists of integers in a store of terms, and says how many nodes
//! the whole matrix would take.

use crate::seconds::seconds;
use std::collections::BTreeMap;
use std::time::Instant;

use clap::Args;
use lambda_emulate::TokenId;
use lambda_emulate::bitnet::{BitNetForward, BitNetModel, StreamStage};
use lambda_emulate::memory::Resident;
use lambda_emulate::sampling::first_greatest;
use lambda_library::typed::{List, Signed};
use lambda_library::{Encoding, Integer};
use lambda_term::TermStore;

use super::reading::{case_names, read_ids, with_model};
use super::threads::run_on_threads;
use crate::failure::{Failure, refused};

/// How many rows of the embedding a job scores.
const ROWS_A_JOB: usize = 256;

/// Every how many rows of the embedding one is written as a term to
/// measure the size of the whole.
const ROWS_A_SAMPLE: usize = 64;

/// Measure whether a `BitNet`'s best token can be found scoring few tokens in
/// binary64
///
/// Reads only the reference's `ids.txt`, runs the binary64 pass on the
/// same positions, and measures there how many tokens a bound on integer
/// scores leaves to be scored in binary64: every token scored in integers
/// with a bound proved on how far each integer score can be from binary64's,
/// a second pass with exact weights on those left, and binary64 on what it
/// leaves. The module's documentation proves the bound.
///
/// Prints the embedding's exponents and the bits its weights need as
/// integers at one scale, then a line of the table for the exact weights
/// at each fraction, and for each width at one scale and at a scale a row
/// at each fraction: the bits the rounded stream and the integer sums
/// reach, the bound, how many candidates there are at the reference's
/// positions, whether binary64's best was always among them, the same for
/// the second pass, and how often the greatest integer score alone was
/// binary64's best.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: a BitNet's directory and a reference made by reference_logits.py (docs/models.md).\n\
                        Example: lambda-emulate bitnet classifier models/bitnet-b1.58-2B-4T \
                        reference/bitnet-b1.58-2B-4T-binary64"
)]
pub struct Classifier {
    /// The model's directory
    directory: String,
    /// The reference's directory of cases
    reference: String,
    /// How many jobs run at once
    #[arg(long, default_value_t = 1, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    threads: usize,
    /// The fractional bits of the stream, between commas, each at most 24
    #[arg(long, value_delimiter = ',', default_values_t = [6, 8, 10, 12, 14],
          value_parser = clap::builder::RangedU64ValueParser::<u32>::new().range(..=24))]
    fractions: Vec<u32>,
    /// The widths of the weights at one scale, between commas, each from 2
    /// to 30 bits
    #[arg(long, value_delimiter = ',', default_values_t = [8, 10, 12],
          value_parser = clap::builder::RangedU64ValueParser::<u32>::new().range(2..=30))]
    widths: Vec<u32>,
    /// The widths of the weights at a scale a row, between commas, each from
    /// 2 to 30 bits
    #[arg(long, value_delimiter = ',', default_values_t = [4, 5, 6, 7, 8, 10, 12],
          value_parser = clap::builder::RangedU64ValueParser::<u32>::new().range(2..=30))]
    row_widths: Vec<u32>,
    /// The fractional bits of the second pass, with exact weights, at most
    /// 24, or `none` for no second pass
    #[arg(long, default_value = "14", value_parser = second)]
    second: Option<u32>,
    /// Also write every 64th row of each form as lists of integers in a
    /// store of terms, and say how many nodes the whole matrix would take
    #[arg(long)]
    sizes: bool,
    /// The cases to read, by name between commas; all by default
    #[arg(long, value_delimiter = ',')]
    cases: Option<Vec<String>>,
}

/// The fraction of a second pass, at most 24 bits, or `none`.
fn second(value: &str) -> Result<Option<u32>, String> {
    if value == "none" {
        return Ok(None);
    }
    match value.parse() {
        Ok(fraction) if fraction <= 24 => Ok(Some(fraction)),
        Ok(fraction) => Err(format!("{fraction} fractional bits is past the 24 this mode allows")),
        Err(_) => Err(format!("`{value}` is no number of fractional bits")),
    }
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
) -> Result<Vec<Position>, Failure> {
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
        let best = first_greatest(scores);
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

/// Every token's integer score at every position, for one form of the
/// weights and one number of fractional bits of the stream, with what its
/// bound needs.
struct Scored {
    /// Of the weights, for printing.
    name: String,
    fraction: u32,
    positions: usize,
    /// `S_tp` moved up to the common scale, token after token.
    scores: Vec<i128>,
    /// `R_t`, at row `t`'s own scale.
    row_sums: Vec<i64>,
    shifts: Vec<u32>,
    rounded: bool,
    /// `n/2`, rounded up.
    half: i128,
    /// `‖X_p‖₁` at every position.
    stream_sums: Vec<i128>,
    /// What binary64's own rounding adds to a bound at every position, a
    /// factor of the magnitudes of a row.
    etas: Vec<f64>,
    /// `2^(L − q)`, a score's unit.
    unit: f64,
    stream_bits: u32,
    /// The bits the sums can reach, from the row sums and the largest
    /// entry, and the bits they reached.
    accumulator_bound_bits: u32,
    accumulator_bits: u32,
}

impl Scored {
    fn new<W: Copy + Into<i64> + Sync>(
        weights: &IntegerWeights<W>,
        positions: &[Position],
        fraction: u32,
        threads: usize,
    ) -> Self {
        let width = positions.first().map_or(0, |position| position.stream.len());
        let factor = power_of_two(i32::try_from(fraction).expect("at most 24"));
        let mut streams = Vec::with_capacity(positions.len() * width);
        let mut largest_entry = 0_u64;
        for position in positions {
            for &x in &position.stream {
                let entry = (x * factor).round_ties_even();
                assert!(entry.abs() < 2_f64.powi(31), "an entry of the stream past 31 bits");
                let entry = entry as i32;
                largest_entry = largest_entry.max(u64::from(entry.unsigned_abs()));
                streams.push(entry);
            }
        }
        let largest_row = weights.row_sums.iter().copied().max().unwrap_or(0);
        let reach = u128::from(largest_row.unsigned_abs()) * u128::from(largest_entry);
        let mut scores = if reach < 1 << 63 {
            integer_scores::<W, i64>(&weights.weights, width, &streams, threads)
        } else {
            integer_scores::<W, i128>(&weights.weights, width, &streams, threads)
        };
        let accumulator_bits =
            bits(scores.iter().map(|score| score.unsigned_abs()).max().unwrap_or(0));
        let count = positions.len();
        for (token, &shift) in weights.shifts.iter().enumerate() {
            for score in &mut scores[token * count..(token + 1) * count] {
                *score <<= shift;
            }
        }
        let elements = width as f64;
        let gamma = elements * f64::EPSILON / 2.0 / (1.0 - elements * f64::EPSILON / 2.0);
        Self {
            name: format!("{}, {} bits from 2^{}", weights.name, weights.bits, weights.scale),
            fraction,
            positions: count,
            scores,
            row_sums: weights.row_sums.clone(),
            shifts: weights.shifts.clone(),
            rounded: weights.rounded,
            half: i128::try_from(width.div_ceil(2)).expect("a width"),
            stream_sums: streams
                .chunks_exact(width.max(1))
                .map(|stream| stream.iter().map(|&entry| i128::from(entry.unsigned_abs())).sum())
                .collect(),
            etas: positions
                .iter()
                .map(|position| {
                    let largest =
                        position.stream.iter().fold(0.0_f64, |largest, x| largest.max(x.abs()));
                    2.0 * gamma * largest * 2.0 * factor
                })
                .collect(),
            unit: power_of_two(weights.scale - i32::try_from(fraction).expect("at most 24")),
            stream_bits: bits(u128::from(largest_entry)),
            accumulator_bound_bits: bits(reach),
            accumulator_bits,
        }
    }

    /// Twice the score of `token` at `position`.
    fn doubled(&self, token: usize, position: usize) -> i128 {
        2 * self.scores[token * self.positions + position]
    }

    /// Twice the bound on the score of `token` at `position`, binary64's
    /// own rounding included.
    fn bound(&self, token: usize, position: usize) -> i128 {
        let sum = i128::from(self.row_sums[token]);
        let (widened, magnitudes) = if self.rounded {
            (sum + self.stream_sums[position] + self.half, sum + self.half)
        } else {
            (sum, sum)
        };
        let margin = (self.etas[position] * magnitudes as f64).ceil() as i128 + 1;
        (widened + margin) << self.shifts[token]
    }

    fn lower(&self, token: usize, position: usize) -> i128 {
        self.doubled(token, position) - self.bound(token, position)
    }

    fn upper(&self, token: usize, position: usize) -> i128 {
        self.doubled(token, position) + self.bound(token, position)
    }

    /// The tokens among `tokens` whose upper bound reaches the greatest
    /// lower bound among them, at `position`.
    fn candidates(&self, tokens: &[usize], position: usize) -> Vec<usize> {
        let floor = tokens.iter().map(|&token| self.lower(token, position)).max().unwrap_or(0);
        tokens.iter().copied().filter(|&token| self.upper(token, position) >= floor).collect()
    }
}

/// How many candidates were left at each position, and whether binary64's
/// best was one of them every time.
#[derive(Default)]
struct Left {
    counts: Vec<usize>,
    kept: usize,
}

impl Left {
    fn add(&mut self, candidates: &[usize], best: usize) {
        self.counts.push(candidates.len());
        if candidates.contains(&best) {
            self.kept += 1;
        }
    }

    /// The median, the 90th centile (nearest rank), the largest, and the
    /// share of positions with one candidate, for printing.
    fn print(&self) -> String {
        let mut sorted = self.counts.clone();
        sorted.sort_unstable();
        let rank = |share: f64| -> usize {
            let rank = (share * sorted.len() as f64).ceil() as usize;
            sorted.get(rank.max(1) - 1).copied().unwrap_or(0)
        };
        let single = sorted.iter().filter(|&&count| count == 1).count();
        format!(
            "{} | {} | {} | {:.1} % | {} of {}",
            sorted.get(sorted.len() / 2).copied().unwrap_or(0),
            rank(0.9),
            sorted.last().copied().unwrap_or(0),
            100.0 * single as f64 / sorted.len().max(1) as f64,
            self.kept,
            sorted.len()
        )
    }
}

/// The candidates of `first` at every position, and what `second`, if
/// given, leaves of them; one line of the table.
fn measure(first: &Scored, second: Option<&Scored>, positions: &[Position]) -> String {
    let tokens: Vec<usize> = (0..first.row_sums.len()).collect();
    let (mut left, mut after) = (Left::default(), Left::default());
    let mut integer_best = 0;
    let mut bounds = Vec::with_capacity(positions.len());
    let mut doubled = Vec::with_capacity(tokens.len());
    for (number, position) in positions.iter().enumerate() {
        let candidates = first.candidates(&tokens, number);
        left.add(&candidates, position.best);
        if let Some(second) = second {
            after.add(&second.candidates(&candidates, number), position.best);
        }
        let best = tokens.iter().copied().fold(0, |best, token| {
            if first.doubled(token, number) > first.doubled(best, number) { token } else { best }
        });
        if best == position.best {
            integer_best += 1;
        }
        doubled.clear();
        doubled.extend(tokens.iter().map(|&token| first.bound(token, number)));
        let middle = doubled.len() / 2;
        let (_, median, _) = doubled.select_nth_unstable(middle);
        bounds.push(*median as f64 / 2.0 * first.unit);
    }
    bounds.sort_by(f64::total_cmp);
    let second = match second {
        Some(_) => after.print(),
        None => "- | - | - | - | -".to_owned(),
    };
    format!(
        "| {} | {} | {} | {} ({}) | {:.3e} | {} | {second} | {integer_best} |",
        first.name,
        first.fraction,
        first.stream_bits,
        first.accumulator_bound_bits,
        first.accumulator_bits,
        bounds.get(bounds.len() / 2).copied().unwrap_or(0.0),
        left.print(),
    )
}

/// The rows `0, ROWS_A_SAMPLE, …` of `weights` written as lists of
/// integers in one store: the nodes of the store a weight, and the
/// resident memory the process grew by a node, where the system says.
fn term_size<W: Copy + Into<i64>>(weights: &IntegerWeights<W>, width: usize) -> (f64, Option<f64>) {
    let before = Resident::read().map(|memory| memory.now);
    let mut store = TermStore::new();
    let mut written = 0_usize;
    for row in weights.weights.chunks_exact(width).step_by(ROWS_A_SAMPLE) {
        let integers: Vec<Integer> =
            row.iter().map(|&weight| Integer::from(weight.into())).collect();
        let _ = <List<Signed>>::encode(&integers, &mut store);
        written += row.len();
    }
    let nodes = store.len() as f64;
    let after = Resident::read().map(|memory| memory.now);
    let grown =
        before.zip(after).map(|(before, after)| after.saturating_sub(before).0 as f64 / nodes);
    (nodes / written.max(1) as f64, grown)
}

/// One line on the size of `weights` as a term.
fn size_line<W: Copy + Into<i64>>(weights: &IntegerWeights<W>, width: usize) -> String {
    let (a_weight, a_node) = term_size(weights, width);
    let whole = a_weight * weights.weights.len() as f64;
    format!(
        "{}: {a_weight:.3} nodes of store a weight, so about {:.3e} nodes for the whole matrix as lists of integers{}",
        weights.name,
        whole,
        a_node.map_or(String::new(), |bytes| format!(
            ", {bytes:.1} bytes resident a node, about {:.1} GB",
            bytes * whole / 1e9
        ))
    )
}

/// The exact weights as integers of the narrowest type that holds them.
enum Exact {
    Narrow(IntegerWeights<i32>),
    Wide(IntegerWeights<i64>),
}

impl Exact {
    fn size_line(&self, width: usize) -> String {
        match self {
            Self::Narrow(weights) => size_line(weights, width),
            Self::Wide(weights) => size_line(weights, width),
        }
    }

    fn scored(&self, positions: &[Position], fraction: u32, threads: usize) -> Scored {
        match self {
            Self::Narrow(weights) => Scored::new(weights, positions, fraction, threads),
            Self::Wide(weights) => Scored::new(weights, positions, fraction, threads),
        }
    }
}

fn report(model: &BitNetModel<'_>, reference: &str, options: &Classifier) -> Result<(), Failure> {
    let started = Instant::now();
    let survey = Survey::new(model);
    survey.print();
    eprintln!("surveyed the embedding in {}", seconds(started.elapsed()));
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
    eprintln!("ran the binary64 pass in {}", seconds(started.elapsed()));
    let tokens = model.shape().vocabulary();
    let exact_bits = survey.exact_bits();
    let lowest = vec![survey.lowest; tokens];
    let exact = match exact_bits {
        0..=31 => Exact::Narrow(IntegerWeights::new(model, "exact".to_owned(), &lowest, false)),
        32..=62 => Exact::Wide(IntegerWeights::new(model, "exact".to_owned(), &lowest, false)),
        _ => return Err(refused!("{exact_bits} bits a weight is past the 62 this mode holds")),
    };
    let columns = model.shape().width();
    let second = options.second.map(|fraction| exact.scored(&positions, fraction, options.threads));
    let then = options.second.map_or("no second pass".to_owned(), |fraction| {
        format!("rescored exactly at q = {fraction}")
    });
    println!(
        "| weights | q | stream bits | sum bits, bound (reached) | bound, median | candidates, median | 90th centile | largest | one candidate | binary64's best kept | {then}: median | 90th centile | largest | one candidate | binary64's best kept | greatest integer score binary64's best |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for &fraction in &options.fractions {
        let scored = if options.second == Some(fraction) {
            None
        } else {
            Some(exact.scored(&positions, fraction, options.threads))
        };
        let first = scored.as_ref().or(second.as_ref()).expect("one or the other");
        println!("{}", measure(first, None, &positions));
    }
    let mut sizes = Vec::new();
    if options.sizes {
        sizes.push(exact.size_line(columns));
    }
    drop(exact);
    let forms = options
        .widths
        .iter()
        .map(|&width| (false, width))
        .chain(options.row_widths.iter().map(|&width| (true, width)));
    for (each_row, width) in forms {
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
        if options.sizes {
            sizes.push(size_line(&weights, columns));
        }
        for &fraction in &options.fractions {
            let first = Scored::new(&weights, &positions, fraction, options.threads);
            println!("{}", measure(&first, second.as_ref(), &positions));
        }
    }
    for line in &sizes {
        println!("{line}");
    }
    eprintln!("measured in {}", seconds(started.elapsed()));
    if let Some(memory) = Resident::read() {
        println!("peak resident memory {:.2} GB", memory.peak.gigabytes());
    }
    Ok(())
}

impl Classifier {
    /// Prints the table of every form of the classifier.
    pub fn run(&self) -> Result<(), Failure> {
        with_model(&self.directory, |model| report(model, &self.reference, self))
    }
}
