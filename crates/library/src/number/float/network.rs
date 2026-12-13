//! The pieces of a Llama layer in floating point, each in a fixed order of
//! operations: the order of the float pass of `lambda-emulate`, so that the
//! two agree to the bit.
//!
//! Every operation rounds once to the nearest, ties to even, and is written
//! `[·]` below. Every sum is a left fold from `+0` in increasing index
//! order. Integers become numbers of the format exactly, below `2^P`.
//!
//! * [`vector_add`]: `[x_j + a_j]`, entry by entry: a residual sum.
//! * [`rms_norm`] of `x` of length `n` with gains `g`: `S` the fold of
//!   `[x_j · x_j]`; `m = [[S / n] + ε]`; `r = [1 / [√m]]`;
//!   `y_j = [g_j · [r · x_j]]`.
//! * [`turn`]: the pair `(a, b)` turned by the cosine and sine `(c, s)`:
//!   `([[a · c] − [b · s]], [[a · s] + [b · c]])`; and [`rotate`]: the
//!   pair at pair index `j` turned by entry `j mod T` of a table of `T`
//!   turns. With `T` half the width of a head, the table starts again at
//!   every head; a last entry of no pair, and a vector turned by an empty
//!   table, stay as they are.
//! * [`silu`]: `[g · [1 / [1 + exp(−g)]]]`, and [`gated_unit`]:
//!   `[silu(g_i) · u_i]`.
//! * [`softmax`]: `M` the first greatest `z_u`; `e_u = exp([z_u − M])`;
//!   `Σ` the fold of the `e_u`; `p_u = [e_u / Σ]`.
//! * [`attention_head`]: `z_u = [dot(k_u, q) / scale]` for every position
//!   `u`, each `dot` the fold of `[k_(u,i) · q_i]`; `p` the softmax of `z`;
//!   and entry `i` of the result the fold over `u` of `[v_(u,i) · p_u]`.
//!
//! The pieces of `BitNet` b1.58's layer that are not a Llama's are of any
//! format:
//!
//! * [`squared_rectifier`]: `max(x, 0)²`, rounded once as a product is,
//!   `[x · x]` for `x` above zero, `+0` at and below it, and the NaN for
//!   the NaN; and [`squared_gated_unit`]: `[sq(g_i) · u_i]`.
//! * [`largest_magnitude`]: the fold from `+0` of `max(·, |x_j|)`, the NaN
//!   if any entry is; and [`argmax`]: the position of the first greatest
//!   entry, the NaN above every number.
//! * [`fixed_logits`]: logits as integers with `f` bits after the point,
//!   the nearest integer to `[x · 2^f]` held to 64 bits, for the sampler
//!   of the integer models.
//! * [`quantize`] of `x` to integers of `b` bits with the floor `f`:
//!   `s = [(2^(b−1) − 1) / max(f, largest_magnitude(x))]`, and every entry
//!   the nearest integer to `[x_j · s]`, a tie to the even one, held to
//!   `−2^(b−1)` and `2^(b−1) − 1` ([`Floating::to_integer_saturated`]): an
//!   activation quantised to eight bits by its largest magnitude, which
//!   the floor keeps from zero.
//! * [`dequantize`] of the integer sums `S_j` of a product of ternary
//!   weights, by the weights' scale `w` and the activations' scale `s`:
//!   `c = [w / s]` once, and `y_j = [c · S_j]`, `S_j` first the nearest
//!   number of the format ([`Floating::from_integer`]).
//!
//! The exponential is the format's [fixed exponential](FixedExponential),
//! the same sequence of operations on every machine: the softmax and the
//! head are of binary32 and of binary64, and the unit and the gated unit
//! of binary32.

use std::cmp::Ordering;

use super::exponential::FixedExponential;
use super::{Floating, specification};
use crate::number::{FloatParts, Integer, Natural};

/// Binary32.
type Single = Floating<24, 8>;

/// `[x_j + a_j]` for every `j`, as far as the shorter of the two goes.
#[must_use]
pub fn vector_add<const P: usize, const W: usize>(
    left: &[Floating<P, W>],
    right: &[Floating<P, W>],
) -> Vec<Floating<P, W>> {
    left.iter().zip(right).map(|(&x, &a)| x + a).collect()
}

/// The count `n` as a number of the format, rounded if it has more than
/// `P` bits.
fn count<const P: usize, const W: usize>(n: usize) -> Floating<P, W> {
    specification::round(false, &Natural::from(u64::try_from(n).unwrap_or(u64::MAX)), 0)
}

/// Root-mean-square normalisation of `input` with `gains` and `epsilon`,
/// as the module says, as far as the shorter of `input` and `gains` goes.
#[must_use]
pub fn rms_norm<const P: usize, const W: usize>(
    epsilon: Floating<P, W>,
    gains: &[Floating<P, W>],
    input: &[Floating<P, W>],
) -> Vec<Floating<P, W>> {
    let squares = input.iter().fold(Floating::ZERO, |sum, &x| sum + x * x);
    let mean = squares / count(input.len()) + epsilon;
    let reciprocal = Floating::ONE / mean.square_root();
    gains.iter().zip(input).map(|(&gain, &x)| gain * (reciprocal * x)).collect()
}

/// The pair `(a, b)` turned by the cosine and sine of `turn`:
/// `([[a · c] − [b · s]], [[a · s] + [b · c]])`.
#[must_use]
pub fn turn<const P: usize, const W: usize>(
    (cosine, sine): (Floating<P, W>, Floating<P, W>),
    a: Floating<P, W>,
    b: Floating<P, W>,
) -> (Floating<P, W>, Floating<P, W>) {
    (a * cosine - b * sine, a * sine + b * cosine)
}

/// Every pair of `vector` turned by its entry of `turns`, cosine and sine,
/// as the module says.
#[must_use]
pub fn rotate<const P: usize, const W: usize>(
    turns: &[(Floating<P, W>, Floating<P, W>)],
    vector: &[Floating<P, W>],
) -> Vec<Floating<P, W>> {
    if turns.is_empty() {
        return vector.to_vec();
    }
    let mut turned = Vec::with_capacity(vector.len());
    let pairs = vector.chunks_exact(2);
    let rest = pairs.remainder();
    for (&by, pair) in turns.iter().cycle().zip(pairs) {
        let (a, b) = turn(by, pair[0], pair[1]);
        turned.extend([a, b]);
    }
    turned.extend_from_slice(rest);
    turned
}

/// `[g · [1 / [1 + exp(−g)]]]`: the sigmoid-weighted linear unit.
#[must_use]
pub fn silu(gate: Single) -> Single {
    gate * (Single::ONE / (Single::ONE + (-gate).exp()))
}

/// `[silu(g_i) · u_i]` for every `i`, as far as the shorter goes.
#[must_use]
pub fn gated_unit(gate: &[Single], up: &[Single]) -> Vec<Single> {
    gate.iter().zip(up).map(|(&g, &u)| silu(g) * u).collect()
}

/// The softmax, as the module says, by the format's fixed exponential;
/// nothing for nothing.
#[must_use]
pub fn softmax<const P: usize, const W: usize>(entries: &[Floating<P, W>]) -> Vec<Floating<P, W>>
where
    Floating<P, W>: FixedExponential,
{
    let Some(&first) = entries.first() else { return Vec::new() };
    let greatest = entries.iter().fold(first, |greatest, &x| {
        if x.compare(greatest) == Some(Ordering::Greater) { x } else { greatest }
    });
    let exponentials: Vec<Floating<P, W>> =
        entries.iter().map(|&z| (z - greatest).exponential()).collect();
    let sum = exponentials.iter().fold(Floating::ZERO, |sum, &e| sum + e);
    exponentials.iter().map(|&e| e / sum).collect()
}

/// What one head of attention receives, as the module says: `query` and
/// every key and value of the positions so far, in order. Every key and
/// value is as long as `query`; past the shorter, nothing is added.
#[must_use]
pub fn attention_head<const P: usize, const W: usize, K: AsRef<[Floating<P, W>]>>(
    scale: Floating<P, W>,
    query: &[Floating<P, W>],
    keys: &[K],
    values: &[K],
) -> Vec<Floating<P, W>>
where
    Floating<P, W>: FixedExponential,
{
    let scores: Vec<Floating<P, W>> =
        keys.iter().map(|key| Floating::dot(key.as_ref(), query) / scale).collect();
    let weights = softmax(&scores);
    let mut received = vec![Floating::ZERO; query.len()];
    for (&weight, value) in weights.iter().zip(values) {
        for (sum, &entry) in received.iter_mut().zip(value.as_ref()) {
            *sum = *sum + entry * weight;
        }
    }
    received
}

/// `max(x, 0)²`, rounded once: `[x · x]` above zero, `+0` at and below
/// it, and the NaN for the NaN.
#[must_use]
pub fn squared_rectifier<const P: usize, const W: usize>(x: Floating<P, W>) -> Floating<P, W> {
    match x.parts() {
        FloatParts::Finite { negative: false, .. } => x * x,
        FloatParts::Infinite { negative: false } | FloatParts::NotANumber => x,
        FloatParts::Zero { .. }
        | FloatParts::Finite { negative: true, .. }
        | FloatParts::Infinite { negative: true } => Floating::ZERO,
    }
}

/// `[sq(g_i) · u_i]` for every `i`, as far as the shorter goes: the gated
/// unit of the squared rectifier.
#[must_use]
pub fn squared_gated_unit<const P: usize, const W: usize>(
    gate: &[Floating<P, W>],
    up: &[Floating<P, W>],
) -> Vec<Floating<P, W>> {
    gate.iter().zip(up).map(|(&g, &u)| squared_rectifier(g) * u).collect()
}

/// The largest magnitude of the entries, from `+0`; the NaN if any entry
/// is the NaN.
#[must_use]
pub fn largest_magnitude<const P: usize, const W: usize>(
    vector: &[Floating<P, W>],
) -> Floating<P, W> {
    vector.iter().fold(Floating::ZERO, |largest, x| largest.maximum(x.absolute()))
}

/// The position of the greatest entry, counted from zero: the first of
/// several equal ones, the two zeros being equal, and the first NaN if
/// there is one, the NaN being above every number as it is to
/// [`Floating::maximum`]; zero for no entries.
#[must_use]
pub fn argmax<const P: usize, const W: usize>(vector: &[Floating<P, W>]) -> usize {
    let mut best = 0;
    for (position, &entry) in vector.iter().enumerate().skip(1) {
        let current = vector[best];
        let greater = entry.is_nan() || current.compare(entry) == Some(Ordering::Less);
        if !current.is_nan() && greater {
            best = position;
        }
    }
    best
}

/// Logits read as integers with `fraction` bits after the point: the
/// nearest integer to `x · 2^fraction`, a tie to the even one, held to 64
/// bits, the NaN read as zero and an infinity as the end of its sign.
#[must_use]
pub fn fixed_logits<const P: usize, const W: usize>(
    fraction: u64,
    logits: &[Floating<P, W>],
) -> Vec<Integer> {
    let fraction = i64::try_from(fraction).unwrap_or(i64::MAX);
    logits.iter().map(|logit| logit.scale_b(fraction).to_integer_saturated(64)).collect()
}

/// The largest integer of `width` bits of two's complement, `2^(width−1) −
/// 1`, as a number of the format: a width of zero is taken as one.
#[must_use]
pub fn largest_of_width<const P: usize, const W: usize>(width: u64) -> Floating<P, W> {
    let half = Natural::one() << width.saturating_sub(1);
    Floating::from_integer(&Integer::from(half.predecessor()))
}

/// `x` quantised to integers of `width` bits with the floor `floor`, as
/// the module says: the scale and the integers.
#[must_use]
pub fn quantize<const P: usize, const W: usize>(
    width: u64,
    floor: Floating<P, W>,
    vector: &[Floating<P, W>],
) -> (Floating<P, W>, Vec<Integer>) {
    let largest = floor.maximum(largest_magnitude(vector));
    let scale = largest_of_width::<P, W>(width) / largest;
    let integers = vector.iter().map(|&x| (x * scale).to_integer_saturated(width)).collect();
    (scale, integers)
}

/// The integer sums of a product of ternary weights with quantised
/// activations brought back to the format: every sum the nearest number,
/// times the weights' scale over the activations' scale, that quotient
/// rounded once for the vector.
#[must_use]
pub fn dequantize<const P: usize, const W: usize>(
    weight_scale: Floating<P, W>,
    scale: Floating<P, W>,
    sums: &[Integer],
) -> Vec<Floating<P, W>> {
    let factor = weight_scale / scale;
    sums.iter().map(|sum| factor * Floating::from_integer(sum)).collect()
}
