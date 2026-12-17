//! The operations of the float forward pass, each in its documented order.
//!
//! Every `f32` operation here rounds once, as IEEE 754 says; nothing is
//! fused, and every sum is taken from the first term to the last,
//! starting at zero.

use super::mathematics::Mathematics;
use crate::model::FloatMatrix;

/// The dot product of two rows of one length: `Σ a[i]·b[i]` from `i = 0`
/// up, starting at zero.
#[must_use]
pub fn dot(left: &[f32], right: &[f32]) -> f32 {
    debug_assert_eq!(left.len(), right.len(), "rows of one length");
    let mut sum = 0.0_f32;
    for (a, b) in left.iter().zip(right) {
        sum += a * b;
    }
    sum
}

/// `output[i] = dot(row i, input)` for every row of `matrix`.
///
/// # Panics
///
/// Panics if `input` is not as long as a row or `output` not as long as
/// a column.
pub fn apply(matrix: &FloatMatrix, input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), matrix.columns(), "an input as long as a row");
    assert_eq!(output.len(), matrix.rows(), "an output as long as a column");
    for (entry, row) in output.iter_mut().zip(matrix.row_slices()) {
        *entry = dot(row, input);
    }
}

/// Root-mean-square normalisation: `s = Σ x[j]²` in order, `s = s / n`,
/// `s = s + ε`, `r = 1 / √s`, and `output[j] = g[j] · (r · x[j])`.
///
/// # Panics
///
/// Panics unless the three slices have one length.
pub fn rms_norm(input: &[f32], gains: &[f32], epsilon: f32, output: &mut [f32]) {
    assert_eq!(input.len(), gains.len(), "a gain an entry");
    assert_eq!(input.len(), output.len(), "an output an entry");
    let mut squares = 0.0_f32;
    for x in input {
        squares += x * x;
    }
    let mean = squares / input.len() as f32 + epsilon;
    let reciprocal = 1.0 / mean.sqrt();
    for ((out, x), gain) in output.iter_mut().zip(input).zip(gains) {
        *out = gain * (reciprocal * x);
    }
}

/// The angle by which pair `pair` of a head of width `head_width` turns at
/// `position`: `position · (1 / θ^(2·pair / head_width))`, the exponent a
/// quotient of `f32`, the power from `mathematics`.
#[must_use]
pub fn rotary_angle(
    mathematics: Mathematics,
    position: u32,
    pair: usize,
    head_width: usize,
    base: f32,
) -> f32 {
    let exponent = (2 * pair) as f32 / head_width as f32;
    let frequency = 1.0 / mathematics.power(base, exponent);
    position as f32 * frequency
}

/// Turns every pair `(a, b)` of every head of `vector` by its angle at
/// `position`: `(a·cos − b·sin, a·sin + b·cos)`, the cosine and sine of
/// the angle from `mathematics`.
///
/// # Panics
///
/// Panics unless `vector` is a whole number of heads of even width.
pub fn rotate(
    mathematics: Mathematics,
    vector: &mut [f32],
    head_width: usize,
    position: u32,
    base: f32,
) {
    assert!(
        head_width.is_multiple_of(2) && vector.len().is_multiple_of(head_width),
        "whole heads of pairs"
    );
    for head in vector.chunks_exact_mut(head_width) {
        for (pair, entries) in head.chunks_exact_mut(2).enumerate() {
            let angle = rotary_angle(mathematics, position, pair, head_width, base);
            let (cosine, sine) = (mathematics.cos(angle), mathematics.sin(angle));
            let (a, b) = (entries[0], entries[1]);
            entries[0] = a * cosine - b * sine;
            entries[1] = a * sine + b * cosine;
        }
    }
}

/// The softmax in place: `m` the greatest entry (the first of several),
/// `x[i] = exp(x[i] − m)`, their sum in order, and `x[i] = x[i] / sum`,
/// the exponential from `mathematics`.
pub fn softmax(mathematics: Mathematics, entries: &mut [f32]) {
    let Some(&first) = entries.first() else { return };
    let greatest =
        entries.iter().fold(first, |greatest, &x| if x > greatest { x } else { greatest });
    let mut sum = 0.0_f32;
    for x in entries.iter_mut() {
        *x = mathematics.exp(*x - greatest);
        sum += *x;
    }
    for x in entries.iter_mut() {
        *x /= sum;
    }
}

/// The gated unit in place: `gate[i] = (g · (1 / (1 + exp(−g)))) · up[i]`
/// for `g = gate[i]`, the sigmoid-weighted gate times the up projection,
/// the exponential from `mathematics`.
///
/// # Panics
///
/// Panics unless both slices have one length.
pub fn gated(mathematics: Mathematics, gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "a gate an entry");
    for (g, u) in gate.iter_mut().zip(up) {
        let silu = *g * (1.0 / (1.0 + mathematics.exp(-*g)));
        *g = silu * u;
    }
}

/// The position of the greatest entry, the first of several: the token a
/// greedy choice takes. `None` for no entries.
#[must_use]
pub fn argmax(entries: &[f32]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (position, &entry) in entries.iter().enumerate() {
        match best {
            Some((_, greatest)) if entry <= greatest => {}
            _ => best = Some((position, entry)),
        }
    }
    best.map(|(position, _)| position)
}
