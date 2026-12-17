//! The operations of the pass, each in the order [the module](super)
//! states: every sum a left fold from +0 in increasing index order, every
//! other operation rounded once.

use super::float::Float;
use crate::huggingface::bitnet::TernaryMatrix;

/// The largest magnitude a quantised entry is scaled to.
pub const QUANTISED_LARGEST: i32 = 127;

/// The least largest magnitude a vector is scaled from: a vector whose
/// entries are all smaller is scaled as if its largest were this, the
/// binary32 nearest 10⁻⁵ (each format takes its own nearest).
pub const QUANTISATION_FLOOR: f32 = 1e-5;

/// `Σ a_i · b_i` from `i = 0` up, starting at +0.
#[must_use]
pub fn dot<F: Float>(left: &[F], right: &[F]) -> F {
    debug_assert_eq!(left.len(), right.len(), "rows of one length");
    let mut sum = F::ZERO;
    for (&a, &b) in left.iter().zip(right) {
        sum = sum + a * b;
    }
    sum
}

/// Root-mean-square normalisation: `S` the fold of `x_j · x_j`,
/// `m = S / n + ε`, `r = 1 / √m`, and `output_j = g_j · (r · x_j)`, each
/// operation rounded once.
///
/// # Panics
///
/// Panics unless the three slices have one length.
pub fn rms_norm<F: Float>(input: &[F], gains: &[f32], epsilon: F, output: &mut [F]) {
    assert_eq!(input.len(), gains.len(), "a gain an entry");
    assert_eq!(input.len(), output.len(), "an output an entry");
    let mut squares = F::ZERO;
    for &x in input {
        squares = squares + x * x;
    }
    let count = i32::try_from(input.len()).expect("a width of the model");
    let mean = squares / F::from_integer(count) + epsilon;
    let reciprocal = F::from_integer(1) / mean.sqrt();
    for ((out, &x), &gain) in output.iter_mut().zip(input).zip(gains) {
        *out = F::from_f32(gain) * (reciprocal * x);
    }
}

/// The larger of two magnitudes, the NaN if either is: the library's
/// `float_maximum` on numbers that are not `−0`.
pub fn larger<F: Float>(a: F, b: F) -> F {
    if a.is_nan() || b < a { a } else { b }
}

/// Quantises `input` to integers in `output` and gives the scale `s` it
/// multiplied by: `a` the fold of `max(a, |x_i|)` from +0, `s = 127 /
/// max(10⁻⁵, a)`, the maxima [`larger`], and `output_i` the integer
/// nearest `x_i · s`, ties to even, clamped to −128..127. The clamp never
/// acts on finite input, as `|x_i| · s ≤ 127`. A NaN entry makes `s` the
/// NaN and every integer 0, as the library's `float_quantize` does.
///
/// # Panics
///
/// Panics unless both slices have one length.
pub fn quantise<F: Float>(input: &[F], output: &mut [i8]) -> F {
    assert_eq!(input.len(), output.len(), "an integer an entry");
    let largest = input.iter().fold(F::ZERO, |largest, &x| larger(largest, x.abs()));
    let floor = F::from_decimal(QUANTISATION_FLOOR);
    let scale = F::from_integer(QUANTISED_LARGEST) / larger(floor, largest);
    for (out, &x) in output.iter_mut().zip(input) {
        let rounded = (x * scale).round_ties_even().to_f64();
        // In range after the clamp, so the conversion is exact; a NaN
        // converts to 0.
        #[allow(clippy::cast_possible_truncation)]
        let integer = rounded.clamp(-128.0, 127.0) as i8;
        *out = integer;
    }
    scale
}

/// The integer sums `Σ_i W_ji · k_i` of the ternary `matrix` with the
/// quantised `input`, row `j` into `sums[j]`: exact, in any order.
///
/// It reads the bytes as [`TernaryMatrix`] packs them, the four quarters
/// of the rows in the four two-bit fields, codes 0, 1, 2 for −1, 0, +1,
/// and sums `code · k_i` over a packed row's bytes for its four rows at
/// once, less `Σ_i k_i`.
///
/// # Panics
///
/// Panics unless `input` is as long as a row and `sums` as a column.
pub fn ternary_sums(matrix: &TernaryMatrix<'_>, input: &[i8], sums: &mut [i32]) {
    let (rows, columns) = (matrix.rows(), matrix.columns());
    assert_eq!(input.len(), columns, "an input as long as a row");
    assert_eq!(sums.len(), rows, "a sum a row");
    let quarter = rows / 4;
    let offset: i32 = input.iter().map(|&k| i32::from(k)).sum();
    let packed = matrix.packed();
    for row in 0..quarter {
        let bytes = &packed[row * columns..(row + 1) * columns];
        let (mut first, mut second, mut third, mut fourth) = (0_i32, 0_i32, 0_i32, 0_i32);
        for (&byte, &k) in bytes.iter().zip(input) {
            let (byte, k) = (i32::from(byte), i32::from(k));
            first += (byte & 3) * k;
            second += ((byte >> 2) & 3) * k;
            third += ((byte >> 4) & 3) * k;
            fourth += (byte >> 6) * k;
        }
        sums[row] = first - offset;
        sums[quarter + row] = second - offset;
        sums[2 * quarter + row] = third - offset;
        sums[3 * quarter + row] = fourth - offset;
    }
}

/// The ternary `matrix` applied to the vector that `input` quantises with
/// scale `scale`: `c = weight_scale / s`, and `output_j = Σ_j · c`, the
/// integer sum made a float exactly and multiplied once.
///
/// # Panics
///
/// Panics unless the slices are as long as a row (`input`) and a column
/// (`sums`, `output`).
pub fn apply_ternary<F: Float>(
    matrix: &TernaryMatrix<'_>,
    input: &[i8],
    scale: F,
    sums: &mut [i32],
    output: &mut [F],
) {
    assert_eq!(output.len(), matrix.rows(), "an output as long as a column");
    ternary_sums(matrix, input, sums);
    let factor = F::from_f32(matrix.scale().value()) / scale;
    for (out, &sum) in output.iter_mut().zip(sums.iter()) {
        *out = F::from_integer(sum) * factor;
    }
}

/// The cosine and sine of the angle by which pair `pair` of a head of
/// width `head_width` turns at `position`, for the rotary base `base`, all
/// in `F`: the frequency `[1 / [pow(θ, [2p / h])]]`, the angle
/// `[t · frequency]`, and its cosine and sine, the host's functions in `F`.
#[must_use]
pub fn rotary_turn<F: Float>(position: u32, pair: usize, head_width: usize, base: f32) -> (F, F) {
    let integer = |n: usize| F::from_integer(i32::try_from(n).expect("a width of the model"));
    let exponent = integer(2 * pair) / integer(head_width);
    let frequency = F::from_integer(1) / F::from_f32(base).power(exponent);
    let position = i32::try_from(position).expect("a position below 2³¹");
    let angle = F::from_integer(position) * frequency;
    (angle.cos(), angle.sin())
}

/// Turns every pair of every head of `vector` by its angle at `position`,
/// pairing entries as the checkpoint was trained to: entry `i` of a head
/// of width `h` with entry `i + h/2`, by the angle of pair `i`. The pair
/// `(a, b)` becomes `(a · c − b · s, a · s + b · c)`, each product and sum
/// rounded once, where `c` and `s` are the cosine and sine of
/// [`rotary_turn`].
///
/// # Panics
///
/// Panics unless `vector` is a whole number of heads of even width.
pub fn rotate<F: Float>(vector: &mut [F], head_width: usize, position: u32, base: f32) {
    assert!(
        head_width.is_multiple_of(2) && vector.len().is_multiple_of(head_width),
        "whole heads of pairs"
    );
    let half = head_width / 2;
    for head in vector.chunks_exact_mut(head_width) {
        let (first, second) = head.split_at_mut(half);
        for (pair, (a, b)) in first.iter_mut().zip(second).enumerate() {
            let (cosine, sine) = rotary_turn::<F>(position, pair, head_width, base);
            let (x, y) = (*a, *b);
            *a = x * cosine - y * sine;
            *b = x * sine + y * cosine;
        }
    }
}

/// The softmax in place: `M` the first greatest entry, `e_u = exp(z_u −
/// M)`, `Σ` their fold, and `p_u = e_u / Σ`.
pub fn softmax<F: Float>(entries: &mut [F]) {
    let Some(&first) = entries.first() else { return };
    let greatest =
        entries.iter().fold(first, |greatest, &x| if x > greatest { x } else { greatest });
    let mut sum = F::ZERO;
    for x in entries.iter_mut() {
        *x = (*x - greatest).exp();
        sum = sum + *x;
    }
    for x in entries.iter_mut() {
        *x = *x / sum;
    }
}

/// `max(x, 0)`: `x` above zero and for the NaN, `+0` otherwise, so that
/// `r · r` is the library's `float_squared_rectifier`.
pub fn rectify<F: Float>(x: F) -> F {
    if x > F::ZERO || x.is_nan() { x } else { F::ZERO }
}

/// The squared rectifier times the up projection, in place:
/// `gate_i = (r · r) · up_i` for `r` the [`rectify`]d `gate_i`.
///
/// # Panics
///
/// Panics unless both slices have one length.
pub fn relu_squared<F: Float>(gate: &mut [F], up: &[F]) {
    assert_eq!(gate.len(), up.len(), "a gate an entry");
    for (g, &u) in gate.iter_mut().zip(up) {
        let rectified = rectify(*g);
        *g = rectified * rectified * u;
    }
}

/// Adds `added` to `stream`, entry by entry.
pub fn add<F: Float>(stream: &mut [F], added: &[F]) {
    for (x, &a) in stream.iter_mut().zip(added) {
        *x = *x + a;
    }
}
