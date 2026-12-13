//! The pass as its definition reads, on the whole text at once: no
//! cache, no packed bytes, no blocks.

use super::float::Float;
use super::model::BitNetModel;
use super::operations::{QUANTISATION_FLOOR, QUANTISED_LARGEST};
use crate::float::{ForwardError, Mathematics, rotary_angle};
use crate::huggingface::bitnet::{BitNetMatrix, BitNetNorm, TernaryMatrix};
use crate::model::TokenId;

/// The scores of every token after each of `tokens`, computed from the
/// whole text: every layer takes the streams of all positions, and every
/// position attends to the keys and values of the positions up to it,
/// computed afresh. It follows the order [the module](super) states, so
/// [`BitNetForward`](super::BitNetForward) gives the same scores to the
/// bit; it is written for clarity and is slow.
///
/// # Errors
///
/// Fails if a token is past the vocabulary, or there are more tokens than
/// the context has positions.
pub fn specification<F: Float>(
    model: &BitNetModel<'_>,
    tokens: &[TokenId],
) -> Result<Vec<Vec<F>>, ForwardError> {
    let shape = model.shape();
    if let Some(&token) = tokens.iter().find(|token| token.index() >= shape.vocabulary()) {
        return Err(ForwardError::TokenOutOfRange { token, vocabulary: shape.vocabulary() });
    }
    if tokens.len() > shape.context() {
        return Err(ForwardError::ContextFull { context: shape.context() });
    }
    let epsilon = F::from_decimal(model.constants().norm_epsilon);
    let base = model.constants().rotary_base;
    let head_width = shape.head_width();
    let mut streams: Vec<Vec<F>> = tokens
        .iter()
        .map(|token| {
            let mut row = vec![0.0; shape.width()];
            model.embedding_row(token.index(), &mut row);
            row.into_iter().map(F::from_f32).collect()
        })
        .collect();
    for layer in model.layers() {
        let mut queries = Vec::new();
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for (position, stream) in streams.iter().enumerate() {
            let normalised = normalise(stream, layer.gains(BitNetNorm::Input), epsilon);
            let (quantised, scale) = quantise(&normalised);
            let product = |which| apply(layer.matrix(which), &quantised, scale);
            let position = u32::try_from(position).expect("within the context");
            queries.push(turn(&product(BitNetMatrix::Query), head_width, position, base));
            keys.push(turn(&product(BitNetMatrix::Key), head_width, position, base));
            values.push(product(BitNetMatrix::Value));
        }
        for (position, stream) in streams.iter_mut().enumerate() {
            let mut attended = Vec::new();
            for head in 0..shape.heads() {
                let own = &queries[position][head * head_width..][..head_width];
                let offset = (head / shape.group()) * head_width;
                let root = F::from_integer(i32::try_from(head_width).expect("a width")).sqrt();
                let scores: Vec<F> = keys[..=position]
                    .iter()
                    .map(|key| dot(own, &key[offset..offset + head_width]) / root)
                    .collect();
                let weights = softmax(&scores);
                for column in 0..head_width {
                    let mut sum = F::ZERO;
                    for (weight, value) in weights.iter().zip(&values[..=position]) {
                        sum = sum + *weight * value[offset + column];
                    }
                    attended.push(sum);
                }
            }
            let normalised = normalise(&attended, layer.gains(BitNetNorm::AttentionSub), epsilon);
            let (quantised, scale) = quantise(&normalised);
            let output = apply(layer.matrix(BitNetMatrix::Output), &quantised, scale);
            for (x, a) in stream.iter_mut().zip(output) {
                *x = *x + a;
            }
            let normalised = normalise(stream, layer.gains(BitNetNorm::PostAttention), epsilon);
            let (quantised, scale) = quantise(&normalised);
            let gate = apply(layer.matrix(BitNetMatrix::Gate), &quantised, scale);
            let up = apply(layer.matrix(BitNetMatrix::Up), &quantised, scale);
            let hidden: Vec<F> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| {
                    let rectified = if g > F::ZERO { g } else { F::ZERO };
                    rectified * rectified * u
                })
                .collect();
            let normalised = normalise(&hidden, layer.gains(BitNetNorm::FeedForwardSub), epsilon);
            let (quantised, scale) = quantise(&normalised);
            let down = apply(layer.matrix(BitNetMatrix::Down), &quantised, scale);
            for (x, d) in stream.iter_mut().zip(down) {
                *x = *x + d;
            }
        }
    }
    let mut row = vec![0.0; shape.width()];
    Ok(streams
        .iter()
        .map(|stream| {
            let normalised = normalise(stream, model.final_gains(), epsilon);
            (0..shape.vocabulary())
                .map(|token| {
                    model.embedding_row(token, &mut row);
                    let widened: Vec<F> = row.iter().map(|&w| F::from_f32(w)).collect();
                    dot(&widened, &normalised)
                })
                .collect()
        })
        .collect())
}

/// `Σ a_i · b_i`, from the first term.
fn dot<F: Float>(left: &[F], right: &[F]) -> F {
    left.iter().zip(right).fold(F::ZERO, |sum, (&a, &b)| sum + a * b)
}

/// `x` normalised by its root mean square, times `gains`.
fn normalise<F: Float>(x: &[F], gains: &[f32], epsilon: F) -> Vec<F> {
    let squares = x.iter().fold(F::ZERO, |sum, &x| sum + x * x);
    let mean = squares / F::from_integer(i32::try_from(x.len()).expect("a width")) + epsilon;
    let reciprocal = F::from_integer(1) / mean.sqrt();
    x.iter().zip(gains).map(|(&x, &gain)| F::from_f32(gain) * (reciprocal * x)).collect()
}

/// `x` as integers of the scale `s = 127 / max(largest |x_i|, 10⁻⁵)`, and
/// `s`.
fn quantise<F: Float>(x: &[F]) -> (Vec<i32>, F) {
    let largest =
        x.iter().fold(F::ZERO, |largest, &x| if x.abs() > largest { x.abs() } else { largest });
    let floor = F::from_decimal(QUANTISATION_FLOOR);
    let scale = F::from_integer(QUANTISED_LARGEST) / if largest > floor { largest } else { floor };
    let integers = x
        .iter()
        .map(|&x| {
            let rounded = (x * scale).round_ties_even().to_f64().clamp(-128.0, 127.0);
            // An integer from −128 to 127.
            #[allow(clippy::cast_possible_truncation)]
            let integer = rounded as i32;
            integer
        })
        .collect();
    (integers, scale)
}

/// `matrix` applied to the vector `quantised` stands for at `scale`: the
/// integer sum of each row, times `weight_scale / scale`.
fn apply<F: Float>(matrix: &TernaryMatrix<'_>, quantised: &[i32], scale: F) -> Vec<F> {
    let factor = F::from_f32(matrix.scale().value()) / scale;
    (0..matrix.rows())
        .map(|row| {
            let sum: i32 = quantised
                .iter()
                .enumerate()
                .map(|(column, &k)| i32::from(matrix.weight(row, column).value()) * k)
                .sum();
            F::from_integer(sum) * factor
        })
        .collect()
}

/// `vector` with every pair of every head turned by its angle at
/// `position`, the angle, cosine and sine in binary32.
fn turn<F: Float>(vector: &[F], head_width: usize, position: u32, base: f32) -> Vec<F> {
    let mut turned = vector.to_vec();
    for head in turned.chunks_exact_mut(head_width) {
        for pair in 0..head_width / 2 {
            let angle = rotary_angle(Mathematics::Host, position, pair, head_width, base);
            let (cosine, sine) = (F::from_f32(angle.cos()), F::from_f32(angle.sin()));
            let (a, b) = (head[2 * pair], head[2 * pair + 1]);
            head[2 * pair] = a * cosine - b * sine;
            head[2 * pair + 1] = a * sine + b * cosine;
        }
    }
    turned
}

/// The weights of `scores`, shifted by the first greatest.
fn softmax<F: Float>(scores: &[F]) -> Vec<F> {
    let greatest =
        scores.iter().fold(scores[0], |greatest, &x| if x > greatest { x } else { greatest });
    let exponentials: Vec<F> = scores.iter().map(|&x| (x - greatest).exp()).collect();
    let sum = exponentials.iter().fold(F::ZERO, |sum, &e| sum + e);
    exponentials.into_iter().map(|e| e / sum).collect()
}
