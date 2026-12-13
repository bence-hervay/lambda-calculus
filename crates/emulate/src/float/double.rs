//! The float pass in binary64: a control that says how much of a
//! difference from a reference is the rounding of binary32.
//!
//! [`DoubleForward`] takes the steps of [`FloatForward`](super::FloatForward)
//! in the order [the module](super) documents, every operation in `f64` on
//! the model's `f32` weights, each widened exactly, so that where the float
//! pass rounds to binary32 this rounds to binary64. Its exponential is the
//! host's `f64` one. Two things are computed as Hugging Face's Llama
//! computes them in a run of `float64`, so that the control can be held
//! against such a reference:
//!
//! * the rotary cosines and sines are those of the float pass, an angle,
//!   its cosine and its sine in binary32, widened;
//! * with [`Rounding::SingleNorms`], each normalisation is computed in
//!   binary32 (the stream rounded to binary32 first, the mean of its
//!   squares rounded once), and only its product with the gains in
//!   binary64.
//!
//! With [`Rounding::SingleResults`] every result is rounded to binary32
//! where the float pass rounds it, but every sum is accumulated in
//! binary64 and rounded once: binary32 numbers with a wide accumulator,
//! which separates what the float pass loses in its sums from what it
//! loses in its numbers.
//!
//! It is a measurement, not a definition: nothing reduces it as a term.

use lambda_term::option::named_option;

use super::forward::ForwardError;
use super::mathematics::Mathematics;
use super::operations::rotary_angle;
use crate::model::{FloatMatrix, FloatModel, TokenId};

/// Where [`DoubleForward`] rounds to binary32.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Rounding {
    /// Nowhere: every operation in binary64.
    #[default]
    Double,
    /// In the normalisations alone, as Hugging Face's `LlamaRMSNorm`
    /// computes them whatever the width of the model: the stream rounded
    /// to binary32, its squares, their mean (rounded once, where the
    /// reference reduces in an order of its own), the reciprocal root and their
    /// products in binary32, and the product with the gains in binary64.
    SingleNorms,
    /// Every result the float pass rounds, but no partial sum: each sum
    /// accumulated in binary64 and rounded to binary32 once.
    SingleResults,
}

named_option! {
    Rounding: "rounding" {
        Double => "double",
        SingleNorms => "single-norms",
        SingleResults => "single-results",
    }
}

impl Rounding {
    /// `x` as a result is kept: rounded to binary32 if every result is.
    #[allow(clippy::cast_possible_truncation)]
    fn keep(self, x: f64) -> f64 {
        match self {
            Self::Double | Self::SingleNorms => x,
            Self::SingleResults => f64::from(x as f32),
        }
    }
}

/// A model run forward in `f64`, one position after another, with a
/// cache of keys and values.
pub struct DoubleForward<'model> {
    model: &'model FloatModel,
    rounding: Rounding,
    /// Every layer's keys, position after position.
    keys: Vec<Vec<f64>>,
    /// Every layer's values, position after position.
    values: Vec<Vec<f64>>,
    /// The next position.
    position: usize,
    stream: Vec<f64>,
    normalised: Vec<f64>,
    query: Vec<f64>,
    key: Vec<f64>,
    value: Vec<f64>,
    attended: Vec<f64>,
    added: Vec<f64>,
    scores: Vec<f64>,
    gate: Vec<f64>,
    up: Vec<f64>,
    logits: Vec<f64>,
}

impl<'model> DoubleForward<'model> {
    /// A pass of `model` at the first position, rounding to binary32 as
    /// `rounding` says.
    #[must_use]
    pub fn new(model: &'model FloatModel, rounding: Rounding) -> Self {
        let shape = model.shape();
        let (width, key_value) = (shape.width(), shape.key_value_width());
        Self {
            model,
            rounding,
            keys: vec![Vec::new(); shape.layers()],
            values: vec![Vec::new(); shape.layers()],
            position: 0,
            stream: vec![0.0; width],
            normalised: vec![0.0; width],
            query: vec![0.0; width],
            key: vec![0.0; key_value],
            value: vec![0.0; key_value],
            attended: vec![0.0; width],
            added: vec![0.0; width],
            scores: Vec::new(),
            gate: vec![0.0; shape.hidden()],
            up: vec![0.0; shape.hidden()],
            logits: vec![0.0; shape.vocabulary()],
        }
    }

    /// Computes the position after the last with `token` at it, and gives
    /// the score of every token for the position after that.
    ///
    /// # Errors
    ///
    /// Fails, and changes nothing, if `token` is past the vocabulary or
    /// the context is full.
    pub fn step(&mut self, token: TokenId) -> Result<&[f64], ForwardError> {
        let model = self.model;
        let shape = model.shape();
        if token.index() >= shape.vocabulary() {
            let vocabulary = shape.vocabulary();
            return Err(ForwardError::TokenOutOfRange { token, vocabulary });
        }
        if self.position >= shape.context() {
            return Err(ForwardError::ContextFull { context: shape.context() });
        }
        let position =
            u32::try_from(self.position).unwrap_or_else(|_| unreachable!("within the context"));
        let constants = model.constants();
        let weights = model.weights();
        let (head_width, key_value_width) = (shape.head_width(), shape.key_value_width());
        let scale = (head_width as f64).sqrt();
        let positions = self.position + 1;
        let rounding = self.rounding;
        let keep = |x| rounding.keep(x);
        for (x, &w) in self.stream.iter_mut().zip(weights.embedding.row(token.index())) {
            *x = f64::from(w);
        }
        let layers = weights.layers.iter().zip(&mut self.keys).zip(&mut self.values);
        for ((layer, keys), values) in layers {
            norm(
                rounding,
                &self.stream,
                &layer.attention_norm,
                constants.norm_epsilon,
                &mut self.normalised,
            );
            apply(rounding, &layer.query, &self.normalised, &mut self.query);
            apply(rounding, &layer.key, &self.normalised, &mut self.key);
            apply(rounding, &layer.value, &self.normalised, &mut self.value);
            rotate(rounding, &mut self.query, head_width, position, constants.rotary_base);
            rotate(rounding, &mut self.key, head_width, position, constants.rotary_base);
            keys.extend_from_slice(&self.key);
            values.extend_from_slice(&self.value);
            for (head, received) in self.attended.chunks_exact_mut(head_width).enumerate() {
                let offset = (head / shape.group()) * head_width;
                let own = &self.query[head * head_width..(head + 1) * head_width];
                self.scores.clear();
                for earlier in 0..positions {
                    let start = earlier * key_value_width + offset;
                    let product = keep(dot(own, &keys[start..start + head_width]));
                    self.scores.push(keep(product / scale));
                }
                softmax(rounding, &mut self.scores);
                for (column, entry) in received.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for (earlier, weight) in self.scores.iter().enumerate() {
                        sum += weight * values[earlier * key_value_width + offset + column];
                    }
                    *entry = keep(sum);
                }
            }
            apply(rounding, &layer.output, &self.attended, &mut self.added);
            add(rounding, &mut self.stream, &self.added);
            norm(
                rounding,
                &self.stream,
                &layer.feed_forward_norm,
                constants.norm_epsilon,
                &mut self.normalised,
            );
            apply(rounding, &layer.gate, &self.normalised, &mut self.gate);
            apply(rounding, &layer.up, &self.normalised, &mut self.up);
            for (g, u) in self.gate.iter_mut().zip(&self.up) {
                let sigmoid = keep(1.0 / keep(1.0 + keep((-*g).exp())));
                *g = keep(keep(*g * sigmoid) * u);
            }
            apply(rounding, &layer.down, &self.gate, &mut self.added);
            add(rounding, &mut self.stream, &self.added);
        }
        norm(
            rounding,
            &self.stream,
            &weights.final_norm,
            constants.norm_epsilon,
            &mut self.normalised,
        );
        apply(rounding, model.classifier(), &self.normalised, &mut self.logits);
        self.position += 1;
        Ok(&self.logits)
    }
}

/// `Σ a[i]·b[i]` from `i = 0` up, starting at zero.
fn dot(left: &[f64], right: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (a, b) in left.iter().zip(right) {
        sum += a * b;
    }
    sum
}

/// `output[i]` the dot product of row `i` of `matrix`, widened, with
/// `input`, kept as `rounding` says.
fn apply(rounding: Rounding, matrix: &FloatMatrix, input: &[f64], output: &mut [f64]) {
    for (entry, row) in output.iter_mut().zip(matrix.row_slices()) {
        let mut sum = 0.0;
        for (&w, x) in row.iter().zip(input) {
            sum += f64::from(w) * x;
        }
        *entry = rounding.keep(sum);
    }
}

/// Root-mean-square normalisation of `input` with `gains`, rounded as
/// `rounding` says.
fn norm(rounding: Rounding, input: &[f64], gains: &[f32], epsilon: f32, output: &mut [f64]) {
    match rounding {
        Rounding::Double | Rounding::SingleResults => {
            let keep = |x| rounding.keep(x);
            let squares = keep(input.iter().fold(0.0, |sum, x| sum + x * x));
            let mean = keep(keep(squares / input.len() as f64) + f64::from(epsilon));
            let reciprocal = keep(1.0 / keep(mean.sqrt()));
            for ((out, x), &gain) in output.iter_mut().zip(input).zip(gains) {
                *out = keep(f64::from(gain) * keep(reciprocal * x));
            }
        }
        Rounding::SingleNorms => {
            #[allow(clippy::cast_possible_truncation)]
            let narrow = |x: f64| x as f32;
            // The squares of the stream in binary32, their mean rounded
            // once: as close as any order of summation comes to a
            // library's reduction.
            let squares = input.iter().fold(0.0_f64, |sum, &x| {
                let x = narrow(x);
                sum + f64::from(x * x)
            });
            let mean = narrow(squares / input.len() as f64) + epsilon;
            let reciprocal = 1.0 / mean.sqrt();
            for ((out, &x), &gain) in output.iter_mut().zip(input).zip(gains) {
                *out = f64::from(gain) * f64::from(reciprocal * narrow(x));
            }
        }
    }
}

/// Turns every pair of every head by its angle at `position`, the angle,
/// its cosine and its sine in binary32 as the float pass takes them.
fn rotate(rounding: Rounding, vector: &mut [f64], head_width: usize, position: u32, base: f32) {
    let keep = |x| rounding.keep(x);
    for head in vector.chunks_exact_mut(head_width) {
        for (pair, entries) in head.chunks_exact_mut(2).enumerate() {
            let angle = rotary_angle(Mathematics::Host, position, pair, head_width, base);
            let (cosine, sine) = (f64::from(angle.cos()), f64::from(angle.sin()));
            let (a, b) = (entries[0], entries[1]);
            entries[0] = keep(keep(a * cosine) - keep(b * sine));
            entries[1] = keep(keep(a * sine) + keep(b * cosine));
        }
    }
}

/// The softmax in place, in the float pass's order.
fn softmax(rounding: Rounding, entries: &mut [f64]) {
    let keep = |x| rounding.keep(x);
    let Some(&first) = entries.first() else { return };
    let greatest =
        entries.iter().fold(first, |greatest, &x| if x > greatest { x } else { greatest });
    let mut sum = 0.0;
    for x in entries.iter_mut() {
        *x = keep(keep(*x - greatest).exp());
        sum += *x;
    }
    let sum = keep(sum);
    for x in entries.iter_mut() {
        *x = keep(*x / sum);
    }
}

/// Adds `added` to the stream, entry by entry.
fn add(rounding: Rounding, stream: &mut [f64], added: &[f64]) {
    for (x, a) in stream.iter_mut().zip(added) {
        *x = rounding.keep(*x + a);
    }
}
