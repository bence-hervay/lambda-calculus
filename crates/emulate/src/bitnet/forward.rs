//! The pass one position at a time, with a cache of the keys and values
//! of the positions before.

use super::float::Float;
use super::model::BitNetModel;
use super::operations::{
    add, apply_ternary, dot, quantise, relu_squared, rms_norm, rotate, softmax,
};
use crate::float::ForwardError;
use crate::huggingface::bitnet::{BitNetMatrix, BitNetNorm};
use crate::model::{Position, TokenId};

/// Where in a position the stream is shown to an observer of
/// [`BitNetForward::step_observed`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StreamStage {
    /// The token's row of the embedding.
    Embedding,
    /// The stream after layer `n`, counted from zero.
    Layer(usize),
    /// The stream normalised with the final gains: what the classifier
    /// reads.
    Final,
}

/// The scratch space of one position.
struct Scratch<F> {
    /// The residual stream.
    stream: Vec<F>,
    /// A normalised vector the width wide.
    normalised: Vec<F>,
    /// A vector the width wide, quantised.
    quantised: Vec<i8>,
    /// The hidden layer normalised.
    hidden_normalised: Vec<F>,
    /// The hidden layer, quantised.
    hidden_quantised: Vec<i8>,
    /// A ternary matrix's integer sums.
    sums: Vec<i32>,
    /// Every head's query.
    query: Vec<F>,
    /// Every key-value head's key at this position.
    key: Vec<F>,
    /// Every key-value head's value at this position.
    value: Vec<F>,
    /// What every head receives, side by side.
    attended: Vec<F>,
    /// What a sublayer adds to the stream.
    added: Vec<F>,
    /// One head's scores, then its weights.
    scores: Vec<F>,
    /// The gate, then the squared rectifier times the up projection.
    gate: Vec<F>,
    /// The up projection.
    up: Vec<F>,
    /// The score of every token.
    logits: Vec<F>,
    /// Rows of the embedding in binary32.
    rows: Vec<f32>,
}

/// A `BitNet` run forward in the format `F`, one position after another.
///
/// [`step`](Self::step) takes the token at the next position and gives the
/// scores of every token for the position after it. The keys and values of
/// the positions so far are kept, so a step costs the matrices once and
/// the attention over the positions before. The order of every operation
/// is the one [the module](super) states, so that the scores are those of
/// [`specification`](super::specification) to the bit.
pub struct BitNetForward<'model, F> {
    model: &'model BitNetModel<'model>,
    /// The normalisations' ε in `F`.
    epsilon: F,
    /// `√(head width)` in `F`.
    root_head_width: F,
    /// Every layer's keys, position after position.
    keys: Vec<Vec<F>>,
    /// Every layer's values, position after position.
    values: Vec<Vec<F>>,
    /// The next position.
    position: usize,
    scratch: Scratch<F>,
}

/// How many rows of the classifier are summed side by side, each in its
/// own order: the sums do not wait for one another.
const CLASSIFIER_BLOCK: usize = 4;

impl<'model, F: Float> BitNetForward<'model, F> {
    /// A pass of `model` at the first position.
    #[must_use]
    pub fn new(model: &'model BitNetModel<'model>) -> Self {
        let shape = model.shape();
        let (width, hidden, key_value) = (shape.width(), shape.hidden(), shape.key_value_width());
        let zeros = |length| vec![F::ZERO; length];
        let head_width = i32::try_from(shape.head_width()).expect("a width of the model");
        let scratch = Scratch {
            stream: zeros(width),
            normalised: zeros(width),
            quantised: vec![0; width],
            hidden_normalised: zeros(hidden),
            hidden_quantised: vec![0; hidden],
            sums: vec![0; width.max(hidden)],
            query: zeros(width),
            key: zeros(key_value),
            value: zeros(key_value),
            attended: zeros(width),
            added: zeros(width),
            scores: Vec::new(),
            gate: zeros(hidden),
            up: zeros(hidden),
            logits: zeros(shape.vocabulary()),
            rows: vec![0.0; CLASSIFIER_BLOCK * width],
        };
        Self {
            model,
            epsilon: F::from_decimal(model.constants().norm_epsilon),
            root_head_width: F::from_integer(head_width).sqrt(),
            keys: vec![Vec::new(); shape.layers()],
            values: vec![Vec::new(); shape.layers()],
            position: 0,
            scratch,
        }
    }

    /// The model.
    #[must_use]
    pub const fn model(&self) -> &'model BitNetModel<'model> {
        self.model
    }

    /// The position the next step computes.
    #[must_use]
    pub fn position(&self) -> Position {
        Position(
            u32::try_from(self.position).unwrap_or_else(|_| unreachable!("within the context")),
        )
    }

    /// Forgets every position, to start a new sequence.
    pub fn reset(&mut self) {
        self.keys.iter_mut().chain(&mut self.values).for_each(Vec::clear);
        self.position = 0;
    }

    /// Computes the position after the last with `token` at it, and gives
    /// the score of every token for the position after that.
    ///
    /// # Errors
    ///
    /// Fails, and changes nothing, if `token` is past the vocabulary or
    /// the context is full.
    pub fn step(&mut self, token: TokenId) -> Result<&[F], ForwardError> {
        self.step_observed(token, |_, _| {})
    }

    /// [`step`](Self::step), showing `observe` the stream at every
    /// [`StreamStage`] in order.
    ///
    /// # Errors
    ///
    /// As [`step`](Self::step).
    pub fn step_observed(
        &mut self,
        token: TokenId,
        mut observe: impl FnMut(StreamStage, &[F]),
    ) -> Result<&[F], ForwardError> {
        let model = self.model;
        let shape = model.shape();
        if token.index() >= shape.vocabulary() {
            let vocabulary = shape.vocabulary();
            return Err(ForwardError::TokenOutOfRange { token, vocabulary });
        }
        if self.position >= shape.context() {
            return Err(ForwardError::ContextFull { context: shape.context() });
        }
        let position = self.position().0;
        let (epsilon, root_head_width) = (self.epsilon, self.root_head_width);
        let base = model.constants().rotary_base;
        let (width, head_width) = (shape.width(), shape.head_width());
        let key_value_width = shape.key_value_width();
        let positions = self.position + 1;
        let Scratch {
            stream,
            normalised,
            quantised,
            hidden_normalised,
            hidden_quantised,
            sums,
            query,
            key,
            value,
            attended,
            added,
            scores,
            gate,
            up,
            logits,
            rows,
        } = &mut self.scratch;
        let hidden = shape.hidden();
        let row = &mut rows[..width];
        model.embedding_row(token.index(), row);
        for (x, &entry) in stream.iter_mut().zip(row.iter()) {
            *x = F::from_f32(entry);
        }
        observe(StreamStage::Embedding, stream);
        let layers = model.layers().iter().zip(&mut self.keys).zip(&mut self.values);
        for (number, ((layer, keys), values)) in layers.enumerate() {
            let matrix = |which| layer.matrix(which);
            // Attention.
            rms_norm(stream, layer.gains(BitNetNorm::Input), epsilon, normalised);
            let scale = quantise(normalised, quantised);
            apply_ternary(matrix(BitNetMatrix::Query), quantised, scale, &mut sums[..width], query);
            let key_sums = &mut sums[..key_value_width];
            apply_ternary(matrix(BitNetMatrix::Key), quantised, scale, key_sums, key);
            apply_ternary(matrix(BitNetMatrix::Value), quantised, scale, key_sums, value);
            rotate(query, head_width, position, base);
            rotate(key, head_width, position, base);
            keys.extend_from_slice(key);
            values.extend_from_slice(value);
            for (head, received) in attended.chunks_exact_mut(head_width).enumerate() {
                let offset = (head / shape.group()) * head_width;
                let own = &query[head * head_width..(head + 1) * head_width];
                scores.clear();
                for earlier in 0..positions {
                    let start = earlier * key_value_width + offset;
                    scores.push(dot(own, &keys[start..start + head_width]) / root_head_width);
                }
                softmax(scores);
                for (column, entry) in received.iter_mut().enumerate() {
                    let mut sum = F::ZERO;
                    for (earlier, &weight) in scores.iter().enumerate() {
                        sum = sum + weight * values[earlier * key_value_width + offset + column];
                    }
                    *entry = sum;
                }
            }
            rms_norm(attended, layer.gains(BitNetNorm::AttentionSub), epsilon, normalised);
            let scale = quantise(normalised, quantised);
            apply_ternary(
                matrix(BitNetMatrix::Output),
                quantised,
                scale,
                &mut sums[..width],
                added,
            );
            add(stream, added);
            // The feed-forward part.
            rms_norm(stream, layer.gains(BitNetNorm::PostAttention), epsilon, normalised);
            let scale = quantise(normalised, quantised);
            let gate_sums = &mut sums[..hidden];
            apply_ternary(matrix(BitNetMatrix::Gate), quantised, scale, gate_sums, gate);
            apply_ternary(matrix(BitNetMatrix::Up), quantised, scale, gate_sums, up);
            relu_squared(gate, up);
            let gains = layer.gains(BitNetNorm::FeedForwardSub);
            rms_norm(gate, gains, epsilon, hidden_normalised);
            let scale = quantise(hidden_normalised, hidden_quantised);
            let down_sums = &mut sums[..width];
            apply_ternary(matrix(BitNetMatrix::Down), hidden_quantised, scale, down_sums, added);
            add(stream, added);
            observe(StreamStage::Layer(number), stream);
        }
        rms_norm(stream, model.final_gains(), epsilon, normalised);
        observe(StreamStage::Final, normalised);
        classify(model, normalised, rows, logits);
        self.position += 1;
        Ok(&self.scratch.logits)
    }
}

/// The score of every token: `logits_t` the [`dot`] of row `t` of the
/// embedding, widened, with `normalised`. Rows are taken
/// [`CLASSIFIER_BLOCK`] at a time and summed side by side, each in its own
/// order, so the sums are those of one row at a time.
fn classify<F: Float>(
    model: &BitNetModel<'_>,
    normalised: &[F],
    rows: &mut [f32],
    logits: &mut [F],
) {
    let width = normalised.len();
    let mut start = 0;
    while start < logits.len() {
        let block = CLASSIFIER_BLOCK.min(logits.len() - start);
        for (offset, row) in rows.chunks_exact_mut(width).take(block).enumerate() {
            model.embedding_row(start + offset, row);
        }
        if block == CLASSIFIER_BLOCK {
            let (first, rest) = rows.split_at(width);
            let (second, rest) = rest.split_at(width);
            let (third, fourth) = rest.split_at(width);
            let mut sums = [F::ZERO; CLASSIFIER_BLOCK];
            for (column, &x) in normalised.iter().enumerate() {
                sums[0] = sums[0] + F::from_f32(first[column]) * x;
                sums[1] = sums[1] + F::from_f32(second[column]) * x;
                sums[2] = sums[2] + F::from_f32(third[column]) * x;
                sums[3] = sums[3] + F::from_f32(fourth[column]) * x;
            }
            logits[start..start + CLASSIFIER_BLOCK].copy_from_slice(&sums);
        } else {
            for (offset, row) in rows.chunks_exact(width).take(block).enumerate() {
                let mut sum = F::ZERO;
                for (&w, &x) in row.iter().zip(normalised) {
                    sum = sum + F::from_f32(w) * x;
                }
                logits[start + offset] = sum;
            }
        }
        start += block;
    }
}
