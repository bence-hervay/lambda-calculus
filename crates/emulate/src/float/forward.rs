//! The forward pass in `f32`, one position at a time, with a cache of the
//! keys and values of the positions before.

use std::fmt;

use super::mathematics::Mathematics;
use super::operations::{dot, gated, rms_norm, rotate, softmax};
use crate::model::{FloatMatrix, FloatModel, Position, TokenId};

/// Why a position could not be computed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ForwardError {
    /// The token is past the end of the vocabulary.
    TokenOutOfRange {
        /// The token.
        token: TokenId,
        /// The tokens of the vocabulary.
        vocabulary: usize,
    },
    /// Every position of the context has been computed.
    ContextFull {
        /// The positions of the context.
        context: usize,
    },
}

impl fmt::Display for ForwardError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TokenOutOfRange { token, vocabulary } => {
                write!(formatter, "token {token} is past the {vocabulary} tokens of the model")
            }
            Self::ContextFull { context } => {
                write!(formatter, "all {context} positions of the context are taken")
            }
        }
    }
}

impl std::error::Error for ForwardError {}

/// The scratch space of one position.
struct Scratch {
    /// The residual stream.
    stream: Vec<f32>,
    /// The stream normalised.
    normalised: Vec<f32>,
    /// Every head's query.
    query: Vec<f32>,
    /// Every key-value head's key at this position.
    key: Vec<f32>,
    /// Every key-value head's value at this position.
    value: Vec<f32>,
    /// What every head receives, side by side.
    attended: Vec<f32>,
    /// What a sublayer adds to the stream.
    added: Vec<f32>,
    /// One head's scores, then its weights.
    scores: Vec<f32>,
    /// The gate of the feed-forward layer, then the gated unit.
    gate: Vec<f32>,
    /// The up projection of the feed-forward layer.
    up: Vec<f32>,
    /// The score of every token.
    logits: Vec<f32>,
    /// A head's keys, position after position, or its values, column
    /// after column.
    gathered: Vec<f32>,
}

/// A model run forward in `f32`, one position after another.
///
/// [`step`](Self::step) takes the token at the next position and gives the
/// scores of every token for the position after it. The keys and values of
/// the positions so far are kept, so a step costs the matrices once and
/// the attention over the positions before; the cache grows a position at
/// a time and never past the context. [`reset`](Self::reset) starts a new
/// sequence. The order of every operation is the one
/// [the module](super) documents.
pub struct FloatForward<'model> {
    model: &'model FloatModel,
    mathematics: Mathematics,
    /// Every layer's keys, position after position.
    keys: Vec<Vec<f32>>,
    /// Every layer's values, position after position.
    values: Vec<Vec<f32>>,
    /// The next position.
    position: usize,
    scratch: Scratch,
}

impl<'model> FloatForward<'model> {
    /// A forward pass of `model` at the first position, with the host's
    /// [`Mathematics`].
    #[must_use]
    pub fn new(model: &'model FloatModel) -> Self {
        Self::new_with(model, Mathematics::Host)
    }

    /// A forward pass of `model` at the first position, its exponential,
    /// power, cosine and sine from `mathematics`.
    #[must_use]
    pub fn new_with(model: &'model FloatModel, mathematics: Mathematics) -> Self {
        let shape = model.shape();
        let (width, key_value) = (shape.width(), shape.key_value_width());
        let zeros = vec![0.0_f32; width];
        let scratch = Scratch {
            stream: zeros.clone(),
            normalised: zeros.clone(),
            query: zeros.clone(),
            key: vec![0.0; key_value],
            value: vec![0.0; key_value],
            attended: zeros.clone(),
            added: zeros,
            scores: Vec::new(),
            gate: vec![0.0; shape.hidden()],
            up: vec![0.0; shape.hidden()],
            logits: vec![0.0; shape.vocabulary()],
            gathered: Vec::new(),
        };
        Self {
            model,
            mathematics,
            keys: vec![Vec::new(); shape.layers()],
            values: vec![Vec::new(); shape.layers()],
            position: 0,
            scratch,
        }
    }

    /// The model.
    #[must_use]
    pub const fn model(&self) -> &'model FloatModel {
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
    pub fn step(&mut self, token: TokenId) -> Result<&[f32], ForwardError> {
        let (model, mathematics) = (self.model, self.mathematics);
        let shape = model.shape();
        if token.index() >= shape.vocabulary() {
            let vocabulary = shape.vocabulary();
            return Err(ForwardError::TokenOutOfRange { token, vocabulary });
        }
        if self.position >= shape.context() {
            return Err(ForwardError::ContextFull { context: shape.context() });
        }
        let position = self.position();
        let constants = model.constants();
        let weights = model.weights();
        let head_width = shape.head_width();
        let key_value_width = shape.key_value_width();
        let scale = (head_width as f32).sqrt();
        let positions = self.position + 1;
        let Scratch {
            stream,
            normalised,
            query,
            key,
            value,
            attended,
            added,
            scores,
            gate,
            up,
            logits,
            gathered,
        } = &mut self.scratch;
        stream.copy_from_slice(weights.embedding.row(token.index()));
        let layers = weights.layers.iter().zip(&mut self.keys).zip(&mut self.values);
        for ((layer, keys), values) in layers {
            rms_norm(stream, &layer.attention_norm, constants.norm_epsilon, normalised);
            apply(&layer.query, normalised, query);
            apply(&layer.key, normalised, key);
            apply(&layer.value, normalised, value);
            rotate(mathematics, query, head_width, position.0, constants.rotary_base);
            rotate(mathematics, key, head_width, position.0, constants.rotary_base);
            keys.extend_from_slice(key);
            values.extend_from_slice(value);
            for (head, received) in attended.chunks_exact_mut(head_width).enumerate() {
                let offset = (head / shape.group()) * head_width;
                let own = &query[head * head_width..(head + 1) * head_width];
                gathered.clear();
                for earlier in 0..positions {
                    let start = earlier * key_value_width + offset;
                    gathered.extend_from_slice(&keys[start..start + head_width]);
                }
                scores.resize(positions, 0.0);
                product(gathered, head_width, own, scores);
                for score in scores.iter_mut() {
                    *score /= scale;
                }
                softmax(mathematics, scores);
                gathered.clear();
                for column in offset..offset + head_width {
                    gathered.extend(
                        (0..positions).map(|earlier| values[earlier * key_value_width + column]),
                    );
                }
                product(gathered, positions, scores, received);
            }
            apply(&layer.output, attended, added);
            add(stream, added);
            rms_norm(stream, &layer.feed_forward_norm, constants.norm_epsilon, normalised);
            apply(&layer.gate, normalised, gate);
            apply(&layer.up, normalised, up);
            gated(mathematics, gate, up);
            apply(&layer.down, gate, added);
            add(stream, added);
        }
        rms_norm(stream, &weights.final_norm, constants.norm_epsilon, normalised);
        apply(model.classifier(), normalised, logits);
        self.position += 1;
        Ok(&self.scratch.logits)
    }
}

/// `matrix` times `input` into `output`.
fn apply(matrix: &FloatMatrix, input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), matrix.columns(), "an input as long as a row");
    assert_eq!(output.len(), matrix.rows(), "an output as long as a column");
    product(matrix.entries(), matrix.columns(), input, output);
}

/// The rows of `columns` entries in `rows`, each times `input`, into
/// `output`: every entry a dot product summed from +0 in index order, a
/// rounding after every multiplication and every addition.
fn product(rows: &[f32], columns: usize, input: &[f32], output: &mut [f32]) {
    if columns == 0 {
        output.fill(0.0);
        return;
    }
    for (entry, row) in output.iter_mut().zip(rows.chunks_exact(columns)) {
        *entry = dot(row, input);
    }
}

/// Adds `added` to the residual stream, entry by entry.
fn add(stream: &mut [f32], added: &[f32]) {
    for (x, a) in stream.iter_mut().zip(added) {
        *x += a;
    }
}
