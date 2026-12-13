//! The forward pass in `f32`, one position at a time, with a cache of the
//! keys and values of the positions before.

use std::fmt;

use super::mathematics::Mathematics;
use super::operations::{gated, rms_norm, rotate, softmax};
use super::steps::{FloatProduct, FloatSteps, NativeFloatSteps};
use crate::journal::ModelPart;
use crate::model::{FloatMatrix, FloatModel, Position, Tensor, TokenId};
use crate::staged::Step;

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
        self.step_with(token, &mut NativeFloatSteps)
    }

    /// [`step`](Self::step), with every product of a matrix and a vector
    /// computed by `steps`, and every other step named to it by its kind:
    /// the weights' products as [`Step::FloatWeightProduct`], a head's
    /// keys times its query as [`Step::Scores`], and its values, column by
    /// column, times its weights as [`Step::WeightedValues`].
    ///
    /// # Errors
    ///
    /// Fails, and changes nothing, if `token` is past the vocabulary or
    /// the context is full, and where `steps` fails.
    pub fn step_with<S: FloatSteps>(
        &mut self,
        token: TokenId,
        steps: &mut S,
    ) -> Result<&[f32], S::Error> {
        let (model, mathematics) = (self.model, self.mathematics);
        let shape = model.shape();
        if token.index() >= shape.vocabulary() {
            let vocabulary = shape.vocabulary();
            return Err(ForwardError::TokenOutOfRange { token, vocabulary }.into());
        }
        if self.position >= shape.context() {
            return Err(ForwardError::ContextFull { context: shape.context() }.into());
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
        let count = |count: usize| count as u64;
        let (width, hidden) = (shape.width(), shape.hidden());
        steps.native(Step::Embedding, count(width), || {
            stream.copy_from_slice(weights.embedding.row(token.index()));
        });
        let layers = weights.layers.iter().zip(&mut self.keys).zip(&mut self.values);
        for (number, ((layer, keys), values)) in layers.enumerate() {
            let part = |tensor| ModelPart::layer(tensor, number);
            steps.native(Step::Normalisation, count(4 * width + 4), || {
                rms_norm(stream, &layer.attention_norm, constants.norm_epsilon, normalised);
            });
            apply(steps, &layer.query, part(Tensor::Query), normalised, query)?;
            apply(steps, &layer.key, part(Tensor::Key), normalised, key)?;
            apply(steps, &layer.value, part(Tensor::Value), normalised, value)?;
            // A pair's angle (a power, a reciprocal, a product, a cosine
            // and a sine), four products and two sums.
            steps.native(Step::Rotation, count(11 * (width + key_value_width) / 2), || {
                rotate(mathematics, query, head_width, position.0, constants.rotary_base);
                rotate(mathematics, key, head_width, position.0, constants.rotary_base);
                keys.extend_from_slice(key);
                values.extend_from_slice(value);
            });
            for (head, received) in attended.chunks_exact_mut(head_width).enumerate() {
                let offset = (head / shape.group()) * head_width;
                let own = &query[head * head_width..(head + 1) * head_width];
                gathered.clear();
                for earlier in 0..positions {
                    let start = earlier * key_value_width + offset;
                    gathered.extend_from_slice(&keys[start..start + head_width]);
                }
                scores.resize(positions, 0.0);
                let product = FloatProduct {
                    step: Step::Scores,
                    part: None,
                    rows: gathered,
                    columns: head_width,
                    input: own,
                };
                steps.product(product, scores)?;
                // A quotient, a comparison, a difference, an exponential, a
                // sum and a quotient a score.
                steps.native(Step::Softmax, count(6 * positions), || {
                    for score in scores.iter_mut() {
                        *score /= scale;
                    }
                    softmax(mathematics, scores);
                });
                gathered.clear();
                for column in offset..offset + head_width {
                    gathered.extend(
                        (0..positions).map(|earlier| values[earlier * key_value_width + column]),
                    );
                }
                let product = FloatProduct {
                    step: Step::WeightedValues,
                    part: None,
                    rows: gathered,
                    columns: positions,
                    input: scores,
                };
                steps.product(product, received)?;
            }
            apply(steps, &layer.output, part(Tensor::Output), attended, added)?;
            steps.native(Step::Residual, count(width), || add(stream, added));
            steps.native(Step::Normalisation, count(4 * width + 4), || {
                rms_norm(stream, &layer.feed_forward_norm, constants.norm_epsilon, normalised);
            });
            apply(steps, &layer.gate, part(Tensor::Gate), normalised, gate)?;
            apply(steps, &layer.up, part(Tensor::Up), normalised, up)?;
            // A negation, an exponential, a sum, a quotient and two
            // products an entry.
            steps.native(Step::GatedUnit, count(6 * hidden), || gated(mathematics, gate, up));
            apply(steps, &layer.down, part(Tensor::Down), gate, added)?;
            steps.native(Step::Residual, count(width), || add(stream, added));
        }
        steps.native(Step::Normalisation, count(4 * width + 4), || {
            rms_norm(stream, &weights.final_norm, constants.norm_epsilon, normalised);
        });
        apply(steps, model.classifier(), ModelPart::model(Tensor::Classifier), normalised, logits)?;
        self.position += 1;
        Ok(&self.scratch.logits)
    }
}

/// `matrix` times `input` into `output`, by `steps`, as a step of
/// [`Step::FloatWeightProduct`].
fn apply<S: FloatSteps>(
    steps: &mut S,
    matrix: &FloatMatrix,
    part: ModelPart,
    input: &[f32],
    output: &mut [f32],
) -> Result<(), S::Error> {
    assert_eq!(input.len(), matrix.columns(), "an input as long as a row");
    assert_eq!(output.len(), matrix.rows(), "an output as long as a column");
    let product = FloatProduct {
        step: Step::FloatWeightProduct,
        part: Some(part),
        rows: matrix.entries(),
        columns: matrix.columns(),
        input,
    };
    steps.product(product, output)
}

/// Adds `added` to the residual stream, entry by entry.
fn add(stream: &mut [f32], added: &[f32]) {
    for (x, a) in stream.iter_mut().zip(added) {
        *x += a;
    }
}
