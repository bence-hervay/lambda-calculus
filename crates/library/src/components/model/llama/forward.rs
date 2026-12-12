//! The model run forward natively, one position at a time, with a cache
//! of keys and values.

use std::fmt;

use super::native::{apply, attend, gated, normalise, residual, rotate};
use super::weights::ModelWeights;
use crate::TokenId;
use crate::number::Integer;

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

/// The keys and the values of one block, a row a position.
#[derive(Clone, Default)]
struct Kept {
    keys: Vec<Vec<Integer>>,
    values: Vec<Vec<Integer>>,
}

/// A model run forward natively, one position after another, keeping the
/// keys and the values of every position: the definition of what the
/// model's terms compute, with every quantity an exact [`Integer`].
///
/// At a position, for every block: the stream normalised; the query, the
/// key and the value by their matrices; the query and the key turned by
/// the position's rotary angles; the key and the value kept; every query
/// head attending to the keys and values of its key-value head; the heads'
/// output added to the stream; the stream normalised again; the gated
/// unit of the gate and the up projection; the down projection added to
/// the stream. After the blocks, the stream normalised once more and the
/// classifier's score for every token.
pub struct ModelForward<'weights> {
    weights: &'weights ModelWeights,
    kept: Vec<Kept>,
    position: usize,
}

impl<'weights> ModelForward<'weights> {
    /// A pass of `weights` at the first position.
    #[must_use]
    pub fn new(weights: &'weights ModelWeights) -> Self {
        Self { weights, kept: vec![Kept::default(); weights.shape().layers()], position: 0 }
    }

    /// The position the next step computes: how many it has computed.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// Forgets every position, to start a new sequence.
    pub fn reset(&mut self) {
        self.kept.iter_mut().for_each(|kept| *kept = Kept::default());
        self.position = 0;
    }

    /// Computes the next position with `token` at it, and gives every
    /// token's score for the position after.
    ///
    /// # Errors
    ///
    /// Fails if `token` is past the vocabulary or the context is full, and
    /// changes nothing then.
    pub fn step(&mut self, token: TokenId) -> Result<Vec<Integer>, ForwardError> {
        let weights = self.weights;
        let shape = weights.shape();
        let widths = weights.widths();
        if token.index() >= shape.vocabulary() {
            return Err(ForwardError::TokenOutOfRange { token, vocabulary: shape.vocabulary() });
        }
        if self.position >= shape.context() {
            return Err(ForwardError::ContextFull { context: shape.context() });
        }
        let head_width = shape.head_width();
        let angles = weights.rotary().row(self.position);
        let mut stream = weights.embedding(token).to_vec();
        let normalisation = |stream: &[Integer]| {
            let places = widths.normalisation_places();
            normalise(stream, weights.epsilon(), widths.norm_reciprocal, places)
        };
        for (layer, kept) in weights.layers().iter().zip(&mut self.kept) {
            let normalised = normalisation(&stream);
            let query = rotate(&apply(&layer.query, &normalised), angles, widths.rotary);
            kept.keys.push(rotate(&apply(&layer.key, &normalised), angles, widths.rotary));
            kept.values.push(apply(&layer.value, &normalised));
            let attended: Vec<Integer> = (0..shape.heads())
                .flat_map(|head| {
                    let query = &query[head * head_width..][..head_width];
                    let offset = (head / shape.group()) * head_width;
                    let keys = columns(&kept.keys, offset, head_width);
                    let values = columns(&kept.values, offset, head_width);
                    attend(
                        query,
                        &keys,
                        &values,
                        weights.powers(),
                        widths.exponent_places(),
                        widths.attention_reciprocal_fraction(),
                        widths.attended_places(),
                    )
                })
                .collect();
            stream = residual(&stream, &apply(&layer.output, &attended));
            let normalised = normalisation(&stream);
            let gate = apply(&layer.gate, &normalised);
            let up = apply(&layer.up, &normalised);
            let hidden = gated(&gate, &up, weights.gates(), widths.hidden_places());
            stream = residual(&stream, &apply(&layer.down, &hidden));
        }
        let normalised = normalisation(&stream);
        self.position += 1;
        Ok(apply(weights.classifier(), &normalised))
    }
}

/// The entries `offset` to `offset + width` of every row of `rows`.
fn columns(rows: &[Vec<Integer>], offset: usize, width: usize) -> Vec<&[Integer]> {
    rows.iter().map(|row| &row[offset..][..width]).collect()
}
