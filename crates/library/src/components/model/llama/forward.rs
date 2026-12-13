//! The model run forward one position at a time, with a cache of keys and
//! values, as a straight line of component applications through an
//! evaluator.

use std::convert::Infallible;
use std::fmt;

use super::components::{Append, Apply, Attend, Embed, Gated, Normalise, Residual, Rotate, Slice};
use super::weights::ModelWeights;
use crate::TokenId;
use crate::evaluation::{Evaluator, HeldName, Kept, Native, SharedValue, TermCell};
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

/// Why a step through an evaluator failed: the position could not be
/// computed, or the evaluator failed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum StepError<E> {
    /// The position could not be computed.
    Forward(ForwardError),
    /// The evaluator failed on an application.
    Evaluation(E),
}

impl<E: fmt::Display> fmt::Display for StepError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Forward(error) => error.fmt(formatter),
            Self::Evaluation(error) => write!(formatter, "the evaluator failed: {error}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for StepError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Forward(error) => Some(error),
            Self::Evaluation(error) => Some(error),
        }
    }
}

/// The keys and the values one key-value head of one block has kept, a
/// row of the head's width a position, each [`Kept`] under its name
/// (`layer 3 head 1 keys`), so that a journal refers to them without
/// copying them.
#[derive(Clone, PartialEq, Debug)]
pub struct HeadCache {
    /// The keys, turned by their positions' angles.
    pub keys: Kept<Vec<Integer>>,
    /// The values.
    pub values: Kept<Vec<Integer>>,
}

impl HeadCache {
    /// The empty cache of key-value head `head` of block `layer`.
    fn new(layer: usize, head: usize) -> Self {
        let named =
            |what: &str| Kept::new(HeldName::new(format!("layer {layer} head {head} {what}")));
        Self { keys: named("keys"), values: named("values") }
    }
}

/// A model run forward one position after another, keeping the keys and
/// the values of every position: the definition of what the model's
/// terms compute, with every quantity an exact [`Integer`].
///
/// At a position, the token's row of the embedding; then for every block:
/// the stream normalised; the query, the key and the value by their
/// matrices; the query and the key turned by the position's rotary
/// angles; the key and the value cut into their heads and kept; the query
/// cut into its heads, each attending to the keys and values of its
/// key-value head; what the heads receive joined and its output added to
/// the stream; the stream normalised again; the gated unit of the gate and
/// the up projection; the down projection added to the stream. After the
/// blocks, the stream normalised once more and the classifier's score for
/// every token.
///
/// Every one of those is an application of a [component](super::components)
/// through an [`Evaluator`], the lookup, the cuts and the joins included,
/// so that every value a step passes is the result of an application or a
/// constant held by name: [`step`](Self::step) computes them natively,
/// [`step_with`](Self::step_with) through the evaluator given, which may
/// reduce any of them as a term instead. The weights and the tables are
/// passed [held](crate::evaluation::Held) and the cache
/// [kept](crate::evaluation::Kept), never copied.
pub struct ModelForward<'weights> {
    weights: &'weights ModelWeights,
    cache: Vec<Vec<HeadCache>>,
    position: usize,
}

impl<'weights> ModelForward<'weights> {
    /// A pass of `weights` at the first position.
    #[must_use]
    pub fn new(weights: &'weights ModelWeights) -> Self {
        let shape = weights.shape();
        let cache = (0..shape.layers())
            .map(|layer| {
                (0..shape.key_value_heads()).map(|head| HeadCache::new(layer, head)).collect()
            })
            .collect();
        Self { weights, cache, position: 0 }
    }

    /// The position the next step computes: how many it has computed.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// What key-value head `head` of block `layer` has kept.
    ///
    /// # Panics
    ///
    /// Panics if `layer` or `head` is past the model's.
    #[must_use]
    pub fn cache(&self, layer: usize, head: usize) -> &HeadCache {
        &self.cache[layer][head]
    }

    /// Forgets every position, to start a new sequence.
    pub fn reset(&mut self) {
        self.truncate(0);
        self.position = 0;
    }

    /// Computes the next position with `token` at it natively, and gives
    /// every token's score for the position after.
    ///
    /// # Errors
    ///
    /// Fails if `token` is past the vocabulary or the context is full, and
    /// changes nothing then.
    pub fn step(&mut self, token: TokenId) -> Result<Vec<Integer>, ForwardError> {
        self.step_with(&mut Native, token).map_err(ForwardError::from)
    }

    /// Computes the next position with `token` at it through `evaluator`,
    /// and gives every token's score for the position after.
    ///
    /// # Errors
    ///
    /// Fails if `token` is past the vocabulary or the context is full, or
    /// if the evaluator fails, and changes nothing then.
    pub fn step_with<E: Evaluator>(
        &mut self,
        evaluator: &mut E,
        token: TokenId,
    ) -> Result<Vec<Integer>, StepError<E::Error>> {
        let advanced = self.advance(evaluator, token);
        let scored = advanced.and_then(|stream| match self.scores(evaluator, stream) {
            Ok(logits) => Ok(logits),
            Err(error) => {
                self.position -= 1;
                self.truncate(self.position);
                Err(StepError::Evaluation(error))
            }
        });
        evaluator.finish_step();
        scored
    }

    /// Computes the next position with `token` at it through `evaluator`,
    /// keeping its keys and values, without the scores of the position
    /// after: a position of a text recomputed whole, whose last position
    /// alone is read.
    #[cfg(test)]
    pub(super) fn advance_with<E: Evaluator>(
        &mut self,
        evaluator: &mut E,
        token: TokenId,
    ) -> Result<(), StepError<E::Error>> {
        let advanced = self.advance(evaluator, token).map(drop);
        evaluator.finish_step();
        advanced
    }

    /// The blocks at the next position, which they keep the keys and the
    /// values of: the stream they leave.
    fn advance<E: Evaluator>(
        &mut self,
        evaluator: &mut E,
        token: TokenId,
    ) -> Result<Vec<Integer>, StepError<E::Error>> {
        let shape = self.weights.shape();
        if token.index() >= shape.vocabulary() {
            let vocabulary = shape.vocabulary();
            return Err(StepError::Forward(ForwardError::TokenOutOfRange { token, vocabulary }));
        }
        if self.position >= shape.context() {
            let context = shape.context();
            return Err(StepError::Forward(ForwardError::ContextFull { context }));
        }
        match self.blocks(evaluator, token) {
            Ok(stream) => {
                self.position += 1;
                Ok(stream)
            }
            Err(error) => {
                self.truncate(self.position);
                Err(StepError::Evaluation(error))
            }
        }
    }

    /// Drops what every head has kept from position `length` on.
    fn truncate(&mut self, length: usize) {
        for head in self.cache.iter_mut().flatten() {
            head.keys.truncate(length);
            head.values.truncate(length);
        }
    }

    /// The blocks at the current position, keeping its keys and values:
    /// the stream they leave.
    fn blocks<E: Evaluator>(
        &mut self,
        evaluator: &mut E,
        token: TokenId,
    ) -> Result<Vec<Integer>, E::Error> {
        let weights = self.weights;
        let (shape, widths) = (weights.shape(), weights.widths());
        let head_width = shape.head_width();
        let angles = weights.rotary_row(self.position);
        let (epsilon, rotary) = (weights.epsilon(), &widths.rotary);
        let (normalisation, norm_reciprocal) =
            (widths.normalisation_places(), widths.norm_reciprocal);
        let (exponent, attended) = (widths.exponent_places(), widths.attended_places());
        let attention_reciprocal = widths.attention_reciprocal_fraction();
        let hidden_places = widths.hidden_places();
        let token = token.index() as u64;
        let mut stream = evaluator.apply::<Embed>((weights.embedding_table(), &token))?;
        let width = head_width as u64;
        let start = |head: usize| (head * head_width) as u64;
        for (layer, cache) in weights.layers().iter().zip(&mut self.cache) {
            let normalised = evaluator.apply::<Normalise>((
                epsilon,
                &norm_reciprocal,
                &normalisation,
                &stream,
            ))?;
            let query = evaluator.apply::<Apply>((&layer.query, &normalised))?;
            let query = evaluator.apply::<Rotate>((rotary, angles, &query))?;
            let key = evaluator.apply::<Apply>((&layer.key, &normalised))?;
            let key = evaluator.apply::<Rotate>((rotary, angles, &key))?;
            let value = evaluator.apply::<Apply>((&layer.value, &normalised))?;
            let (key_cell, value_cell, query_cell) =
                (TermCell::new(), TermCell::new(), TermCell::new());
            let key = SharedValue::new(&key, &key_cell);
            let value = SharedValue::new(&value, &value_cell);
            let query = SharedValue::new(&query, &query_cell);
            for (index, head) in cache.iter_mut().enumerate() {
                head.keys.push(evaluator.apply::<Slice>((&start(index), &width, key))?);
                head.values.push(evaluator.apply::<Slice>((&start(index), &width, value))?);
            }
            let mut received = Vec::with_capacity(shape.heads());
            for index in 0..shape.heads() {
                let query = evaluator.apply::<Slice>((&start(index), &width, query))?;
                let head = &cache[index / shape.group()];
                received.push(evaluator.apply::<Attend>((
                    &exponent,
                    weights.powers(),
                    &attention_reciprocal,
                    &attended,
                    &query,
                    &head.keys,
                    &head.values,
                ))?);
            }
            // Joined from the last head back, so that every append walks
            // one head.
            let mut heads = received.pop().unwrap_or_else(|| unreachable!("a model has heads"));
            while let Some(head) = received.pop() {
                heads = evaluator.apply::<Append>((&head, &heads))?;
            }
            let output = evaluator.apply::<Apply>((&layer.output, &heads))?;
            stream = evaluator.apply::<Residual>((&stream, &output))?;
            let normalised = evaluator.apply::<Normalise>((
                epsilon,
                &norm_reciprocal,
                &normalisation,
                &stream,
            ))?;
            let gate = evaluator.apply::<Apply>((&layer.gate, &normalised))?;
            let up = evaluator.apply::<Apply>((&layer.up, &normalised))?;
            let hidden = evaluator.apply::<Gated>((weights.gates(), &hidden_places, &gate, &up))?;
            let down = evaluator.apply::<Apply>((&layer.down, &hidden))?;
            stream = evaluator.apply::<Residual>((&stream, &down))?;
        }
        Ok(stream)
    }

    /// Every token's score after `stream`: the final normalisation and the
    /// classifier.
    fn scores<E: Evaluator>(
        &self,
        evaluator: &mut E,
        stream: Vec<Integer>,
    ) -> Result<Vec<Integer>, E::Error> {
        let weights = self.weights;
        let widths = weights.widths();
        let (normalisation, norm_reciprocal) =
            (widths.normalisation_places(), widths.norm_reciprocal);
        let epsilon = weights.epsilon();
        let normalised =
            evaluator.apply::<Normalise>((epsilon, &norm_reciprocal, &normalisation, &stream))?;
        evaluator.apply::<Apply>((weights.classifier(), &normalised))
    }
}

/// A step that cannot fail but by its position.
impl From<StepError<Infallible>> for ForwardError {
    fn from(error: StepError<Infallible>) -> Self {
        match error {
            StepError::Forward(error) => error,
            StepError::Evaluation(never) => match never {},
        }
    }
}
