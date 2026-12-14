//! A `BitNet` model run forward one position at a time, with a cache of
//! keys and values, as a straight line of component applications through
//! an evaluator.

use super::components::{Classify, Embed, Lookup, attention_part, feed_forward_part};
use super::model::ModelWeights;
use crate::TokenId;
use crate::components::float::components::Normalise;
use crate::components::model::llama::{ForwardError, StepError};
use crate::evaluation::{Evaluator, HeldName, Kept, Native};
use crate::number::{FixedExponential, Floating};

/// The keys and the values one key-value head of one layer has kept, a
/// row of the head's width a position, each [`Kept`] under its name
/// (`layer 3 head 1 keys`), so that a journal refers to them without
/// copying them.
#[derive(Clone, PartialEq, Debug)]
pub struct HeadCache<const P: usize, const W: usize> {
    /// The keys, turned by their positions' angles.
    pub keys: Kept<Vec<Floating<P, W>>>,
    /// The values.
    pub values: Kept<Vec<Floating<P, W>>>,
}

impl<const P: usize, const W: usize> HeadCache<P, W> {
    /// The empty cache of key-value head `head` of layer `layer`.
    fn new(layer: usize, head: usize) -> Self {
        Self::with_entries(layer, head, Vec::new(), Vec::new())
    }

    /// The cache of key-value head `head` of layer `layer` that has kept
    /// `keys` and `values`, the earliest first.
    pub(super) fn with_entries(
        layer: usize,
        head: usize,
        keys: Vec<Vec<Floating<P, W>>>,
        values: Vec<Vec<Floating<P, W>>>,
    ) -> Self {
        let named = |what: &str| HeldName::new(format!("layer {layer} head {head} {what}"));
        Self {
            keys: Kept::with_entries(named("keys"), keys),
            values: Kept::with_entries(named("values"), values),
        }
    }
}

/// What a step of the forward pass gives: the stream after the final
/// normalisation, which the classifier reads, and the token the
/// classifier finds best.
#[derive(Clone, PartialEq, Debug)]
pub struct Prediction<const P: usize, const W: usize> {
    /// The final normalised stream.
    pub stream: Vec<Floating<P, W>>,
    /// The best token for the next position.
    pub token: TokenId,
}

/// A `BitNet` model run forward one position after another, keeping the
/// keys and the values of every position, in the format of precision `P`
/// and exponent width `W`: binary64 or binary32, the formats with an
/// exponential of their own.
///
/// At a position, the token's row of the embedding, looked up and
/// widened; then for
/// every layer: the stream normalised and quantised; the query, the key
/// and the value by their ternary matrices; the query and the key turned
/// by halves by the position's rotary turns; the key and the value cut
/// into their heads and kept; the query cut into its heads, each attending
/// to the keys and values of its key-value head; what the heads receive
/// joined, normalised, quantised and the output matrix applied, and added
/// to the stream; the stream normalised and quantised again; the gate and
/// up matrices joined by the squared rectifier; that normalised, quantised
/// and the down matrix applied, and added to the stream. After the layers,
/// the stream normalised once more and the classifier's best token, found
/// in two passes.
///
/// Every one of those is an application of a
/// [component](super::components) through an [`Evaluator`], the cuts and
/// the joins included, so that every value a step passes is the result of
/// an application or a constant held by name, and the run's journal is its
/// program: [`step`](Self::step) computes them natively,
/// [`step_with`](Self::step_with) through the evaluator given. The order
/// of the operations is that of `lambda-emulate`'s `BitNet` pass.
pub struct BitNetForward<'weights, const P: usize, const W: usize> {
    weights: &'weights ModelWeights<P, W>,
    cache: Vec<Vec<HeadCache<P, W>>>,
    position: usize,
}

impl<'weights, const P: usize, const W: usize> BitNetForward<'weights, P, W>
where
    Floating<P, W>: FixedExponential,
{
    /// A pass of `weights` at the first position.
    #[must_use]
    pub fn new(weights: &'weights ModelWeights<P, W>) -> Self {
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

    /// What key-value head `head` of layer `layer` has kept.
    ///
    /// # Panics
    ///
    /// Panics if `layer` or `head` is past the model's.
    #[must_use]
    pub fn cache(&self, layer: usize, head: usize) -> &HeadCache<P, W> {
        &self.cache[layer][head]
    }

    /// Forgets every position, to start a new sequence.
    pub fn reset(&mut self) {
        self.truncate(0);
        self.position = 0;
    }

    /// Computes the next position with `token` at it natively.
    ///
    /// # Errors
    ///
    /// Fails if `token` is past the vocabulary or the context is full, and
    /// changes nothing then.
    pub fn step(&mut self, token: TokenId) -> Result<Prediction<P, W>, ForwardError> {
        self.step_with(&mut Native, token).map_err(ForwardError::from)
    }

    /// Computes the next position with `token` at it through `evaluator`.
    ///
    /// # Errors
    ///
    /// Fails if `token` is past the vocabulary or the context is full, or
    /// if the evaluator fails, and changes nothing then.
    pub fn step_with<E: Evaluator>(
        &mut self,
        evaluator: &mut E,
        token: TokenId,
    ) -> Result<Prediction<P, W>, StepError<E::Error>> {
        let shape = self.weights.shape();
        if token.index() >= shape.vocabulary() {
            let vocabulary = shape.vocabulary();
            return Err(StepError::Forward(ForwardError::TokenOutOfRange { token, vocabulary }));
        }
        if self.position >= shape.context() {
            let context = shape.context();
            return Err(StepError::Forward(ForwardError::ContextFull { context }));
        }
        let stepped =
            self.layers(evaluator, token).and_then(|stream| self.classify(evaluator, stream));
        evaluator.finish_step();
        match stepped {
            Ok(step) => {
                self.position += 1;
                Ok(step)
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

    /// The layers at the current position, keeping its keys and values:
    /// the stream they leave.
    fn layers<E: Evaluator>(
        &mut self,
        evaluator: &mut E,
        token: TokenId,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let weights = self.weights;
        let turns = weights.rotary_row(self.position);
        let token = token.index() as u64;
        let row = evaluator.apply::<Lookup>((&weights.classifier().embedding, &token))?;
        let mut stream = evaluator.apply::<Embed<P, W>>((&(), &row))?;
        let constants = weights.constants();
        let (epsilon, floor) = (&constants.epsilon, &constants.floor);
        for (layer, cache) in weights.layers().iter().zip(&mut self.cache) {
            stream = attention_part(evaluator, constants, &layer.attention, turns, cache, &stream)?;
            stream = feed_forward_part(evaluator, epsilon, floor, &layer.feed_forward, &stream)?;
        }
        Ok(stream)
    }

    /// The final normalisation of `stream` and the classifier's best token
    /// after it.
    fn classify<E: Evaluator>(
        &self,
        evaluator: &mut E,
        stream: Vec<Floating<P, W>>,
    ) -> Result<Prediction<P, W>, E::Error> {
        let weights = self.weights;
        let normalised = evaluator.apply::<Normalise<P, W>>((
            &(),
            &weights.constants().epsilon,
            weights.final_gains(),
            &stream,
        ))?;
        let classifier = weights.classifier();
        let token = evaluator.apply::<Classify<P, W>>((
            &(),
            &classifier.factor,
            &classifier.first_pass,
            &classifier.bounds,
            &classifier.embedding,
            &normalised,
        ))?;
        let token = usize::try_from(token)
            .ok()
            .and_then(TokenId::from_index)
            .unwrap_or_else(|| unreachable!("the classifier finds a token of the vocabulary"));
        Ok(Prediction { stream: normalised, token })
    }
}
