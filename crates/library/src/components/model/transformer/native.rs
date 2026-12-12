//! The whole model computed natively: what the terms compute, in the same
//! arithmetic and with the same roundings.

use lambda_term::option::named_option;

use super::weights::{BlockWeights, FeedForwardWeights, Weights};
use crate::components::model::attention::native::{
    Mask, attention, select_hard, select_normalised,
};
use crate::components::model::layer::native::{
    Sequence, embed, linear, positive_part, residual, unembed,
};
use crate::number::{Integer, Natural};
use crate::reference::ReferenceOverflow;

/// A rule of selection, as a native function: from a position's scores and
/// the values of the positions it looks at, the row the position receives.
pub(crate) trait Rule<const D: usize>:
    Fn(&[Integer], &[[Integer; D]]) -> Result<[Integer; D], ReferenceOverflow>
{
}

impl<F, const D: usize> Rule<D> for F where
    F: Fn(&[Integer], &[[Integer; D]]) -> Result<[Integer; D], ReferenceOverflow>
{
}

/// `W₂ relu(W₁ x + b₁) + b₂` for every position `x`.
pub(crate) fn feed_forward<const T: usize, const D: usize, const H: usize>(
    scale: u64,
    layer: &FeedForwardWeights<D, H>,
    sequence: &Sequence<T, D>,
) -> Sequence<T, D> {
    let hidden = positive_part(&linear(scale, &layer.hidden, &layer.hidden_bias, sequence));
    linear(scale, &layer.output, &layer.output_bias, &hidden)
}

/// One block: the head's selections added to the sequence, then the
/// feed-forward layer's output added to that.
///
/// # Errors
///
/// Fails where `select` does.
pub(crate) fn block<const T: usize, const D: usize, const K: usize, const H: usize>(
    select: &impl Rule<D>,
    mask: Mask,
    scale: u64,
    weights: &BlockWeights<D, K, H>,
    sequence: &Sequence<T, D>,
) -> Result<Sequence<T, D>, ReferenceOverflow> {
    let attended = attention(select, mask, scale, &weights.attention, sequence)?;
    let mixed = residual(sequence, &attended);
    Ok(residual(&mixed, &feed_forward(scale, &weights.feed_forward, &mixed)))
}

/// The whole model: the tokens embedded, every block in order, and the
/// token chosen at every position.
///
/// # Errors
///
/// Fails where `select` does.
pub(crate) fn forward<
    const V: usize,
    const T: usize,
    const D: usize,
    const K: usize,
    const H: usize,
>(
    select: &impl Rule<D>,
    mask: Mask,
    scale: u64,
    weights: &Weights<V, T, D, K, H>,
    tokens: &[Natural; T],
) -> Result<[Natural; T], ReferenceOverflow> {
    let mut sequence = embed(&weights.embedding, &weights.positions, tokens);
    for weights in &weights.blocks {
        sequence = block(select, mask, scale, weights, &sequence)?;
    }
    Ok(unembed(&weights.unembedding, &sequence))
}

/// Which rule of selection a model's heads use.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SelectionRule {
    /// The value of the position with the greatest score, the first of
    /// several: [`select_hard`](crate::Attention::select_hard).
    Hard,
    /// The values weighted by the positive parts of the scores over their
    /// sum: [`select_normalised`](crate::Attention::select_normalised).
    Normalised,
}

named_option! {
    SelectionRule: "rule of selection" {
        Hard => "hard",
        Normalised => "normalised",
    }
}

impl<const V: usize, const T: usize, const D: usize, const K: usize, const H: usize>
    Weights<V, T, D, K, H>
{
    /// The token the model chooses at every position of `tokens`, with the
    /// weights read at scale `S` and the heads selecting by `rule`,
    /// computed natively: exactly what the term
    /// [`forward_hard`](crate::Transformers::forward_hard) or
    /// [`forward_normalised`](crate::Transformers::forward_normalised)
    /// gives at the same scale.
    ///
    /// # Panics
    ///
    /// Panics if there are no positions (`T = 0`) and the model has
    /// blocks: a head needs at least one position to select from.
    #[must_use]
    pub fn forward<const S: usize>(
        &self,
        rule: SelectionRule,
        tokens: &[Natural; T],
    ) -> [Natural; T] {
        let scale = S as u64;
        forward(&self::rule(rule, scale), Mask::Unmasked, scale, self, tokens)
            .unwrap_or_else(|_| unreachable!("the native rules do not overflow"))
    }

    /// The same with the causal mask, every position choosing among itself
    /// and the positions before it: exactly what the term
    /// [`forward_causal_hard`](crate::Transformers::forward_causal_hard) or
    /// [`forward_causal_normalised`](crate::Transformers::forward_causal_normalised)
    /// gives. The token chosen at a position does not depend on the
    /// tokens after it.
    ///
    /// # Panics
    ///
    /// As [`forward`](Self::forward).
    #[must_use]
    pub fn forward_causal<const S: usize>(
        &self,
        rule: SelectionRule,
        tokens: &[Natural; T],
    ) -> [Natural; T] {
        let scale = S as u64;
        forward(&self::rule(rule, scale), Mask::Causal, scale, self, tokens)
            .unwrap_or_else(|_| unreachable!("the native rules do not overflow"))
    }
}

/// One of the rules of the [attention group](crate::Attention), as a
/// native function.
pub(in crate::components::model) fn rule<const D: usize>(
    rule: SelectionRule,
    scale: u64,
) -> impl Rule<D> {
    move |scores: &[Integer], values: &[[Integer; D]]| {
        Ok(match rule {
            SelectionRule::Hard => select_hard(scores, values),
            SelectionRule::Normalised => select_normalised(scale, scores, values),
        })
    }
}
