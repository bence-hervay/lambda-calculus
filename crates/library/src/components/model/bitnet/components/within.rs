//! The candidates of a step's scores that a draw can give.

use super::classify::{Scored, ScoredValue};
use crate::evaluation::{Component, Evaluator, Passed};
use crate::number::{Integer, Natural};
use crate::typed::number::Binary;

/// `model_bitnet_within entries scores`: the candidates of `scores` whose
/// logits are fewer than `entries` below the greatest, with their scores
/// and their logits, in order; every candidate if `entries` is zero, the
/// reach of a model that only chooses.
///
/// A draw by a table of `entries` weights or fewer gives a logit at or
/// below the greatest less `entries` no weight, and the library's sampler
/// draws a number below the total of the weights and passes over a zero
/// without drawing: over the candidates left it draws the same token and
/// leaves the generator in the same state, whatever the candidates it
/// passed over. A step's first pass keeps every token that may be within
/// its reach, and most of them are not, by far; this keeps the scores a
/// step gives as few as the tokens a draw can give.
pub struct Within<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Within<P, W> {
    const NAME: &'static str = "model_bitnet_within";
    type Arguments = (Binary, Scored<P, W>);
    type Result = Scored<P, W>;

    fn native<E: Evaluator>(
        _: &mut E,
        (entries, scores): Passed<'_, Self>,
    ) -> Result<ScoredValue<P, W>, E::Error> {
        Ok(within(entries, scores))
    }
}

/// The meaning of `model_bitnet_within entries scores`: the greatest of
/// all the logits, the candidates taken while all three lists last.
fn within<const P: usize, const W: usize>(
    entries: &Natural,
    scores: &ScoredValue<P, W>,
) -> ScoredValue<P, W> {
    if entries.is_zero() {
        return scores.clone();
    }
    let (tokens, (values, logits)) = scores;
    let greatest = logits.iter().max().cloned().unwrap_or_default();
    let floor = greatest - Integer::from(entries.clone());
    let mut kept: ScoredValue<P, W> = (Vec::new(), (Vec::new(), Vec::new()));
    for ((token, value), logit) in tokens.iter().zip(values).zip(logits) {
        if *logit > floor {
            kept.0.push(*token);
            kept.1.0.push(*value);
            kept.1.1.push(logit.clone());
        }
    }
    kept
}
