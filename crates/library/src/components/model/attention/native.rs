//! One head computed natively: what the terms compute, in the same
//! arithmetic and with the same roundings.

use super::head::HeadWeights;
use crate::components::model::layer::native::{Sequence, dot, first_greatest, project};
use crate::number::Integer;
use crate::reference::ReferenceOverflow;

/// The exact dot product of every query with every key: integers of twice
/// the scale, not rounded.
pub(crate) fn scores<const T: usize, const U: usize, const K: usize>(
    queries: &Sequence<T, K>,
    keys: &Sequence<U, K>,
) -> [[Integer; U]; T] {
    queries.each_ref().map(|query| keys.each_ref().map(|key| dot(key, query)))
}

/// Which positions every position of a head may look at.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Mask {
    /// All of them.
    Unmasked,
    /// The position itself and the ones before it.
    Causal,
}

impl Mask {
    /// How many positions, from the first, the position `position` of
    /// `positions` may look at.
    pub(crate) const fn visible(self, position: usize, positions: usize) -> usize {
        match self {
            Self::Unmasked => positions,
            Self::Causal => position + 1,
        }
    }
}

/// Every row of `scores` cut to the scores a causal head looks at: row `i`
/// to its first `i + 1` entries.
pub(crate) fn causal_scores<const T: usize>(scores: &[[Integer; T]; T]) -> [Vec<Integer>; T] {
    std::array::from_fn(|position| scores[position][..=position].to_vec())
}

/// The row of `values` at the first greatest score, the values taken in
/// order with the scores.
///
/// # Panics
///
/// Panics if there are no scores: there is nothing to select from, and
/// the term gives the empty row, which is no row of width `D`.
pub(crate) fn select_hard<const D: usize>(
    scores: &[Integer],
    values: &[[Integer; D]],
) -> [Integer; D] {
    assert!(!scores.is_empty(), "a selection needs at least one position");
    values[first_greatest(scores)].clone()
}

/// The rows of `values` weighted by the positive parts of the scores over
/// their sum, each weight rounded once at `scale` and zero where the sum is
/// zero; the weighted rows added up exactly and every entry rounded once.
///
/// # Panics
///
/// Panics if there are no positions, as [`select_hard`] does.
pub(crate) fn select_normalised<const D: usize>(
    scale: u64,
    scores: &[Integer],
    values: &[[Integer; D]],
) -> [Integer; D] {
    assert!(!scores.is_empty(), "a selection needs at least one position");
    let positive: Vec<Integer> = scores
        .iter()
        .map(|score| if score.is_negative() { Integer::zero() } else { score.clone() })
        .collect();
    let sum: Integer = positive.iter().cloned().sum();
    let weights: Vec<Integer> = positive
        .into_iter()
        .map(|part| part.shift_left(scale).divide_rounded(&sum).unwrap_or_else(Integer::zero))
        .collect();
    std::array::from_fn(|entry| {
        let total: Integer =
            weights.iter().zip(values).map(|(weight, row)| weight * &row[entry]).sum();
        total.shift_right_rounded(scale)
    })
}

/// The head on a sequence: every position's scores against the keys the
/// mask lets it look at, and what `select` makes of them and the values
/// of the same positions.
///
/// # Errors
///
/// Fails where `select` does.
pub(crate) fn attention<const T: usize, const D: usize, const K: usize>(
    select: impl Fn(&[Integer], &[[Integer; D]]) -> Result<[Integer; D], ReferenceOverflow>,
    mask: Mask,
    scale: u64,
    head: &HeadWeights<D, K>,
    sequence: &Sequence<T, D>,
) -> Result<Sequence<T, D>, ReferenceOverflow> {
    let queries = project(scale, &head.query, sequence);
    let keys = project(scale, &head.key, sequence);
    let values = project(scale, &head.value, sequence);
    let rows = scores(&queries, &keys);
    let mut selected = Vec::with_capacity(T);
    for (position, row) in rows.iter().enumerate() {
        let visible = mask.visible(position, T);
        selected.push(select(&row[..visible], &values[..visible])?);
    }
    Ok(selected.try_into().unwrap_or_else(|_| unreachable!("one row a position")))
}
