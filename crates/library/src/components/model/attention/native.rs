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

/// What one head adds to every position, exactly, at twice the scale: its
/// output projection applied to what `select` makes of every position's
/// scores against the keys the mask lets it look at and the values of the
/// same positions.
///
/// # Errors
///
/// Fails where `select` does.
pub(crate) fn head_output<const T: usize, const D: usize, const K: usize>(
    select: &impl Fn(&[Integer], &[[Integer; K]]) -> Result<[Integer; K], ReferenceOverflow>,
    mask: Mask,
    scale: u64,
    head: &HeadWeights<D, K>,
    sequence: &Sequence<T, D>,
) -> Result<Sequence<T, D>, ReferenceOverflow> {
    let queries = project(scale, &head.query, sequence);
    let keys = project(scale, &head.key, sequence);
    let values = project(scale, &head.value, sequence);
    let rows = scores(&queries, &keys);
    let mut added = Vec::with_capacity(T);
    for (position, row) in rows.iter().enumerate() {
        let visible = mask.visible(position, T);
        let received = select(&row[..visible], &values[..visible])?;
        added.push(head.output.each_ref().map(|weights| dot(weights, &received)));
    }
    Ok(added.try_into().unwrap_or_else(|_| unreachable!("one row a position")))
}

/// The heads on a sequence: what each adds to every position, added up
/// exactly and rounded once. No heads add nothing.
///
/// # Errors
///
/// Fails where `select` does.
pub(crate) fn heads<const T: usize, const D: usize, const K: usize>(
    select: impl Fn(&[Integer], &[[Integer; K]]) -> Result<[Integer; K], ReferenceOverflow>,
    mask: Mask,
    scale: u64,
    heads: &[HeadWeights<D, K>],
    sequence: &Sequence<T, D>,
) -> Result<Sequence<T, D>, ReferenceOverflow> {
    let mut sum: Sequence<T, D> = std::array::from_fn(|_| std::array::from_fn(|_| Integer::zero()));
    for head in heads {
        let added = head_output(&select, mask, scale, head, sequence)?;
        for (total, row) in sum.iter_mut().zip(added) {
            for (entry, addend) in total.iter_mut().zip(row) {
                *entry = &*entry + &addend;
            }
        }
    }
    Ok(sum.map(|row| row.map(|entry| entry.shift_right_rounded(scale))))
}

/// One head on a sequence: the heads of a layer that has only it.
///
/// # Errors
///
/// Fails where `select` does.
pub(crate) fn attention<const T: usize, const D: usize, const K: usize>(
    select: impl Fn(&[Integer], &[[Integer; K]]) -> Result<[Integer; K], ReferenceOverflow>,
    mask: Mask,
    scale: u64,
    head: &HeadWeights<D, K>,
    sequence: &Sequence<T, D>,
) -> Result<Sequence<T, D>, ReferenceOverflow> {
    heads(select, mask, scale, std::slice::from_ref(head), sequence)
}
