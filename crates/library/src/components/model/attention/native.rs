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

/// The row of `values` at the first greatest score.
///
/// # Panics
///
/// Panics if there are no positions: there is nothing to select from, and
/// the term gives the empty row, which is no row of width `D`.
pub(crate) fn select_hard<const T: usize, const D: usize>(
    scores: &[Integer; T],
    values: &Sequence<T, D>,
) -> [Integer; D] {
    assert!(T > 0, "a selection needs at least one position");
    values[first_greatest(scores)].clone()
}

/// The rows of `values` weighted by the positive parts of the scores over
/// their sum, each weight rounded once at `scale` and zero where the sum is
/// zero; the weighted rows added up exactly and every entry rounded once.
///
/// # Panics
///
/// Panics if there are no positions, as [`select_hard`] does.
pub(crate) fn select_normalised<const T: usize, const D: usize>(
    scale: u64,
    scores: &[Integer; T],
    values: &Sequence<T, D>,
) -> [Integer; D] {
    assert!(T > 0, "a selection needs at least one position");
    let positive = scores
        .each_ref()
        .map(|score| if score.is_negative() { Integer::zero() } else { score.clone() });
    let sum: Integer = positive.iter().cloned().sum();
    let weights = positive
        .map(|part| part.shift_left(scale).divide_rounded(&sum).unwrap_or_else(Integer::zero));
    std::array::from_fn(|entry| {
        let total: Integer =
            weights.iter().zip(values).map(|(weight, row)| weight * &row[entry]).sum();
        total.shift_right_rounded(scale)
    })
}

/// The head on a sequence: every position's scores against all keys, and
/// what `select` makes of them and the values.
///
/// # Errors
///
/// Fails where `select` does.
pub(crate) fn attention<const T: usize, const D: usize, const K: usize>(
    select: impl Fn(&[Integer; T], &Sequence<T, D>) -> Result<[Integer; D], ReferenceOverflow>,
    scale: u64,
    head: &HeadWeights<D, K>,
    sequence: &Sequence<T, D>,
) -> Result<Sequence<T, D>, ReferenceOverflow> {
    let queries = project(scale, &head.query, sequence);
    let keys = project(scale, &head.key, sequence);
    let values = project(scale, &head.value, sequence);
    let rows = scores(&queries, &keys);
    let mut selected = Vec::with_capacity(T);
    for row in &rows {
        selected.push(select(row, &values)?);
    }
    Ok(selected.try_into().unwrap_or_else(|_| unreachable!("one row a position")))
}
