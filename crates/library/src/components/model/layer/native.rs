//! The layers computed natively: what the terms compute, in the same
//! arithmetic and with the same roundings, on [`Integer`]s that count
//! units of the scale.

use crate::number::{Integer, Natural};

/// A sequence of `T` positions of width `D`: a row a position.
pub type Sequence<const T: usize, const D: usize> = [[Integer; D]; T];

/// The exact dot product of two rows.
pub(crate) fn dot<const N: usize>(left: &[Integer; N], right: &[Integer; N]) -> Integer {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}

/// Every token's row of `table` plus the row of its position; a token
/// past the end of the table has the zero row.
pub(crate) fn embed<const V: usize, const T: usize, const D: usize>(
    table: &[[Integer; D]; V],
    positions: &Sequence<T, D>,
    tokens: &[Natural; T],
) -> Sequence<T, D> {
    std::array::from_fn(|position| {
        let row = usize::try_from(&tokens[position]).ok().and_then(|token| table.get(token));
        let own = &positions[position];
        std::array::from_fn(|entry| match row {
            Some(row) => &row[entry] + &own[entry],
            None => own[entry].clone(),
        })
    })
}

/// `W x` for every row `x`, every entry an exact dot product rounded once
/// at `scale`.
pub(crate) fn project<const O: usize, const I: usize, const T: usize>(
    scale: u64,
    weights: &[[Integer; I]; O],
    sequence: &Sequence<T, I>,
) -> Sequence<T, O> {
    sequence
        .each_ref()
        .map(|x| weights.each_ref().map(|row| dot(row, x).shift_right_rounded(scale)))
}

/// `W x + b` for every row `x`: the bias is added to the rounded product.
pub(crate) fn linear<const O: usize, const I: usize, const T: usize>(
    scale: u64,
    weights: &[[Integer; I]; O],
    bias: &[Integer; O],
    sequence: &Sequence<T, I>,
) -> Sequence<T, O> {
    project(scale, weights, sequence).map(|row| {
        let mut entries = row.into_iter().zip(bias);
        std::array::from_fn(|_| {
            let (entry, shift) = entries.next().expect("as many entries as the bias");
            entry + shift
        })
    })
}

/// Every entry where it is positive, and zero elsewhere.
pub(crate) fn positive_part<const T: usize, const D: usize>(
    sequence: &Sequence<T, D>,
) -> Sequence<T, D> {
    sequence.each_ref().map(|row| {
        row.each_ref()
            .map(|entry| if entry.is_negative() { Integer::zero() } else { entry.clone() })
    })
}

/// Two sequences added entry by entry.
pub(crate) fn residual<const T: usize, const D: usize>(
    left: &Sequence<T, D>,
    right: &Sequence<T, D>,
) -> Sequence<T, D> {
    std::array::from_fn(|position| {
        std::array::from_fn(|entry| &left[position][entry] + &right[position][entry])
    })
}

/// The position of the first greatest entry, zero if there is none.
pub(crate) fn first_greatest(entries: &[Integer]) -> usize {
    let mut best = 0;
    for (position, entry) in entries.iter().enumerate() {
        if entries[best] < *entry {
            best = position;
        }
    }
    best
}

/// For every position, the token whose row of `weights` has the greatest
/// exact dot product with the position's row, the first of several.
pub(crate) fn unembed<const V: usize, const T: usize, const D: usize>(
    weights: &[[Integer; D]; V],
    sequence: &Sequence<T, D>,
) -> [Natural; T] {
    sequence.each_ref().map(|x| {
        let logits = weights.each_ref().map(|row| dot(row, x));
        Natural::from(first_greatest(&logits) as u64)
    })
}
