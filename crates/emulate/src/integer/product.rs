//! The exact products of matrices and vectors of the integer pass,
//! summed as fast as the host sums them.

use super::matrix::MatrixWeights;

/// The rows of a matrix, row after row, every row `columns` long: weights
/// of a model, or activations a pass has cached.
#[derive(Clone, Copy, Debug)]
pub(super) enum Rows<'a> {
    /// Quantised weights.
    Weights(MatrixWeights<'a>),
    /// Activations: keys, or values turned on their side.
    Activations(&'a [i64]),
}

impl Rows<'_> {
    /// How many entries there are.
    #[must_use]
    pub(super) const fn len(self) -> usize {
        match self {
            Self::Weights(entries) => entries.len(),
            Self::Activations(entries) => entries.len(),
        }
    }

    /// The entry at `index`.
    #[cfg(test)]
    pub(super) fn get(self, index: usize) -> i64 {
        match self {
            Self::Weights(entries) => i64::from(entries.get(index)),
            Self::Activations(entries) => entries[index],
        }
    }
}

/// An exact product of a matrix and a vector.
#[derive(Clone, Copy, Debug)]
pub(super) struct Product<'a> {
    /// The matrix, row after row.
    pub rows: Rows<'a>,
    /// The length of a row, which is the length of the vector.
    pub columns: usize,
    /// The vector.
    pub input: &'a [i64],
}

impl Product<'_> {
    /// How many rows the matrix has: none if its rows are empty.
    #[must_use]
    pub(super) fn row_count(&self) -> usize {
        self.rows.len().checked_div(self.columns).unwrap_or(0)
    }

    /// `Σ_j rows[i][j] · input[j]` for every row `i`, exactly: the native
    /// meaning of the product.
    ///
    /// Weights times a vector whose every entry fits 32 bits are summed in
    /// 64 bits a block at a time, each block short enough that its sum
    /// cannot overflow, and the blocks in 128 bits; anything else in 128
    /// bits throughout. Both are the exact sum.
    #[must_use]
    pub(super) fn native(&self) -> Vec<i128> {
        let rows = self.row_count();
        if rows == 0 || self.columns == 0 {
            return vec![0; rows];
        }
        match self.rows {
            Rows::Weights(MatrixWeights::Narrow(entries)) => {
                weighted(entries, self.columns, self.input)
            }
            Rows::Weights(MatrixWeights::Wide(entries)) => {
                weighted(entries, self.columns, self.input)
            }
            Rows::Activations(entries) => {
                entries.chunks_exact(self.columns).map(|row| wide_dot(row, self.input)).collect()
            }
        }
    }

    /// The product written over `output`.
    pub(super) fn native_into(&self, output: &mut Vec<i128>) {
        output.clear();
        output.extend(self.native());
    }
}

/// Every row's exact product with `input` of the weights `entries`, rows
/// of `columns` each.
fn weighted<W: Copy + Into<i64> + Into<i128>>(
    entries: &[W],
    columns: usize,
    input: &[i64],
) -> Vec<i128> {
    match narrow(input) {
        Some((narrowed, block)) => {
            entries.chunks_exact(columns).map(|row| blocked_dot(row, &narrowed, block)).collect()
        }
        None => entries.chunks_exact(columns).map(|row| wide_dot(row, input)).collect(),
    }
}

/// `input` in 32 bits, and the longest block of products of a weight of
/// 32 bits with an entry of it whose sum fits 64 bits; none if an entry
/// does not fit 32 bits.
fn narrow(input: &[i64]) -> Option<(Vec<i32>, usize)> {
    let narrowed: Vec<i32> = input.iter().map(|&x| i32::try_from(x).ok()).collect::<Option<_>>()?;
    let largest = narrowed.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
    // A product is below 2^31 · 2^bits, so 2^(32 − bits) of them sum
    // below 2^63.
    let bits = 32 - largest.leading_zeros();
    Some((narrowed, 1_usize << (32 - bits).min(24)))
}

/// The exact dot product of `row` with `input`, summed in 64 bits a block
/// of `block` products at a time.
fn blocked_dot<W: Copy + Into<i64>>(row: &[W], input: &[i32], block: usize) -> i128 {
    row.chunks(block)
        .zip(input.chunks(block))
        .map(|(weights, inputs)| {
            let partial: i64 =
                weights.iter().zip(inputs).map(|(&w, &x)| w.into() * i64::from(x)).sum();
            i128::from(partial)
        })
        .sum()
}

/// The exact dot product of `row` with `input` in 128 bits.
fn wide_dot<T: Copy + Into<i128>>(row: &[T], input: &[i64]) -> i128 {
    row.iter().zip(input).map(|(&w, &x)| w.into() * i128::from(x)).sum()
}
