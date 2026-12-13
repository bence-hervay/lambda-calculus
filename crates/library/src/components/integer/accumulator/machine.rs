//! A row's dot product summed in machine integers where the widths of its
//! weights, of the vector's entries and of its length bound the sum: the
//! same integer as summed on [`Integer`]s, without an integer made a
//! product.

use crate::number::Integer;

/// What a dot product is summed in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Summation {
    /// 64 bits hold every product and every partial sum.
    Bits64,
    /// 128 bits do, and 64 may not.
    Bits128,
    /// Neither may: the sum is taken on integers.
    Integers,
}

impl Summation {
    /// What `length` products of weights below `2^weight_bits` in
    /// magnitude with entries below `2^entry_bits` are summed in: each
    /// product is below `2^(weight_bits + entry_bits)`, and `length` of
    /// them, `length` below `2^b` for `b` its bits, sum below
    /// `2^(b + weight_bits + entry_bits)`.
    pub(crate) fn of(weight_bits: u32, entry_bits: u32, length: usize) -> Self {
        let length_bits = usize::BITS - length.leading_zeros();
        let bits = u64::from(weight_bits) + u64::from(entry_bits) + u64::from(length_bits);
        if bits <= 63 {
            Self::Bits64
        } else if bits <= 127 {
            Self::Bits128
        } else {
            Self::Integers
        }
    }
}

/// The dot product of `weights`, whose magnitudes are below
/// `2^weight_bits`, with `vector`, as long as the shorter of the two,
/// summed in machine integers as wide as the widths need, and what it was
/// summed in; no sum, to be taken on integers, if an entry of the vector
/// does not fit 64 bits or the sum may not fit 128.
pub(crate) fn machine_dot<W: Copy + Into<i64>>(
    weights: &[W],
    weight_bits: u32,
    vector: &[Integer],
) -> (Summation, Option<Integer>) {
    let length = weights.len().min(vector.len());
    let mut entries = Vec::with_capacity(length);
    let mut magnitudes = 0_u64;
    for entry in &vector[..length] {
        let Ok(entry) = i64::try_from(entry) else { return (Summation::Integers, None) };
        magnitudes |= entry.unsigned_abs();
        entries.push(entry);
    }
    let entry_bits = u64::BITS - magnitudes.leading_zeros();
    let weights = &weights[..length];
    let summation = Summation::of(weight_bits, entry_bits, length);
    let sum = match summation {
        Summation::Bits64 => {
            let sum: i64 = weights.iter().zip(&entries).map(|(&w, &x)| w.into() * x).sum();
            Some(Integer::from(sum))
        }
        Summation::Bits128 => {
            let products = weights.iter().zip(&entries);
            let sum: i128 = products.map(|(&w, &x)| i128::from(w.into()) * i128::from(x)).sum();
            Some(Integer::from_i128(sum))
        }
        Summation::Integers => None,
    };
    (summation, sum)
}
