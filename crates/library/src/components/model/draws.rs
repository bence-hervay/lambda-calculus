//! Weights drawn for the laws: dense matrices whose cost grows smoothly
//! with their bits.

use crate::cost::law::Pattern;
use crate::number::{Integer, Natural};

/// The most bits a drawn weight has.
pub(super) const MAXIMUM_BITS: u64 = 32;

/// Weights drawn one after the other. A weight of `bits` bits has the
/// magnitude the pattern gives a number of that many bits and a sign that
/// alternates along rows and columns. On a random pattern every weight has
/// a random sign and random bits below a one at the top, taken from one
/// draw of the pattern for the number of weights: a weight of `b + 1` bits
/// is the weight of `b` bits with one more bit of precision, so that a
/// model's cost grows smoothly with its bits.
pub(super) struct Draws {
    pattern: Pattern,
    bits: u64,
    /// The random bits of the weights not yet drawn, [`MAXIMUM_BITS`] a
    /// weight, the last weight's first.
    random: Vec<bool>,
}

impl Draws {
    /// At most `weights` weights of `bits` bits each.
    ///
    /// # Panics
    ///
    /// Panics if `bits` is zero or more than [`MAXIMUM_BITS`].
    pub(super) fn new(pattern: Pattern, weights: u64, bits: u64) -> Self {
        assert!((1..=MAXIMUM_BITS).contains(&bits), "a weight of {bits} bits");
        let random = match pattern {
            Pattern::Random(_) => {
                // A pattern's top bit is always a one: it is left out.
                let mut drawn = pattern.bits(weights * MAXIMUM_BITS + 1);
                drawn.pop();
                drawn
            }
            Pattern::Ones | Pattern::Power | Pattern::Alternating => Vec::new(),
        };
        Self { pattern, bits, random }
    }

    /// The weight in row `row` and column `column`.
    ///
    /// # Panics
    ///
    /// Panics if more weights are drawn than [`new`](Self::new) was told.
    pub(super) fn weight(&mut self, row: usize, column: usize) -> Integer {
        let (magnitude, negative) = match self.pattern {
            Pattern::Random(_) => {
                let start = self.random.len() - MAXIMUM_BITS as usize;
                let slot = self.random.split_off(start);
                // The sign, then the bits below the top one, the most
                // significant first.
                let below = slot[1..self.bits as usize].iter().rev().copied();
                (Natural::from_bits(below.chain([true])), slot[0])
            }
            Pattern::Ones | Pattern::Power | Pattern::Alternating => {
                (self.pattern.natural(self.bits), (row + column) % 2 == 1)
            }
        };
        let number = Integer::from(magnitude);
        if negative { -number } else { number }
    }

    /// A matrix of `rows` rows of `columns` weights.
    pub(super) fn matrix(&mut self, rows: u64, columns: u64) -> Vec<Vec<Integer>> {
        (0..rows as usize)
            .map(|row| (0..columns as usize).map(|column| self.weight(row, column)).collect())
            .collect()
    }

    /// A vector of `length` weights.
    pub(super) fn vector(&mut self, length: u64) -> Vec<Integer> {
        (0..length as usize).map(|column| self.weight(0, column)).collect()
    }
}

/// The rows of a matrix of `N` columns, as an array of `M`.
///
/// # Panics
///
/// Panics if there are not `M` rows of `N` entries.
pub(super) fn array<const M: usize, const N: usize>(rows: Vec<Vec<Integer>>) -> [[Integer; N]; M] {
    let rows: Vec<[Integer; N]> = rows.into_iter().map(entries).collect();
    rows.try_into().unwrap_or_else(|_| unreachable!("as many rows as asked for"))
}

/// The entries of a vector, as an array of `N`.
///
/// # Panics
///
/// Panics if there are not `N` entries.
pub(super) fn entries<const N: usize>(entries: Vec<Integer>) -> [Integer; N] {
    entries.try_into().unwrap_or_else(|_| unreachable!("as many entries as asked for"))
}
