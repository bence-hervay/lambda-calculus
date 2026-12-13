//! Weights drawn for the laws: dense matrices whose cost grows smoothly
//! with their bits, and matrices quantised as a model's are.

use crate::cost::law::{Pattern, Seed, SplitMix};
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

/// Numbers from the normal distribution of mean zero and deviation one,
/// each the sum of twelve uniform ones less six, each of 53 bits from a
/// `SplitMix64` generator started from the seed and the count asked for,
/// so that the same seed and count give the same numbers on every
/// platform.
fn normal(seed: Seed, count: u64) -> impl Iterator<Item = f64> {
    let mut generator = SplitMix::new(seed.0, count);
    let mut uniform = move || (generator.next() >> 11) as f64 / (1_u64 << 53) as f64;
    (0..count).map(move |_| (0..12).map(|_| uniform()).sum::<f64>() - 6.0)
}

/// A matrix of `rows × columns` weights quantised as a released model's
/// are, row by row: each row drawn from the normal distribution and
/// scaled so that its greatest magnitude is `2^(bits − 1) − 1`, each
/// weight rounded to the nearest.
///
/// Fitted to stories260K's 259 328 weights, with the gains of the
/// normalisations folded in and quantised at nine bits a row as the
/// emulation's integer model does them: their mean magnitude is 73, and
/// of their magnitudes 0.5 % are zero, 2.9 % from 1 to 3, 10.8 % from 4 to
/// 15, 38.8 % from 16 to 63, 30.2 % from 64 to 127 and 16.7 % from 128 to
/// 255. Rows drawn so at nine bits have a mean magnitude of 81 at 64
/// columns and of 73 at 172, whose shares are 0.4 %, 2.6 %, 10.5 %,
/// 37.9 %, 32.2 % and 16.4 %: a row's greatest magnitude is a little
/// further out among more columns.
///
/// # Panics
///
/// Panics if `bits` is below two or above [`MAXIMUM_BITS`].
pub(super) fn quantised(seed: Seed, rows: u64, columns: u64, bits: u64) -> Vec<Vec<Integer>> {
    assert!((2..=MAXIMUM_BITS).contains(&bits), "a weight of {bits} bits");
    let largest = ((1_u64 << (bits - 1)) - 1) as f64;
    let drawn: Vec<f64> = normal(seed, rows * columns).collect();
    drawn
        .chunks_exact(columns as usize)
        .map(|row| {
            let top = row.iter().fold(0.0_f64, |top, x| top.max(x.abs()));
            let scale = if top > 0.0 { largest / top } else { 0.0 };
            row.iter().map(|x| Integer::from((x * scale).round() as i64)).collect()
        })
        .collect()
}

/// A vector of `length` activations as a normalisation leaves them: drawn
/// from the normal distribution, in units of `2^-places`, each rounded to
/// the nearest.
pub(super) fn normalised(seed: Seed, length: u64, places: u32) -> Vec<Integer> {
    let unit = f64::from(1_u32 << places);
    normal(seed, length).map(|x| Integer::from((x * unit).round() as i64)).collect()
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
