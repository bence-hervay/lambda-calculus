//! The inputs of a law: one for every size, in a pattern of bits.

use std::fmt;

use lambda_term::random::SplitMix64;

use crate::number::Natural;

/// How the bits of an input of a given size are chosen.
///
/// An input of size `k` has `k` bits, the most significant of which is a
/// one, so that as a number it has exactly `k` binary digits. The size
/// zero gives zero in every pattern.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Pattern {
    /// Every bit a one: `2^k − 1`, the largest number of `k` bits, and the
    /// longest chain of carries.
    Ones,
    /// A one followed by zeros: `2^(k−1)`, the smallest number of `k` bits.
    Power,
    /// Ones and zeros in turn, from a one at the top: `0b1010…`.
    Alternating,
    /// Bits drawn at random below a one at the top, by a generator started
    /// from the seed. The same seed and size always give the same bits.
    Random(Seed),
}

/// The seed of a [`Pattern::Random`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Seed(pub u64);

impl Pattern {
    /// The bits of the input of size `size`, least significant first.
    #[must_use]
    pub fn bits(self, size: u64) -> Vec<bool> {
        let mut generator = match self {
            Self::Random(Seed(seed)) => split_mix(seed, size),
            Self::Ones | Self::Power | Self::Alternating => split_mix(0, size),
        };
        (0..size)
            .map(|position| {
                let from_the_top = size - 1 - position;
                match self {
                    _ if from_the_top == 0 => true,
                    Self::Ones => true,
                    Self::Power => false,
                    Self::Alternating => from_the_top.is_multiple_of(2),
                    Self::Random(_) => generator.next_u64() >> 63 == 1,
                }
            })
            .collect()
    }

    /// The input of size `size` as a number.
    #[must_use]
    pub fn natural(self, size: u64) -> Natural {
        Natural::from_bits(self.bits(size))
    }
}

impl fmt::Display for Pattern {
    /// `ones(k)`, `power(k)`, `alternating(k)`, `random(k, seed 7)`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ones => formatter.write_str("ones(k)"),
            Self::Power => formatter.write_str("power(k)"),
            Self::Alternating => formatter.write_str("alternating(k)"),
            Self::Random(Seed(seed)) => write!(formatter, "random(k, seed {seed})"),
        }
    }
}

/// One input of a law: a size and the pattern of its bits. What the input
/// is (a numeral, a list of that length) is up to the law's
/// [`Workload`](super::Workload).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Input {
    /// The size: the number of bits, or the length.
    pub size: u64,
    /// How the bits are chosen.
    pub pattern: Pattern,
}

impl Input {
    /// The bits of the input, least significant first.
    #[must_use]
    pub fn bits(self) -> Vec<bool> {
        self.pattern.bits(self.size)
    }

    /// The input as a number of `size` bits.
    #[must_use]
    pub fn natural(self) -> Natural {
        self.pattern.natural(self.size)
    }

    /// The input of the same pattern on `2 × size` bits. A law of an
    /// operation that takes two bits a step, whose cost on an odd number
    /// of bits is not the polynomial of the even ones, counts its size in
    /// pairs of bits on it.
    ///
    /// ```
    /// use lambda_library::Natural;
    /// use lambda_library::cost::law::{Input, Pattern};
    ///
    /// let input = Input { size: 3, pattern: Pattern::Ones };
    /// assert_eq!(input.in_pairs().natural(), Natural::from(63_u64));
    /// ```
    #[must_use]
    pub const fn in_pairs(self) -> Self {
        Self { size: 2 * self.size, pattern: self.pattern }
    }
}

/// The `SplitMix64` generator for `seed` and `size`: each size draws its
/// own bits.
pub(crate) const fn split_mix(seed: u64, size: u64) -> SplitMix64 {
    SplitMix64::new(seed ^ size.wrapping_mul(0xD1B5_4A32_D192_ED03))
}
