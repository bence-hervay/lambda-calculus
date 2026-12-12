//! Positions in a bit string.

use std::fmt;

/// A position in a bit string: the number of bits in front of it.
///
/// The first bit stands at position zero, and the position a term ends at
/// is the number of bits it takes up. A position is as wide as an
/// [encoded length](super::encoded_length), so that the two compare
/// without a conversion.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct BitPosition(u64);

impl BitPosition {
    /// The position of the first bit.
    pub const START: Self = Self(0);

    /// The position with `bits` bits in front of it.
    #[must_use]
    pub const fn new(bits: u64) -> Self {
        Self(bits)
    }

    /// The number of bits in front of the position.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The position of the bit at `offset` of a bit string held in memory.
    pub(super) const fn at(offset: usize) -> Self {
        // No bit string in memory is longer than 2⁶⁴ bits.
        Self(offset as u64)
    }
}

impl fmt::Display for BitPosition {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_position_is_the_number_of_bits_in_front_of_it() {
        assert_eq!(BitPosition::START, BitPosition::new(0));
        assert_eq!(BitPosition::default(), BitPosition::START);
        assert_eq!(BitPosition::new(7).get(), 7);
        assert_eq!(BitPosition::new(7).to_string(), "7");
        assert_eq!(BitPosition::at(7), BitPosition::new(7));
        assert_eq!(BitPosition::at(usize::MAX).get(), usize::MAX as u64);
        assert!(BitPosition::START < BitPosition::new(1));
        assert!(BitPosition::new(u64::MAX - 1) < BitPosition::new(u64::MAX));
    }

    #[test]
    fn a_position_is_as_small_as_the_integer_it_wraps() {
        assert_eq!(size_of::<BitPosition>(), size_of::<u64>());
    }
}
