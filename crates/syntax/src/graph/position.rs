//! Positions in an encoding.

use std::fmt;

/// A position in the bytes of an encoding: the number of bytes in front of
/// it, counted from the start.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct BytePosition(u64);

impl BytePosition {
    /// The position of the first byte.
    pub const START: Self = Self(0);

    /// The position with `bytes` bytes in front of it.
    #[must_use]
    pub const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// The number of bytes in front of the position.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The position at `offset` into bytes held in memory.
    pub(super) const fn at(offset: usize) -> Self {
        // No bytes in memory are more than 2⁶⁴.
        Self(offset as u64)
    }
}

/// The number of bytes in front of it.
impl fmt::Display for BytePosition {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_position_is_the_number_of_bytes_in_front_of_it() {
        assert_eq!(BytePosition::START, BytePosition::new(0));
        assert_eq!(BytePosition::default(), BytePosition::START);
        assert_eq!(BytePosition::new(7).get(), 7);
        assert_eq!(BytePosition::new(7).to_string(), "7");
        assert_eq!(BytePosition::at(7), BytePosition::new(7));
        assert!(BytePosition::START < BytePosition::new(1));
        assert_eq!(size_of::<BytePosition>(), size_of::<u64>());
    }
}
