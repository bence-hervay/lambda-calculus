//! The bound on how large an encoding is built.

use std::fmt;

/// The most bits that are built in memory for the encoding of one term.
///
/// An encoding is as large as the term written out as a tree, and a store
/// keeps terms as graphs that can be exponentially smaller than their trees.
/// The length is therefore worked out on the graph
/// ([`encoded_length`](super::encoded_length)) and compared with this limit
/// before the first bit is allocated.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct BitLimit(u64);

impl BitLimit {
    /// 2²⁹ bits: 64 MiB of encoding, as much memory as the default
    /// [`TextLimit`](crate::TextLimit) allows a text.
    pub const DEFAULT: Self = Self(1 << 29);

    /// No bound but the memory of the machine.
    pub const UNLIMITED: Self = Self(u64::MAX);

    /// A limit of exactly `bits` bits.
    #[must_use]
    pub const fn bits(bits: u64) -> Self {
        Self(bits)
    }

    /// The number of bits allowed.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// The [default](Self::DEFAULT) limit.
impl Default for BitLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for BitLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// A term whose encoding was not built because it would be longer than the
/// [`BitLimit`] allows.
///
/// The length is computed from the term as a graph, so the refusal is quick
/// however long the encoding would be, and nothing has been allocated for it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EncodingTooLong {
    /// The length of the encoding in bits. Saturates at `u64::MAX`, which
    /// then means "at least this long".
    pub length: u64,
    /// The limit that was in force.
    pub limit: BitLimit,
}

impl fmt::Display for EncodingTooLong {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let at_least = if self.length == u64::MAX { "at least " } else { "" };
        write!(
            formatter,
            "the encoding of the term is {at_least}{} bits long, more than the limit of {}",
            self.length, self.limit
        )
    }
}

impl std::error::Error for EncodingTooLong {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_the_documented_constant() {
        assert_eq!(BitLimit::default(), BitLimit::DEFAULT);
        assert_eq!(BitLimit::DEFAULT.get(), 8 * crate::TextLimit::DEFAULT.get());
        assert_eq!(BitLimit::bits(7).get(), 7);
        assert_eq!(BitLimit::bits(7).to_string(), "7");
        assert!(BitLimit::DEFAULT < BitLimit::UNLIMITED);
        assert_eq!(size_of::<BitLimit>(), size_of::<u64>());
    }

    #[test]
    fn a_refusal_states_the_length_and_the_limit() {
        let refusal = EncodingTooLong { length: 4_398_046_511_102, limit: BitLimit::bits(64) };
        assert_eq!(
            refusal.to_string(),
            "the encoding of the term is 4398046511102 bits long, more than the limit of 64"
        );
        let saturated = EncodingTooLong { length: u64::MAX, limit: BitLimit::DEFAULT };
        assert_eq!(
            saturated.to_string(),
            "the encoding of the term is at least 18446744073709551615 bits long, more than the \
             limit of 536870912"
        );
    }
}
