//! The bound on how large an encoding is built.

use std::fmt;

/// The most bytes that are built in memory for the encoding of one term.
///
/// An encoding grows with the term as a graph, not as a tree, and its
/// length ([`encoded_length`](super::encoded_length)) is worked out and
/// compared with the limit before the first byte is allocated.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ByteLimit(u64);

impl ByteLimit {
    /// 2²⁶ bytes: 64 MiB, as much memory as the default
    /// [`TextLimit`](crate::TextLimit) allows a text.
    pub const DEFAULT: Self = Self(1 << 26);

    /// No bound but the memory of the machine.
    pub const UNLIMITED: Self = Self(u64::MAX);

    /// A limit of exactly `bytes` bytes.
    #[must_use]
    pub const fn bytes(bytes: u64) -> Self {
        Self(bytes)
    }

    /// The number of bytes allowed.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// The [default](Self::DEFAULT) limit.
impl Default for ByteLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The number of bytes.
impl fmt::Display for ByteLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// A term whose encoding was not built because it would be longer than the
/// [`ByteLimit`] allows. Nothing was allocated for it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EncodingTooLong {
    /// The length of the encoding in bytes.
    pub length: u64,
    /// The limit that was in force.
    pub limit: ByteLimit,
}

impl fmt::Display for EncodingTooLong {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "the encoding of the graph would be {} bytes long, past the limit of {} bytes",
            self.length, self.limit
        )
    }
}

impl std::error::Error for EncodingTooLong {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_is_the_number_of_bytes_it_was_made_of() {
        assert_eq!(ByteLimit::bytes(7).get(), 7);
        assert_eq!(ByteLimit::default(), ByteLimit::DEFAULT);
        assert_eq!(ByteLimit::DEFAULT.get(), 1 << 26);
        assert_eq!(ByteLimit::UNLIMITED.get(), u64::MAX);
        assert_eq!(ByteLimit::bytes(7).to_string(), "7");
    }

    #[test]
    fn an_encoding_too_long_states_its_length_and_the_limit() {
        let error = EncodingTooLong { length: 12, limit: ByteLimit::bytes(10) };
        assert_eq!(
            error.to_string(),
            "the encoding of the graph would be 12 bytes long, past the limit of 10 bytes"
        );
    }
}
