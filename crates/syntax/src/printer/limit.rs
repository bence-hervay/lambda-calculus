//! The bound on how much text is built.

use std::fmt;

/// The most bytes of text that are built in memory for one term.
///
/// The text of a term is as large as the term written out as a tree, and a
/// store keeps terms as graphs that can be exponentially smaller than their
/// trees: a variable applied to itself, the result applied to itself, and so
/// on forty times is 41 nodes in a store and three terabytes of text. The length
/// is therefore worked out on the graph and compared with this limit before
/// the first byte is allocated.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TextLimit(u64);

impl TextLimit {
    /// 2²⁶ bytes: 64 MiB of text.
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
impl Default for TextLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for TextLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// How long the text of a term is, as far as it was worked out.
///
/// A length is measured for a [`TextLimit`] and is exact whenever the text
/// is within that limit. For a longer text it is exact where that takes no
/// more work than reading the term as a graph, and otherwise a number of
/// bytes the text is certain to have, which is itself more than the limit.
/// A length that does not fit 64 bits is at least `u64::MAX`.
///
/// Only the named notation needs this: see [`named::printed_length`] for
/// why its lengths are not always cheap to know.
///
/// [`named::printed_length`]: crate::named::printed_length
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TextLength {
    /// The text has exactly this many bytes.
    Exactly(u64),
    /// The text has at least this many bytes.
    AtLeast(u64),
}

impl TextLength {
    /// The number of bytes: the length, or the bound on it.
    #[must_use]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Exactly(bytes) | Self::AtLeast(bytes) => bytes,
        }
    }

    /// The length that a saturating sum came to: exact unless it saturated.
    pub(crate) const fn saturating(bytes: u64) -> Self {
        if bytes == u64::MAX { Self::AtLeast(bytes) } else { Self::Exactly(bytes) }
    }
}

impl fmt::Display for TextLength {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exactly(bytes) => write!(formatter, "{bytes} bytes"),
            Self::AtLeast(bytes) => write!(formatter, "at least {bytes} bytes"),
        }
    }
}

/// A term whose text was not built because it would be longer than the
/// [`TextLimit`] allows.
///
/// The length is computed from the term as a graph, so the refusal is quick
/// however long the text would be, and nothing has been allocated for it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TextTooLong {
    /// The length of the text.
    pub length: TextLength,
    /// The limit that was in force.
    pub limit: TextLimit,
}

impl fmt::Display for TextTooLong {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "the text of the term is {} long, more than the limit of {}",
            self.length, self.limit
        )
    }
}

impl std::error::Error for TextTooLong {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_the_documented_constant() {
        assert_eq!(TextLimit::default(), TextLimit::DEFAULT);
        assert_eq!(TextLimit::DEFAULT.get(), 64 * 1024 * 1024);
        assert_eq!(TextLimit::bytes(7).get(), 7);
        assert_eq!(TextLimit::bytes(7).to_string(), "7");
        assert!(TextLimit::DEFAULT < TextLimit::UNLIMITED);
        assert_eq!(size_of::<TextLimit>(), size_of::<u64>());
    }

    #[test]
    fn a_refusal_states_the_length_and_the_limit() {
        let refusal = TextTooLong {
            length: TextLength::Exactly(1_099_511_627_775),
            limit: TextLimit::bytes(4_000),
        };
        assert_eq!(
            refusal.to_string(),
            "the text of the term is 1099511627775 bytes long, more than the limit of 4000"
        );
        let bounded =
            TextTooLong { length: TextLength::AtLeast(70_000_000), limit: TextLimit::DEFAULT };
        assert_eq!(
            bounded.to_string(),
            "the text of the term is at least 70000000 bytes long, more than the limit of 67108864"
        );
    }

    #[test]
    fn a_length_is_exact_until_it_saturates() {
        assert_eq!(TextLength::saturating(0), TextLength::Exactly(0));
        assert_eq!(TextLength::saturating(u64::MAX - 1), TextLength::Exactly(u64::MAX - 1));
        assert_eq!(TextLength::saturating(u64::MAX), TextLength::AtLeast(u64::MAX));
        assert_eq!(TextLength::Exactly(7).bytes(), 7);
        assert_eq!(TextLength::AtLeast(7).bytes(), 7);
        assert_eq!(TextLength::Exactly(7).to_string(), "7 bytes");
        assert_eq!(TextLength::AtLeast(7).to_string(), "at least 7 bytes");
    }
}
