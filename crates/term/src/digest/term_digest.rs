//! The digest of a term.

use std::fmt;

/// 128 bits that name a term by its structure: equal terms have equal
/// digests in every store, run and machine, and different terms have
/// different ones except by an accident as unlikely as two random 128-bit
/// numbers being equal. See the [module](super) for how it is computed
/// and what it does not promise.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TermDigest(u128);

impl TermDigest {
    /// The digest with these bits, as [`get`](Self::get) gave them: for a
    /// digest that was recorded and is read back.
    #[must_use]
    pub const fn new(bits: u128) -> Self {
        Self(bits)
    }

    /// The 128 bits.
    #[must_use]
    pub const fn get(self) -> u128 {
        self.0
    }

    /// The low 64 bits, which come first in the digest's bytes.
    pub(super) const fn low(self) -> u64 {
        self.0 as u64
    }

    /// The high 64 bits.
    pub(super) const fn high(self) -> u64 {
        (self.0 >> 64) as u64
    }
}

/// Thirty-two hexadecimal digits, the high ones first.
impl fmt::Display for TermDigest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:032x}", self.0)
    }
}
