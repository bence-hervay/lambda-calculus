//! The number of a token.

use std::fmt;

/// The number of a token in its vocabulary, counted from zero.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TokenId(u32);

impl TokenId {
    /// The token with this number.
    #[must_use]
    pub const fn new(number: u32) -> Self {
        Self(number)
    }

    /// The number of the token.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The position of the token in a list of entries.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The token at a position in a list of entries, if a token's number
    /// can be that large.
    #[must_use]
    pub fn from_index(index: usize) -> Option<Self> {
        u32::try_from(index).ok().map(Self)
    }
}

impl fmt::Display for TokenId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}
