//! Tokens and positions: the two counts a forward pass is driven by.

use std::fmt;

/// A token: an index into a model's vocabulary, counted from zero.
///
/// Whether it is below the vocabulary's size is checked where it is used,
/// against the vocabulary it is used with.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Token(pub u32);

impl Token {
    /// The token as an index into a table of rows.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for Token {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// A position in a sequence of tokens, counted from zero: how many tokens
/// come before it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Position(pub u32);

impl Position {
    /// The first position.
    pub const ZERO: Self = Self(0);

    /// The position as an index into a table of rows.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for Position {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}
