//! Positions: with tokens, the counts a forward pass is driven by.
//!
//! A token is the library's [`TokenId`](lambda_library::components::text::token::TokenId),
//! the number its vocabulary gives it.

use std::fmt;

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
