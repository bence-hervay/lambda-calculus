//! Where an instruction sits in a program, and how many a program may
//! have.

use std::fmt;

/// The position of an instruction in its program, counted from zero.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Address(u32);

impl Address {
    /// The first instruction, where a run starts.
    pub const START: Self = Self(0);

    /// The instruction at `position`.
    #[must_use]
    pub const fn new(position: u32) -> Self {
        Self(position)
    }

    /// The position of the instruction, counted from zero.
    #[must_use]
    pub const fn position(self) -> u32 {
        self.0
    }

    /// The position as an index into the instructions.
    pub(super) const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for Address {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// The most instructions a program of either machine may have.
///
/// A program compiled to closures jumps through a table of the code at
/// every target, and the selector that names a target has a binder for
/// each of them: the selectors of `n` targets take about `n²` nodes. A
/// thousand instructions keep them near a million.
pub const MAXIMUM_INSTRUCTIONS: usize = 1024;
