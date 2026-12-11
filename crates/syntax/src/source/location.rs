//! Lines and columns.

use std::fmt;

/// A human-readable position: both parts start at one, and the column counts
/// characters, not bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Location {
    /// The line, starting at one.
    pub line: usize,
    /// The column in characters, starting at one.
    pub column: usize,
}

impl fmt::Display for Location {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}", self.line, self.column)
    }
}
