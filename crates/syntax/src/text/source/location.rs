//! Lines and columns.

use std::fmt;

use super::column::ColumnNumber;
use super::line::LineNumber;

/// A human-readable position: a line and a column on it. Both are counted
/// from one, and the column counts characters, not bytes.
///
/// It displays as `line:column`, the form editors and compilers use.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Location {
    /// The line.
    pub line: LineNumber,
    /// The column on that line, in characters.
    pub column: ColumnNumber,
}

impl Location {
    /// The location at the given line and column, both counted from one.
    ///
    /// ```
    /// use lambda_syntax::{Location, Span};
    ///
    /// let source = "true = λa b. a\nnot  = λp. p fals true\n";
    /// assert_eq!(Span::new(30, 34).location(source), Location::new(2, 14));
    /// assert_eq!(Location::new(2, 14).to_string(), "2:14");
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if either number is zero. A position that is not known to be
    /// one is built from [`LineNumber::try_new`] and
    /// [`ColumnNumber::try_new`].
    #[must_use]
    pub const fn new(line: u32, column: u32) -> Self {
        Self { line: LineNumber::new(line), column: ColumnNumber::new(column) }
    }
}

impl fmt::Display for Location {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}", self.line, self.column)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_location_is_a_line_and_a_column_counted_from_one() {
        let location = Location::new(3, 14);
        assert_eq!(location.line, LineNumber::new(3));
        assert_eq!(location.column, ColumnNumber::new(14));
        assert_eq!(location.to_string(), "3:14");
        let first = Location { line: LineNumber::FIRST, column: ColumnNumber::FIRST };
        assert_eq!(Location::new(1, 1), first);
        assert_eq!(Location::new(u32::MAX, u32::MAX).to_string(), "4294967295:4294967295");
        assert_eq!(size_of::<Location>(), 2 * size_of::<u32>());
    }

    #[test]
    #[should_panic(expected = "lines are counted from one")]
    fn there_is_no_location_on_line_zero() {
        let _ = Location::new(0, 1);
    }

    #[test]
    #[should_panic(expected = "columns are counted from one")]
    fn there_is_no_location_in_column_zero() {
        let _ = Location::new(1, 0);
    }
}
