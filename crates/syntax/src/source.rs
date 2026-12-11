//! Positions in source text.

use std::fmt;

/// A range of bytes in a source text.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Span {
    /// Offset of the first byte.
    pub start: u32,
    /// Offset one past the last byte.
    pub end: u32,
}

impl Span {
    /// The span covering bytes `start..end`.
    #[must_use]
    pub const fn new(start: u32, end: u32) -> Self {
        Self { start, end }
    }

    /// The empty span at `offset`, used for "something is missing here".
    #[must_use]
    pub const fn empty(offset: u32) -> Self {
        Self { start: offset, end: offset }
    }

    /// The text the span covers. Returns an empty string if the span does not
    /// fit `source`.
    #[must_use]
    pub fn text(self, source: &str) -> &str {
        source.get(self.start as usize..self.end as usize).unwrap_or("")
    }

    /// The line and column at which the span starts.
    #[must_use]
    pub fn location(self, source: &str) -> Location {
        let before = &source[..(self.start as usize).min(source.len())];
        let line_start = before.rfind('\n').map_or(0, |newline| newline + 1);
        Location {
            line: before.matches('\n').count() + 1,
            column: before[line_start..].chars().count() + 1,
        }
    }
}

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

/// Renders the source line containing `span` with a marker underneath it.
#[must_use]
pub(crate) fn excerpt(source: &str, span: Span) -> String {
    let start = (span.start as usize).min(source.len());
    let line_start = source[..start].rfind('\n').map_or(0, |newline| newline + 1);
    let line_end = source[start..].find('\n').map_or(source.len(), |newline| start + newline);
    let line = &source[line_start..line_end];
    let end = (span.end as usize).clamp(start, line_end);
    let padding = source[line_start..start].chars().count();
    let width = source[start..end].chars().count().max(1);
    format!("{line}\n{}{}", " ".repeat(padding), "^".repeat(width))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locations_count_lines_and_characters() {
        let source = "λx. x\n  λy. z";
        let z = u32::try_from(source.find('z').unwrap()).unwrap();
        assert_eq!(Span::new(z, z + 1).location(source), Location { line: 2, column: 7 });
        assert_eq!(Span::empty(0).location(source), Location { line: 1, column: 1 });
        assert_eq!(Span::new(z, z + 1).location(source).to_string(), "2:7");
    }

    #[test]
    fn excerpts_point_at_the_span() {
        let source = "first\nλx. x y\nlast";
        let y = u32::try_from(source.find('y').unwrap()).unwrap();
        assert_eq!(excerpt(source, Span::new(y, y + 1)), "λx. x y\n      ^");
    }

    #[test]
    fn an_empty_span_at_the_end_still_gets_a_marker() {
        let source = "λx.";
        let end = u32::try_from(source.len()).unwrap();
        assert_eq!(excerpt(source, Span::empty(end)), "λx.\n   ^");
        assert_eq!(excerpt("", Span::empty(0)), "\n^");
    }

    #[test]
    fn span_text_is_total() {
        assert_eq!(Span::new(1, 3).text("abcd"), "bc");
        assert_eq!(Span::new(3, 99).text("abcd"), "");
    }
}
