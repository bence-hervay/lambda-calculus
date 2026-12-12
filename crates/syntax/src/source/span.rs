//! Ranges of bytes.

use super::column::ColumnNumber;
use super::excerpt::{boundary_at_or_before, excerpt};
use super::line::LineNumber;
use super::location::Location;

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

    /// The same range of a text that begins `offset` bytes into a larger
    /// one, as a span of the larger text.
    ///
    /// This is how a position inside a piece of a file (a term parsed on its
    /// own, say) becomes a position in the file. Saturates at `u32::MAX`,
    /// which no span of a source text can reach: a source is shorter than
    /// 4 GiB.
    #[must_use]
    pub const fn offset_by(self, offset: u32) -> Self {
        Self { start: self.start.saturating_add(offset), end: self.end.saturating_add(offset) }
    }

    /// The line and column at which the span starts. A span that starts
    /// past the end of `source` is located at its end.
    #[must_use]
    pub fn location(self, source: &str) -> Location {
        let before = &source[..boundary_at_or_before(source, self.start as usize)];
        let line_start = before.rfind('\n').map_or(0, |newline| newline + 1);
        Location {
            line: LineNumber::after_newlines(before.matches('\n').count()),
            column: ColumnNumber::after_characters(before[line_start..].chars().count()),
        }
    }

    /// The line on which the span starts. A span that starts past the end
    /// of `source` is on its last line.
    #[must_use]
    pub fn line(self, source: &str) -> LineNumber {
        let before = &source.as_bytes()[..(self.start as usize).min(source.len())];
        LineNumber::after_newlines(before.iter().filter(|&&byte| byte == b'\n').count())
    }

    /// The line of `source` on which the span starts, with a marker
    /// underneath the part of the span that lies on that line:
    ///
    /// ```
    /// use lambda_syntax::Span;
    ///
    /// let source = "true = λa b. a\nnot  = λp. p fals true\n";
    /// let unknown = Span::new(30, 34);
    /// assert_eq!(unknown.text(source), "fals");
    /// assert_eq!(unknown.excerpt(source), "not  = λp. p fals true\n             ^^^^");
    /// ```
    ///
    /// The excerpt is two lines without a final line break. The marker is at
    /// least one `^` wide, so that an empty span ("something is missing
    /// here") still points somewhere, and it stands under the character at
    /// which the span starts: columns are counted in characters, like those
    /// of a [`Location`].
    ///
    /// A line ends before its line feed and before any carriage returns
    /// directly in front of it, so the line of a file with Windows line
    /// endings is shown without its `\r` and the marker never extends over
    /// it. A span that does not fit `source` is cut to fit, and one that
    /// starts past its end marks the end of the last line.
    #[must_use]
    pub fn excerpt(self, source: &str) -> String {
        excerpt(source, self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locations_count_lines_and_characters() {
        let source = "λx. x\n  λy. z";
        let z = u32::try_from(source.find('z').unwrap()).unwrap();
        assert_eq!(Span::new(z, z + 1).location(source), Location::new(2, 7));
        assert_eq!(Span::empty(0).location(source), Location::new(1, 1));
        assert_eq!(Span::new(z, z + 1).location(source).to_string(), "2:7");
    }

    #[test]
    fn a_span_that_does_not_fit_is_located_where_it_would_start() {
        let source = "λx.\nx";
        assert_eq!(Span::new(99, 100).location(source), Location::new(2, 2));
        // An offset inside the two bytes of the lambda is no position at
        // all; it is read as the position of the character it is in.
        assert_eq!(Span::new(1, 2).location(source), Location::new(1, 1));
    }

    #[test]
    fn the_line_of_a_span_is_that_of_its_location() {
        let source = "one\n\nthree λ\r\nfour";
        for start in 0..=source.len() + 2 {
            let span = Span::empty(u32::try_from(start).unwrap());
            let line = span.line(source);
            assert_eq!(line, span.location(source).line, "at byte {start}");
        }
        assert_eq!(Span::empty(0).line(""), LineNumber::FIRST);
    }

    #[test]
    fn span_text_is_total() {
        assert_eq!(Span::new(1, 3).text("abcd"), "bc");
        assert_eq!(Span::new(3, 99).text("abcd"), "");
    }

    #[test]
    fn a_span_is_moved_by_the_offset_of_the_text_it_was_found_in() {
        let file = "id = λx. y\n";
        let term = &file[4..];
        let in_term = Span::new(6, 7);
        assert_eq!(in_term.text(term), "y");
        assert_eq!(in_term.offset_by(4), Span::new(10, 11));
        assert_eq!(in_term.offset_by(4).text(file), "y");
        assert_eq!(in_term.offset_by(0), in_term);
        assert_eq!(Span::empty(3).offset_by(2), Span::empty(5));
    }

    #[test]
    fn moving_a_span_saturates_instead_of_wrapping() {
        let moved = Span::new(10, 20).offset_by(u32::MAX - 15);
        assert_eq!(moved, Span::new(u32::MAX - 5, u32::MAX));
        assert_eq!(Span::new(1, 2).offset_by(u32::MAX), Span::empty(u32::MAX));
    }
}
