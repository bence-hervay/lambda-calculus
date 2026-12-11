//! Errors of the layout of entries.

use std::fmt;

use crate::source::Span;

/// A problem in the layout of a text of entries, and where it is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EntriesError {
    /// What is wrong.
    pub kind: EntriesErrorKind,
    /// Where it is wrong.
    pub span: Span,
}

/// The ways the layout of a text of entries can be wrong.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum EntriesErrorKind {
    /// An indented line that is neither blank nor a comment, with no entry
    /// above it: an indented line continues an entry, and here there is
    /// none. The span is that of the line without its indentation.
    NothingToContinue,
    /// Source text longer than `u32::MAX` bytes. The span is the start of
    /// the text.
    SourceTooLarge,
}

impl EntriesError {
    /// Formats the error together with the offending line of `source`: its
    /// [location](Span::location), the message, and the
    /// [excerpt](Span::excerpt).
    #[must_use]
    pub fn render(&self, source: &str) -> String {
        format!("{}: {}\n{}", self.span.location(source), self.kind, self.span.excerpt(source))
    }
}

impl fmt::Display for EntriesErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::NothingToContinue => {
                "an indented line continues the entry above it, but there is none"
            }
            Self::SourceTooLarge => "source text exceeds 4 GiB",
        })
    }
}

impl fmt::Display for EntriesError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} at bytes {}..{}", self.kind, self.span.start, self.span.end)
    }
}

impl std::error::Error for EntriesError {}
