//! What can be wrong with a storyboard, and where.

use std::fmt;

use lambda_syntax::Span;
use lambda_syntax::entries::EntriesError;
use lambda_term::option::UnknownName;

/// A problem in a storyboard and the span of the text it is in.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StoryboardError {
    /// What is wrong.
    pub kind: StoryboardErrorKind,
    /// Where.
    pub span: Span,
}

/// The ways a storyboard can be wrong.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum StoryboardErrorKind {
    /// The lines are not laid out as entries.
    Layout(EntriesError),
    /// A quoted text with no closing quote on its line.
    UnterminatedText,
    /// An entry of a kind there is none of.
    UnknownEntry(String),
    /// A directive the entry does not take.
    UnknownDirective {
        /// The kind of entry.
        entry: &'static str,
        /// The word that is not one of its directives.
        found: String,
    },
    /// A word is missing.
    Missing(&'static str),
    /// More words than the directive takes.
    Unexpected(String),
    /// A word that is not what was expected.
    Expected {
        /// What was expected.
        expected: &'static str,
        /// What was found.
        found: String,
    },
    /// A value out of the range it may take.
    OutOfRange {
        /// What the value is.
        what: &'static str,
        /// The range, in words.
        range: &'static str,
        /// The value found.
        found: String,
    },
    /// A name that is not one of the names of a named option.
    UnknownName(UnknownName),
    /// A name given twice.
    Duplicate {
        /// What the name names.
        what: &'static str,
        /// The name.
        name: String,
    },
    /// A name that nothing earlier in the storyboard defines.
    Undefined {
        /// What the name should name.
        what: &'static str,
        /// The name.
        name: String,
    },
    /// A directive that must be given once is given again.
    Repeated(&'static str),
    /// A directive that must be given is not.
    Required(&'static str),
    /// No `film` entry, or one that does not come first.
    NoFilm,
    /// No shot.
    NoShots,
}

impl StoryboardError {
    /// The error of `kind` at `span`.
    #[must_use]
    pub const fn new(kind: StoryboardErrorKind, span: Span) -> Self {
        Self { kind, span }
    }

    /// The error with the line and column it is at, the message, and the
    /// line of `source` it is on with the place marked.
    #[must_use]
    pub fn render(&self, source: &str) -> String {
        format!("{}: {}\n{}", self.span.location(source), self.kind, self.span.excerpt(source))
    }
}

impl fmt::Display for StoryboardErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Layout(error) => write!(formatter, "{}", error.kind),
            Self::UnterminatedText => formatter.write_str("a quoted text has no closing quote"),
            Self::UnknownEntry(found) => write!(
                formatter,
                "unknown entry \"{found}\": expected film, palette, shot, layer or run"
            ),
            Self::UnknownDirective { entry, found } => {
                write!(formatter, "a {entry} has no directive \"{found}\"")
            }
            Self::Missing(what) => write!(formatter, "{what} is missing"),
            Self::Unexpected(found) => write!(formatter, "unexpected \"{found}\""),
            Self::Expected { expected, found } => {
                write!(formatter, "expected {expected}, found \"{found}\"")
            }
            Self::OutOfRange { what, range, found } => {
                write!(formatter, "{what} must be {range}, not {found}")
            }
            Self::UnknownName(error) => write!(formatter, "{error}"),
            Self::Duplicate { what, name } => {
                write!(formatter, "the {what} \"{name}\" is given twice")
            }
            Self::Undefined { what, name } => {
                write!(formatter, "no {what} called \"{name}\" is defined above")
            }
            Self::Repeated(what) => write!(formatter, "{what} is given twice"),
            Self::Required(what) => write!(formatter, "{what} must be given"),
            Self::NoFilm => formatter.write_str("a storyboard starts with its film entry"),
            Self::NoShots => formatter.write_str("a storyboard has at least one shot"),
        }
    }
}

impl fmt::Display for StoryboardError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} at bytes {}..{}", self.kind, self.span.start, self.span.end)
    }
}

impl std::error::Error for StoryboardError {}
