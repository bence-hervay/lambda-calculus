//! Errors of definition files.

use std::fmt;

use lambda_syntax::{LineNumber, Span, SyntaxErrorKind};

use crate::library::namespace::Origin;

/// A problem in a definition file, and where it is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LoadError {
    /// The name of the file.
    pub file: String,
    /// The definition the problem is in, if it is inside one.
    pub definition: Option<String>,
    /// What is wrong.
    pub kind: LoadErrorKind,
    /// Where it is wrong, in bytes of the whole file.
    pub span: Span,
}

/// The ways a definition file can be wrong.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LoadErrorKind {
    /// A line starts in the first column with something that is not a name.
    /// Every such line begins a definition; a line that continues a term
    /// must be indented.
    ExpectedName,
    /// The name at the start of a line is not followed by `=`.
    MissingEquals,
    /// An indented line with no definition above it to continue.
    UnexpectedIndentation,
    /// The name is already defined, in this file or by the library.
    AlreadyDefined {
        /// Where it was defined before.
        previous: Origin,
    },
    /// The term mentions a definition that only comes later in the file.
    DefinedLater {
        /// The name mentioned too early.
        name: String,
        /// The line on which it is defined.
        line: LineNumber,
    },
    /// The term mentions the very name it defines. Names are not recursive;
    /// a recursive function needs a fixed-point combinator.
    DefinedByItself,
    /// The term mentions a name that is neither bound by a lambda nor
    /// defined anywhere: a free variable, so the term is not closed.
    UnknownName(String),
    /// The term is not well-formed.
    MalformedTerm(SyntaxErrorKind),
    /// The file is larger than 4 GiB.
    SourceTooLarge,
    /// The file lacks a definition that the group it belongs to declares: a
    /// component with a type and a reference, and no term. The position is
    /// the end of the file, where the definition is missing.
    NotDefined {
        /// The name the group declares.
        name: String,
    },
}

impl LoadError {
    /// Formats the error with the file, line and column it is at, and with
    /// the offending line of `source`, which must be the text of the file.
    #[must_use]
    pub fn render(&self, source: &str) -> String {
        let location = self.span.location(source);
        let context = self.context();
        format!("{}:{location}: {context}{}\n{}", self.file, self.kind, self.span.excerpt(source))
    }

    /// `in the definition of …: `, if the error is inside a definition.
    fn context(&self) -> String {
        match &self.definition {
            Some(name) => format!("in the definition of `{name}`: "),
            None => String::new(),
        }
    }
}

impl fmt::Display for LoadErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExpectedName => formatter
                .write_str("expected `name = term`; a line that continues a term must be indented"),
            Self::MissingEquals => formatter.write_str("expected `=` after the name"),
            Self::UnexpectedIndentation => {
                formatter.write_str("an indented line continues a definition, but none is open")
            }
            Self::AlreadyDefined { previous } => {
                write!(formatter, "the name is already defined (in {previous})")
            }
            Self::DefinedLater { name, line } => write!(
                formatter,
                "`{name}` is only defined later, on line {line}; definitions are read in order"
            ),
            Self::DefinedByItself => formatter.write_str(
                "a definition cannot mention itself; use a fixed-point combinator for recursion",
            ),
            Self::UnknownName(name) => write!(
                formatter,
                "`{name}` is neither bound by a lambda nor defined, so the term is not closed"
            ),
            Self::MalformedTerm(kind) => write!(formatter, "{kind}"),
            Self::SourceTooLarge => formatter.write_str("the file exceeds 4 GiB"),
            Self::NotDefined { name } => {
                write!(formatter, "the file does not define `{name}`, which its group declares")
            }
        }
    }
}

impl fmt::Display for LoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}: {}{} at bytes {}..{}",
            self.file,
            self.context(),
            self.kind,
            self.span.start,
            self.span.end
        )
    }
}

impl std::error::Error for LoadError {}
