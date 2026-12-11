//! Errors of the text formats.

use std::fmt;

use crate::source::{Span, excerpt};

/// A problem in source text, and where it is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SyntaxError {
    /// What is wrong.
    pub kind: SyntaxErrorKind,
    /// Where it is wrong.
    pub span: Span,
}

/// The ways source text can be wrong.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SyntaxErrorKind {
    /// A character that belongs to no token.
    UnexpectedCharacter(char),
    /// Digits immediately followed by letters, such as `12ab`.
    MalformedNumber,
    /// A term was required: after a `.`, inside `()`, or in empty input.
    ExpectedTerm,
    /// A `λ` must be followed by at least one variable name.
    ExpectedBinder,
    /// The variable names after a `λ` must end with a `.`.
    ExpectedDot,
    /// A `.` anywhere other than after the variable names of a lambda.
    UnexpectedDot,
    /// A `(` without its `)`. The span is that of the `(`.
    UnclosedParenthesis,
    /// A `)` without a `(` before it.
    UnmatchedParenthesis,
    /// A name that is neither bound, nor a declared free variable, nor a
    /// known definition.
    UnboundVariable(String),
    /// A definition was referenced whose term has free variables, so it
    /// cannot be placed under binders without capturing them.
    DefinitionNotClosed(String),
    /// A number where the named notation expects a variable name.
    UnexpectedNumber,
    /// A name where the de Bruijn notation expects an index.
    UnexpectedIdentifier,
    /// An index smaller than the base of the notation: `0` when counting
    /// starts at one.
    IndexBelowBase,
    /// An index too large to represent.
    IndexTooLarge,
    /// An index that reaches past all enclosing binders.
    UnboundIndex {
        /// The index, zero-based.
        index: u32,
        /// The number of binders in scope where it occurs.
        binders: u32,
    },
    /// Source text longer than `u32::MAX` bytes.
    SourceTooLarge,
}

impl SyntaxError {
    pub(crate) const fn new(kind: SyntaxErrorKind, span: Span) -> Self {
        Self { kind, span }
    }

    /// Formats the error together with the offending line of `source`.
    #[must_use]
    pub fn render(&self, source: &str) -> String {
        format!("{}: {}\n{}", self.span.location(source), self.kind, excerpt(source, self.span))
    }
}

impl fmt::Display for SyntaxErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedCharacter(character) => {
                write!(formatter, "unexpected character {character:?}")
            }
            Self::MalformedNumber => formatter.write_str("a number must consist of digits only"),
            Self::ExpectedTerm => formatter.write_str("expected a term"),
            Self::ExpectedBinder => {
                formatter.write_str("expected a variable name after the lambda")
            }
            Self::ExpectedDot => formatter.write_str("expected `.` after the bound variables"),
            Self::UnexpectedDot => {
                formatter.write_str("a `.` may only follow the bound variables of a lambda")
            }
            Self::UnclosedParenthesis => formatter.write_str("this `(` is never closed"),
            Self::UnmatchedParenthesis => formatter.write_str("this `)` has no matching `(`"),
            Self::UnboundVariable(name) => write!(formatter, "unbound variable `{name}`"),
            Self::DefinitionNotClosed(name) => {
                write!(formatter, "definition `{name}` has free variables")
            }
            Self::UnexpectedNumber => {
                formatter.write_str("expected a variable name, found a number")
            }
            Self::UnexpectedIdentifier => {
                formatter.write_str("expected a de Bruijn index, found a name")
            }
            Self::IndexBelowBase => formatter.write_str("indices start at one in this notation"),
            Self::IndexTooLarge => formatter.write_str("index is too large"),
            Self::UnboundIndex { index, binders } => write!(
                formatter,
                "index {index} (zero-based) reaches past the {binders} binder(s) in scope"
            ),
            Self::SourceTooLarge => formatter.write_str("source text exceeds 4 GiB"),
        }
    }
}

impl fmt::Display for SyntaxError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} at bytes {}..{}", self.kind, self.span.start, self.span.end)
    }
}

impl std::error::Error for SyntaxError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rendering_shows_position_message_and_excerpt() {
        let source = "λx. x y";
        let error = SyntaxError::new(SyntaxErrorKind::UnboundVariable("y".into()), Span::new(7, 8));
        assert_eq!(error.render(source), "1:7: unbound variable `y`\nλx. x y\n      ^");
        assert_eq!(error.to_string(), "unbound variable `y` at bytes 7..8");
    }
}
