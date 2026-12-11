//! Errors of the text formats.

use std::fmt;

use crate::source::Span;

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

    /// The same error in a text that begins `offset` bytes into a larger
    /// one, as an error of the larger text: see [`Span::offset_by`].
    ///
    /// ```
    /// use lambda_syntax::named;
    /// use lambda_term::TermStore;
    ///
    /// let file = "id = λx. y\n";
    /// let term = &file[4..];
    /// let error = named::parse(term, &mut TermStore::new()).unwrap_err();
    /// assert_eq!(error.offset_by(4).render(file), "1:10: unbound variable `y`\nid = λx. y\n         ^");
    /// ```
    #[must_use]
    pub fn offset_by(self, offset: u32) -> Self {
        Self { kind: self.kind, span: self.span.offset_by(offset) }
    }

    /// Formats the error together with the offending line of `source`: its
    /// [location](Span::location), the message, and the
    /// [excerpt](Span::excerpt).
    #[must_use]
    pub fn render(&self, source: &str) -> String {
        format!("{}: {}\n{}", self.span.location(source), self.kind, self.span.excerpt(source))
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

    #[test]
    fn an_error_in_a_piece_of_a_file_is_moved_to_its_place_in_the_file() {
        let file = "true = λa b. a\r\nnot = λp. p fals true\r\n";
        let offset = u32::try_from(file.find("λp").unwrap()).unwrap();
        let kind = SyntaxErrorKind::UnboundVariable("fals".into());
        let in_term = SyntaxError::new(kind.clone(), Span::new(7, 11));
        let in_file = in_term.offset_by(offset);
        assert_eq!(in_file, SyntaxError::new(kind, Span::new(offset + 7, offset + 11)));
        assert_eq!(in_file.span.text(file), "fals");
        assert_eq!(
            in_file.render(file),
            "2:13: unbound variable `fals`\nnot = λp. p fals true\n            ^^^^",
            "the carriage return of the line ending is not shown"
        );
    }
}
