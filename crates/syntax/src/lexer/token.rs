//! Tokens of the text formats.

use crate::source::Span;

/// A token and where it was found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Token<'source> {
    pub(crate) kind: TokenKind<'source>,
    pub(crate) span: Span,
}

/// The kinds of token shared by the named and the de Bruijn notation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TokenKind<'source> {
    /// `λ` or `\`.
    Lambda,
    /// `.`
    Dot,
    /// `(`
    LeftParenthesis,
    /// `)`
    RightParenthesis,
    /// A variable name.
    Identifier(&'source str),
    /// A run of decimal digits, kept as text so that overflow is the
    /// parser's decision.
    Number(&'source str),
}
