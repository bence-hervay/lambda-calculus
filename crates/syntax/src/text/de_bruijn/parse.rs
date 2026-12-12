//! Parsing the de Bruijn notation.

use lambda_term::{Depth, TermId, TermStore};

use super::IndexBase;
use crate::error::{SyntaxError, SyntaxErrorKind, resolve_index};
use crate::text::lexer::{Lexer, Token, TokenKind};
use crate::text::parser::{self, Dialect};

/// How de Bruijn text is read.
///
/// There is no default, because there is no default [`IndexBase`]:
/// [`ParseOptions::new`] gives the options of [`parse`] for a base.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ParseOptions {
    /// The number that denotes the innermost binder.
    pub base: IndexBase,
    /// The largest [free depth](TermStore::free_depth) the term may have:
    /// indices may reach this far past the binders in the text. Zero accepts
    /// closed terms only.
    pub free_depth: Depth,
}

impl ParseOptions {
    /// The options [`parse`] reads with: indices in this base, and closed
    /// terms only.
    #[must_use]
    pub const fn new(base: IndexBase) -> Self {
        Self { base, free_depth: Depth::ZERO }
    }
}

/// Parses a closed term whose indices are written in the given base.
///
/// # Errors
///
/// Fails on malformed text, on any index that reaches past its binders, and
/// on a number too large to be an index.
pub fn parse(source: &str, store: &mut TermStore, base: IndexBase) -> Result<TermId, SyntaxError> {
    parse_with(source, store, &ParseOptions::new(base))
}

/// Parses a term as specified by `options`.
///
/// # Errors
///
/// Fails on malformed text and on any index that reaches past its binders by
/// more than the allowed free depth.
pub fn parse_with(
    source: &str,
    store: &mut TermStore,
    options: &ParseOptions,
) -> Result<TermId, SyntaxError> {
    let mut dialect = Nameless { base: options.base, binders: options.free_depth.get() };
    parser::parse(source, store, &mut dialect)
}

struct Nameless {
    base: IndexBase,
    /// Binders in scope, including the allowance for free variables.
    binders: u32,
}

impl<'source> Dialect<'source> for Nameless {
    fn open_abstraction(&mut self, lexer: &mut Lexer<'source>) -> Result<u32, SyntaxError> {
        if let Some(Token { kind: TokenKind::Dot, .. }) = lexer.peek()? {
            lexer.next()?;
        }
        self.binders += 1;
        Ok(1)
    }

    fn close_abstraction(&mut self, binders: u32) {
        self.binders -= binders;
    }

    fn variable(
        &mut self,
        store: &mut TermStore,
        token: Token<'source>,
    ) -> Result<TermId, SyntaxError> {
        let error = |kind| SyntaxError::new(kind, token.span);
        let TokenKind::Number(digits) = token.kind else {
            return Err(error(SyntaxErrorKind::UnexpectedIdentifier));
        };
        let written: u32 = digits.parse().map_err(|_| error(SyntaxErrorKind::IndexTooLarge))?;
        let raw = written
            .checked_sub(self.base.offset())
            .ok_or_else(|| error(SyntaxErrorKind::IndexBelowBase))?;
        let index = resolve_index(raw, self.binders).map_err(|problem| error(problem.into()))?;
        Ok(store.var(index))
    }
}
