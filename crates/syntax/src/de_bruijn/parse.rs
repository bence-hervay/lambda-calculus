//! Parsing the de Bruijn notation.

use lambda_term::{Depth, Index, TermId, TermStore};

use super::IndexBase;
use crate::error::{SyntaxError, SyntaxErrorKind};
use crate::lexer::{Lexer, Token, TokenKind};
use crate::parser::{self, Dialect};

/// How de Bruijn text is read.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ParseOptions {
    /// The number that denotes the innermost binder.
    pub base: IndexBase,
    /// How many free variables the term may use: indices may reach this far
    /// past the binders in the text. Zero accepts closed terms only.
    pub free_variables: Depth,
}

/// Parses a closed term.
///
/// # Errors
///
/// Fails on malformed text and on any index that reaches past its binders.
pub fn parse(source: &str, store: &mut TermStore, base: IndexBase) -> Result<TermId, SyntaxError> {
    parse_with(source, store, &ParseOptions { base, free_variables: Depth::ZERO })
}

/// Parses a term as specified by `options`.
///
/// # Errors
///
/// Fails on malformed text and on any index that reaches past its binders by
/// more than the allowed number of free variables.
pub fn parse_with(
    source: &str,
    store: &mut TermStore,
    options: &ParseOptions,
) -> Result<TermId, SyntaxError> {
    let mut dialect = Nameless { base: options.base, binders: options.free_variables.get() };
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
        if raw >= self.binders {
            return Err(error(SyntaxErrorKind::UnboundIndex { index: raw, binders: self.binders }));
        }
        let index = Index::try_new(raw).ok_or_else(|| error(SyntaxErrorKind::IndexTooLarge))?;
        Ok(store.var(index))
    }
}
