//! The grammar shared by the named and the de Bruijn notation.
//!
//! ```text
//! term        := application | abstraction
//! abstraction := LAMBDA binders term          -- extends as far right as possible
//! application := atom+ abstraction?           -- associates to the left
//! atom        := VARIABLE | "(" term ")"
//! ```
//!
//! The two notations differ only in what `binders` and `VARIABLE` look like,
//! which a [`Dialect`] decides. The parser keeps its own stack of unfinished
//! constructs, so nesting depth is limited by memory, not by the host stack.

use lambda_term::{TermId, TermStore};

use crate::error::{SyntaxError, SyntaxErrorKind};
use crate::source::Span;
use crate::text::lexer::{Lexer, Token, TokenKind};

/// The notation-specific parts of the grammar.
pub(crate) trait Dialect<'source> {
    /// Consumes whatever follows a lambda symbol up to the start of the body
    /// and returns how many abstractions that opens.
    fn open_abstraction(&mut self, lexer: &mut Lexer<'source>) -> Result<u32, SyntaxError>;

    /// Leaves the scope of the `binders` innermost abstractions.
    fn close_abstraction(&mut self, binders: u32);

    /// Converts a variable token (a name or a number) into a term.
    fn variable(
        &mut self,
        store: &mut TermStore,
        token: Token<'source>,
    ) -> Result<TermId, SyntaxError>;
}

/// What started a construct that is still being parsed.
enum Opener {
    /// The beginning of the source.
    Start,
    /// A `(` at the given position.
    Parenthesis { open: Span },
    /// A lambda with its binders.
    Abstraction { binders: u32 },
}

/// A construct that is still being parsed, with the application built so far
/// from the atoms seen inside it.
struct Frame {
    opener: Opener,
    term: Option<TermId>,
}

/// Parses one complete term from `source` into `store`.
pub(crate) fn parse<'source>(
    source: &'source str,
    store: &mut TermStore,
    dialect: &mut impl Dialect<'source>,
) -> Result<TermId, SyntaxError> {
    let mut lexer = Lexer::new(source)?;
    let mut frames = vec![Frame { opener: Opener::Start, term: None }];
    loop {
        let Some(token) = lexer.next()? else {
            return close_at_end(store, dialect, frames, lexer.end_span());
        };
        match token.kind {
            TokenKind::Identifier(_) | TokenKind::Number(_) => {
                let variable = dialect.variable(store, token)?;
                apply_to(store, &mut frames, variable);
            }
            TokenKind::LeftParenthesis => {
                frames.push(Frame { opener: Opener::Parenthesis { open: token.span }, term: None });
            }
            TokenKind::Lambda => {
                let binders = dialect.open_abstraction(&mut lexer)?;
                frames.push(Frame { opener: Opener::Abstraction { binders }, term: None });
            }
            TokenKind::RightParenthesis => {
                close_parenthesis(store, dialect, &mut frames, token.span)?;
            }
            TokenKind::Dot => {
                return Err(SyntaxError::new(SyntaxErrorKind::UnexpectedDot, token.span));
            }
        }
    }
}

/// Appends an atom to the application under construction in the innermost
/// frame.
fn apply_to(store: &mut TermStore, frames: &mut [Frame], atom: TermId) {
    let frame = frames.last_mut().expect("the start frame is always present");
    frame.term = Some(match frame.term {
        None => atom,
        Some(function) => store.app(function, atom),
    });
}

/// Handles a `)`: finishes every abstraction opened since the matching `(`,
/// then the parenthesised term itself.
fn close_parenthesis<'source>(
    store: &mut TermStore,
    dialect: &mut impl Dialect<'source>,
    frames: &mut Vec<Frame>,
    close: Span,
) -> Result<(), SyntaxError> {
    loop {
        let frame = frames.pop().expect("the start frame is always present");
        let expected_term = SyntaxError::new(SyntaxErrorKind::ExpectedTerm, close);
        match frame.opener {
            Opener::Start => {
                return Err(SyntaxError::new(SyntaxErrorKind::UnmatchedParenthesis, close));
            }
            Opener::Abstraction { binders } => {
                let body = frame.term.ok_or(expected_term)?;
                dialect.close_abstraction(binders);
                let abstraction = store.abs_many(binders, body);
                apply_to(store, frames, abstraction);
            }
            Opener::Parenthesis { .. } => {
                let inner = frame.term.ok_or(expected_term)?;
                apply_to(store, frames, inner);
                return Ok(());
            }
        }
    }
}

/// Handles the end of the source: finishes every open abstraction and returns
/// the complete term.
fn close_at_end<'source>(
    store: &mut TermStore,
    dialect: &mut impl Dialect<'source>,
    mut frames: Vec<Frame>,
    end: Span,
) -> Result<TermId, SyntaxError> {
    loop {
        let frame = frames.pop().expect("the start frame is always present");
        let expected_term = SyntaxError::new(SyntaxErrorKind::ExpectedTerm, end);
        match frame.opener {
            Opener::Start => return frame.term.ok_or(expected_term),
            Opener::Abstraction { binders } => {
                let body = frame.term.ok_or(expected_term)?;
                dialect.close_abstraction(binders);
                let abstraction = store.abs_many(binders, body);
                apply_to(store, &mut frames, abstraction);
            }
            Opener::Parenthesis { open } => {
                return Err(SyntaxError::new(SyntaxErrorKind::UnclosedParenthesis, open));
            }
        }
    }
}
