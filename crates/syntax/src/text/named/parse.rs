//! Parsing the named notation.

use std::collections::HashMap;
use std::fmt;
use std::hash::BuildHasher;

use lambda_term::{Depth, Level, TermId, TermStore};
use rustc_hash::FxHashMap;

use crate::error::{SyntaxError, SyntaxErrorKind};
use crate::text::lexer::{Lexer, Token, TokenKind};
use crate::text::parser::{self, Dialect};

/// A source of named closed terms that source text may refer to.
///
/// A name that is not bound by an enclosing lambda and is not a declared free
/// variable is looked up here; the term found is spliced in at that position.
pub trait Definitions {
    /// The term a name stands for, if any.
    fn lookup(&self, name: &str) -> Option<TermId>;
}

/// No definitions at all: every name must be a variable.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoDefinitions;

impl Definitions for NoDefinitions {
    fn lookup(&self, _name: &str) -> Option<TermId> {
        None
    }
}

impl<S: BuildHasher> Definitions for HashMap<String, TermId, S> {
    fn lookup(&self, name: &str) -> Option<TermId> {
        self.get(name).copied()
    }
}

impl<S: BuildHasher> Definitions for HashMap<&str, TermId, S> {
    fn lookup(&self, name: &str) -> Option<TermId> {
        self.get(name).copied()
    }
}

/// What a parse may refer to besides the variables it binds itself.
#[derive(Clone, Copy)]
pub struct ParseOptions<'context> {
    /// Names of the free variables the term may use, outermost first: the
    /// term is read as if it stood under one lambda per name, in this order.
    pub free_variables: &'context [&'context str],
    /// Closed terms that may be referred to by name.
    pub definitions: &'context dyn Definitions,
}

impl Default for ParseOptions<'_> {
    fn default() -> Self {
        Self { free_variables: &[], definitions: &NoDefinitions }
    }
}

/// The definitions are left out: a source of definitions need not be
/// printable.
impl fmt::Debug for ParseOptions<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ParseOptions")
            .field("free_variables", &self.free_variables)
            .finish_non_exhaustive()
    }
}

/// Parses a closed term.
///
/// # Errors
///
/// Fails on malformed text and on any name that is not bound by a lambda.
pub fn parse(source: &str, store: &mut TermStore) -> Result<TermId, SyntaxError> {
    parse_with(source, store, &ParseOptions::default())
}

/// Parses a term that may use the free variables and definitions in `options`.
///
/// # Errors
///
/// Fails on malformed text, on a name that cannot be resolved, and on a
/// reference to a definition that is not closed.
pub fn parse_with(
    source: &str,
    store: &mut TermStore,
    options: &ParseOptions<'_>,
) -> Result<TermId, SyntaxError> {
    let mut dialect = Named { scope: Scope::default(), definitions: options.definitions };
    for name in options.free_variables {
        dialect.scope.bind(name);
    }
    parser::parse(source, store, &mut dialect)
}

/// The variables in scope at the current position.
#[derive(Default)]
struct Scope<'names> {
    /// Names of the enclosing binders, outermost first.
    binders: Vec<&'names str>,
    /// For each name, the levels of the binders carrying it, innermost last.
    levels: FxHashMap<&'names str, Vec<Level>>,
}

impl<'names> Scope<'names> {
    fn depth(&self) -> Depth {
        Depth::new(u32::try_from(self.binders.len()).expect("binder count fits the source size"))
    }

    fn bind(&mut self, name: &'names str) {
        let level = self.depth().next_level();
        self.binders.push(name);
        self.levels.entry(name).or_default().push(level);
    }

    fn unbind(&mut self) {
        let name = self.binders.pop().expect("a binder is in scope");
        let levels = self.levels.get_mut(name).expect("the binder was recorded");
        levels.pop();
        if levels.is_empty() {
            self.levels.remove(name);
        }
    }

    /// The level of the innermost binder called `name`.
    fn resolve(&self, name: &str) -> Option<Level> {
        self.levels.get(name).and_then(|levels| levels.last().copied())
    }
}

struct Named<'context> {
    scope: Scope<'context>,
    definitions: &'context dyn Definitions,
}

impl<'source> Dialect<'source> for Named<'source> {
    fn open_abstraction(&mut self, lexer: &mut Lexer<'source>) -> Result<u32, SyntaxError> {
        let mut binders = 0;
        loop {
            let missing = if binders == 0 {
                SyntaxErrorKind::ExpectedBinder
            } else {
                SyntaxErrorKind::ExpectedDot
            };
            let Some(token) = lexer.next()? else {
                return Err(SyntaxError::new(missing, lexer.end_span()));
            };
            match token.kind {
                TokenKind::Identifier(name) => {
                    self.scope.bind(name);
                    binders += 1;
                }
                TokenKind::Dot if binders > 0 => return Ok(binders),
                _ => return Err(SyntaxError::new(missing, token.span)),
            }
        }
    }

    fn close_abstraction(&mut self, binders: u32) {
        for _ in 0..binders {
            self.scope.unbind();
        }
    }

    fn variable(
        &mut self,
        store: &mut TermStore,
        token: Token<'source>,
    ) -> Result<TermId, SyntaxError> {
        let TokenKind::Identifier(name) = token.kind else {
            return Err(SyntaxError::new(SyntaxErrorKind::UnexpectedNumber, token.span));
        };
        if let Some(level) = self.scope.resolve(name) {
            return Ok(store.var(level.index_at(self.scope.depth())));
        }
        match self.definitions.lookup(name) {
            Some(definition) if store.is_closed(definition) => Ok(definition),
            Some(_) => {
                Err(SyntaxError::new(SyntaxErrorKind::DefinitionNotClosed(name.into()), token.span))
            }
            None => {
                Err(SyntaxError::new(SyntaxErrorKind::UnboundVariable(name.into()), token.span))
            }
        }
    }
}
