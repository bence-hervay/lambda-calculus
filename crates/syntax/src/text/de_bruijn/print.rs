//! Printing the de Bruijn notation.

use std::io;
use std::ops::Range;

use lambda_term::{Index, TermId, TermStore};

use super::IndexBase;
use crate::LambdaSymbol;
use crate::text::printer::{
    self, Notation, Punctuation, ScopeLevel, Sink, TextLimit, TextTooLong, decimal_length,
    write_decimal,
};

/// How a term is printed in the de Bruijn notation.
///
/// There is no default, because there is no default [`IndexBase`]:
/// [`PrintOptions::new`] gives the options of [`print()`] for a base.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PrintOptions {
    /// The number that denotes the innermost binder.
    pub base: IndexBase,
    /// How to write the lambda symbol.
    pub lambda: LambdaSymbol,
}

impl PrintOptions {
    /// The options [`print()`] writes with: indices in this base, and the
    /// default lambda symbol.
    #[must_use]
    pub fn new(base: IndexBase) -> Self {
        Self { base, lambda: LambdaSymbol::default() }
    }
}

/// Prints a term with the given index base. The output parses back to the
/// same term.
///
/// The text is as large as the term written out as a tree.
/// [`printed_length`] says how large without printing, [`print_within`]
/// prints only up to a limit, and [`write()`] prints without holding the text
/// in memory.
#[must_use]
pub fn print(store: &TermStore, term: TermId, base: IndexBase) -> String {
    print_with(store, term, &PrintOptions::new(base))
}

/// Prints a term as specified by `options`.
#[must_use]
pub fn print_with(store: &TermStore, term: TermId, options: &PrintOptions) -> String {
    printer::print(store, term, &mut NamelessNotation::new(store, term, options))
}

/// The number of bytes [`print()`] produces for `term`, computed without
/// printing. Saturates at `u64::MAX`.
///
/// The length is exact and costs one visit to every distinct subterm: a
/// subterm that occurs many times is measured once.
///
/// It is a plain number, where
/// [`named::printed_length`](crate::named::printed_length) takes a limit and
/// may answer with a lower bound, because a variable is written here as its
/// index: the text of a subterm is the same wherever the subterm stands, so
/// the length of a text is a function of the term as it is stored. A name
/// depends on how deep its binder is.
#[must_use]
pub fn printed_length(store: &TermStore, term: TermId, base: IndexBase) -> u64 {
    printed_length_with(store, term, &PrintOptions::new(base))
}

/// The number of bytes [`print_with`] produces for `term` with these
/// options, computed without printing. Saturates at `u64::MAX`.
#[must_use]
pub fn printed_length_with(store: &TermStore, term: TermId, options: &PrintOptions) -> u64 {
    printer::length(store, term, &NamelessNotation::new(store, term, options))
}

/// Prints a term with the given index base if its text is no longer than
/// `limit`.
///
/// # Errors
///
/// Fails, without building anything, if the text would be longer than the
/// limit. The error states the length.
pub fn print_within(
    store: &TermStore,
    term: TermId,
    base: IndexBase,
    limit: TextLimit,
) -> Result<String, TextTooLong> {
    print_within_with(store, term, &PrintOptions::new(base), limit)
}

/// Prints a term as specified by `options` if its text is no longer than
/// `limit`.
///
/// # Errors
///
/// Fails, without building anything, if the text would be longer than the
/// limit. The error states the length.
pub fn print_within_with(
    store: &TermStore,
    term: TermId,
    options: &PrintOptions,
    limit: TextLimit,
) -> Result<String, TextTooLong> {
    printer::print_within(store, term, &mut NamelessNotation::new(store, term, options), limit)
}

/// Writes the text [`print()`] produces for `term` to `writer`, without
/// building it in memory.
///
/// The text is handed over in chunks of a few kilobytes, so the writer need
/// not be buffered. It is not flushed.
///
/// # Errors
///
/// Fails if the writer does. Part of the text may have been written by then.
pub fn write(
    store: &TermStore,
    term: TermId,
    base: IndexBase,
    writer: impl io::Write,
) -> io::Result<()> {
    write_with(store, term, &PrintOptions::new(base), writer)
}

/// Writes the text [`print_with`] produces for `term` with these options to
/// `writer`, without building it in memory.
///
/// # Errors
///
/// Fails if the writer does. Part of the text may have been written by then.
pub fn write_with(
    store: &TermStore,
    term: TermId,
    options: &PrintOptions,
    writer: impl io::Write,
) -> io::Result<()> {
    printer::write_to(store, term, &mut NamelessNotation::new(store, term, options), writer)
}

/// The de Bruijn notation as the printer sees it: a binder is written as
/// nothing but its lambda, and a variable as a number.
pub(crate) struct NamelessNotation {
    base: IndexBase,
    lambda: LambdaSymbol,
    /// The free depth of the term: the scope around it, which has no names.
    outermost_level: ScopeLevel,
}

impl NamelessNotation {
    pub(crate) fn new(store: &TermStore, term: TermId, options: &PrintOptions) -> Self {
        Self {
            base: options.base,
            lambda: options.lambda,
            outermost_level: ScopeLevel::new(u64::from(store.free_depth(term).get())),
        }
    }

    /// The number written for a variable.
    fn written(&self, index: Index) -> u64 {
        u64::from(index.get()) + u64::from(self.base.offset())
    }
}

impl Notation for NamelessNotation {
    fn punctuation(&self) -> Punctuation {
        // Every abstraction is written out: `λ λ λ 2`.
        let (lambda, between_binders) = match self.lambda {
            LambdaSymbol::Greek => ("λ", " λ"),
            LambdaSymbol::Backslash => ("\\", " \\"),
        };
        Punctuation { lambda, between_binders, before_body: " " }
    }

    fn outermost_level(&self) -> ScopeLevel {
        self.outermost_level
    }

    fn write_variable<S: Sink>(
        &mut self,
        index: Index,
        _level: ScopeLevel,
        sink: &mut S,
    ) -> Result<(), S::Error> {
        write_decimal(self.written(index), sink)
    }

    fn write_binder<S: Sink>(&mut self, _level: ScopeLevel, _sink: &mut S) -> Result<(), S::Error> {
        Ok(())
    }

    fn variable_length(&self, index: Index) -> u64 {
        decimal_length(self.written(index))
    }

    fn name_length(&self, _level: ScopeLevel) -> u64 {
        0
    }

    fn uniform_name_length(&self, _levels: Range<ScopeLevel>) -> Option<u64> {
        Some(0)
    }
}
