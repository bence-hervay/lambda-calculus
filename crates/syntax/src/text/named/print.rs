//! Printing the named notation.

use std::{fmt, io};

use lambda_term::analysis::measure;
use lambda_term::{Index, TermId, TermStore};

use super::scope::Scope;
use crate::LambdaSymbol;
use crate::text::printer::{
    self, Notation, Punctuation, ScopeLevel, Sink, TextLength, TextLimit, TextTooLong,
};

/// How a term is printed in the named notation.
#[derive(Clone, Copy, Debug, Default)]
pub struct PrintOptions<'context> {
    /// Names for the term's free variables, outermost first, as in
    /// [`ParseOptions::free_variables`](super::ParseOptions::free_variables).
    /// Free variables that reach past these names receive generated ones.
    pub free_variables: &'context [&'context str],
    /// How to write the lambda symbol.
    pub lambda: LambdaSymbol,
}

/// Prints a term with generated variable names.
///
/// Binders are named by how deeply they are nested (`a`, `b`, `c`, …), so two
/// alpha-equivalent terms print as the same text. The output parses back to
/// the same term.
///
/// Free variables are named the same way, outermost first, and the binders
/// of the term after all of them, whether the term uses them all or not:
/// `λ. 9`, under nine free variables, prints as `λj. a`. Reading it back
/// takes [`ParseOptions::free_variables`](super::ParseOptions::free_variables)
/// with the nine names `a` to `i`, which [`default_name`](super::default_name)
/// gives.
///
/// The text is as large as the term written out as a tree, which sharing can
/// make exponentially larger than the stored graph. [`printed_length`] says
/// how large without printing, [`print_within`] prints only up to a limit,
/// and [`write()`] prints without holding the text in memory.
#[must_use]
pub fn print(store: &TermStore, term: TermId) -> String {
    print_with(store, term, &PrintOptions::default())
}

/// Prints a term as specified by `options`.
#[must_use]
pub fn print_with(store: &TermStore, term: TermId, options: &PrintOptions<'_>) -> String {
    printer::print(store, term, &mut NamedNotation::new(store, term, options))
}

/// How long the text [`print()`] produces for `term` is, worked out without
/// printing and as far as it takes to know whether the text is within
/// `limit`.
///
/// * A text of at most `limit` bytes is measured exactly.
/// * A longer text is measured exactly where that is cheap, and is
///   otherwise reported as [`AtLeast`](TextLength::AtLeast) a number of
///   bytes that is itself more than the limit.
/// * [`TextLimit::UNLIMITED`] asks for the exact length, whatever it costs.
///
/// A length that does not fit 64 bits is at least `u64::MAX` under any
/// limit.
///
/// ```
/// use lambda_syntax::{TextLength, TextLimit, named};
/// use lambda_term::{Index, TermStore};
///
/// // A variable applied to itself, the result applied to itself, and so
/// // on forty times: 41 nodes, and three terabytes of text.
/// let mut store = TermStore::new();
/// let mut term = store.var(Index::ZERO);
/// for _ in 0..40 {
///     term = store.app(term, term);
/// }
/// assert_eq!(
///     named::printed_length(&store, term, TextLimit::DEFAULT),
///     TextLength::Exactly(3 * (1 << 40) - 3)
/// );
/// ```
///
/// # Why this takes a limit
///
/// In this notation the length of a text is not a function of the term as
/// it is stored. A binder is named by how deeply it is nested, and names
/// grow: `z` is followed by `a1`, `z9` by `a10`. A subterm that is stored
/// once and occurs at several depths therefore has texts of several
/// lengths, and adding them up can take one visit for each depth at which
/// each subterm occurs, which is more than reading the term as a graph
/// takes and can be very much more. The limit says how far that is worth
/// going: far enough to know whether the text fits.
///
/// The de Bruijn notation and binary lambda calculus write a variable as
/// its index, which is the same wherever the subterm stands, so
/// [`de_bruijn::printed_length`](crate::de_bruijn::printed_length) and
/// [`blc::encoded_length`](crate::blc::encoded_length) are plain numbers
/// that cost one visit to every distinct subterm.
///
/// # Cost
///
/// One visit to every distinct subterm, for everything but the names. The
/// names take no further visits while they are all of one length, which
/// they are in a term that nests fewer than 26 binders and is printed
/// without names for free variables. Otherwise a subterm whose names
/// straddle a step in length is visited once more for every depth at which
/// it occurs:
///
/// * while the bytes of the text that are not part of a name fit the limit,
///   that goes on until the length is exact. It is never more than one
///   visit for each node of the term as a tree, and such a tree has at most
///   two nodes for each of those bytes: work in proportion to the limit;
/// * once those bytes alone exceed the limit, it stops after four such
///   visits for every distinct subterm (and 4 096 more), and the answer is
///   then a lower bound: the number of those bytes.
#[must_use]
pub fn printed_length(store: &TermStore, term: TermId, limit: TextLimit) -> TextLength {
    printed_length_with(store, term, &PrintOptions::default(), limit)
}

/// How long the text [`print_with`] produces for `term` with these options
/// is, worked out without printing and as far as it takes to know whether
/// the text is within `limit`; see [`printed_length`].
///
/// Names of different lengths given for free variables count as steps in
/// length like those of generated names.
#[must_use]
pub fn printed_length_with(
    store: &TermStore,
    term: TermId,
    options: &PrintOptions<'_>,
    limit: TextLimit,
) -> TextLength {
    printer::length_within(store, term, &NamedNotation::new(store, term, options), limit)
}

/// Prints a term if its text is no longer than `limit`.
///
/// # Errors
///
/// Fails, without building anything, if the text would be longer than the
/// limit. The error states the length as [`printed_length`] finds it.
pub fn print_within(
    store: &TermStore,
    term: TermId,
    limit: TextLimit,
) -> Result<String, TextTooLong> {
    print_within_with(store, term, &PrintOptions::default(), limit)
}

/// Prints a term as specified by `options` if its text is no longer than
/// `limit`.
///
/// # Errors
///
/// Fails, without building anything, if the text would be longer than the
/// limit. The error states the length as [`printed_length`] finds it.
pub fn print_within_with(
    store: &TermStore,
    term: TermId,
    options: &PrintOptions<'_>,
    limit: TextLimit,
) -> Result<String, TextTooLong> {
    printer::print_within(store, term, &mut NamedNotation::new(store, term, options), limit)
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
pub fn write(store: &TermStore, term: TermId, writer: impl io::Write) -> io::Result<()> {
    write_with(store, term, &PrintOptions::default(), writer)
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
    options: &PrintOptions<'_>,
    writer: impl io::Write,
) -> io::Result<()> {
    printer::write_to(store, term, &mut NamedNotation::new(store, term, options), writer)
}

/// A term for a message: its text if that is no longer than `limit`, and
/// otherwise a note of its size.
///
/// A term in a store can be astronomically larger as text than as a graph,
/// so a message must not print one unseen. The value returned here can be
/// formatted like any other and never produces more than the limit:
///
/// ```
/// use lambda_syntax::{TextLimit, named};
/// use lambda_term::{Index, TermStore};
///
/// let mut store = TermStore::new();
/// let variable = store.var(Index::ZERO);
/// let identity = store.abs(variable);
/// let mut large = identity;
/// for _ in 0..40 {
///     large = store.app(large, large);
/// }
/// let limit = TextLimit::bytes(80);
/// assert_eq!(named::bounded(&store, identity, limit).to_string(), "λa. a");
/// assert_eq!(
///     format!("found {}", named::bounded(&store, large, limit)),
///     "found a term of 3298534883327 nodes"
/// );
/// ```
///
/// Deciding which of the two to show takes a number of steps in proportion
/// to the term as a graph and to the limit, and nothing is allocated for a
/// text that is not shown.
#[must_use]
pub fn bounded(store: &TermStore, term: TermId, limit: TextLimit) -> Bounded<'_> {
    Bounded::new(store, term, PrintOptions::default(), limit)
}

/// A term for a message, printed as specified by `options` if its text is
/// no longer than `limit`; see [`bounded`].
#[must_use]
pub fn bounded_with<'context>(
    store: &'context TermStore,
    term: TermId,
    options: &PrintOptions<'context>,
    limit: TextLimit,
) -> Bounded<'context> {
    Bounded::new(store, term, *options, limit)
}

/// A term that displays as its text in the named notation, or as a note of
/// its size if the text would be longer than a limit. Made by [`bounded`]
/// and [`bounded_with`].
///
/// A term that is too long displays as `a term of N nodes`, with the number
/// of nodes of the term written out as a tree, and as
/// `a term of at least N nodes` where that count has saturated.
#[derive(Clone, Copy, Debug)]
pub struct Bounded<'context> {
    store: &'context TermStore,
    term: TermId,
    options: PrintOptions<'context>,
    limit: TextLimit,
    is_printed: bool,
}

impl<'context> Bounded<'context> {
    fn new(
        store: &'context TermStore,
        term: TermId,
        options: PrintOptions<'context>,
        limit: TextLimit,
    ) -> Self {
        let notation = NamedNotation::new(store, term, &options);
        let is_printed = printer::is_within(store, term, &notation, limit);
        Self { store, term, options, limit, is_printed }
    }

    /// The term.
    #[must_use]
    pub const fn term(&self) -> TermId {
        self.term
    }

    /// The longest text that is shown.
    #[must_use]
    pub const fn limit(&self) -> TextLimit {
        self.limit
    }

    /// Whether the text of the term is within the limit, so that the term
    /// displays as its text and not as a note of its size.
    #[must_use]
    pub const fn is_printed(&self) -> bool {
        self.is_printed
    }
}

impl fmt::Display for Bounded<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_printed() {
            let mut notation = NamedNotation::new(self.store, self.term, &self.options);
            return printer::format(self.store, self.term, &mut notation, formatter);
        }
        let nodes = measure(self.store, self.term).tree_nodes;
        let at_least = if nodes == u64::MAX { "at least " } else { "" };
        write!(formatter, "a term of {at_least}{nodes} nodes")
    }
}

/// The named notation as the printer sees it: binders and variables are
/// written as the names of a [`Scope`].
pub(crate) struct NamedNotation<'context> {
    lambda: LambdaSymbol,
    scope: Scope<'context>,
}

impl<'context> NamedNotation<'context> {
    pub(crate) fn new(store: &TermStore, term: TermId, options: &PrintOptions<'context>) -> Self {
        Self {
            lambda: options.lambda,
            scope: Scope::new(options.free_variables, store.free_depth(term)),
        }
    }
}

impl Notation for NamedNotation<'_> {
    fn punctuation(&self) -> Punctuation {
        Punctuation { lambda: self.lambda.as_str(), between_binders: " ", before_body: ". " }
    }

    fn outermost_level(&self) -> ScopeLevel {
        self.scope.outermost_level()
    }

    fn write_variable<S: Sink>(
        &mut self,
        _index: Index,
        level: ScopeLevel,
        sink: &mut S,
    ) -> Result<(), S::Error> {
        sink.text(self.scope.name(level))
    }

    fn write_binder<S: Sink>(&mut self, level: ScopeLevel, sink: &mut S) -> Result<(), S::Error> {
        sink.text(self.scope.name(level))
    }

    fn variable_length(&self, _index: Index) -> u64 {
        0
    }

    fn name_length(&self, level: ScopeLevel) -> u64 {
        self.scope.name_length(level)
    }

    fn uniform_name_length(&self, levels: std::ops::Range<ScopeLevel>) -> Option<u64> {
        self.scope.uniform_name_length(levels)
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::Depth;

    use super::*;

    #[test]
    fn a_free_depth_near_the_largest_costs_no_more_than_a_closed_term() {
        // The outermost of two thousand million free variables, under a
        // binder that is named after all of them.
        let mut store = TermStore::new();
        let variable = store.var(Index::MAX);
        let term = store.abs(variable);
        assert_eq!(store.free_depth(term), Depth::new(Index::MAX.get()));
        let mut notation = NamedNotation::new(&store, term, &PrintOptions::default());
        let text = printer::print(&store, term, &mut notation);
        assert_eq!(text, "λw82595524. a");
        // The two names that were written, one at a time, and a few
        // numbers: what the scope of a closed term holds too.
        let mut closed = NamedNotation::new(&store, variable, &PrintOptions::default());
        let _ = printer::print(&store, variable, &mut closed);
        let held = notation.scope.held_bytes();
        assert!(held <= 1024, "{held} bytes");
        assert!(held <= closed.scope.held_bytes() + 32, "{held} bytes");

        // Every way of writing the term agrees.
        assert_eq!(print(&store, term), text);
        let length = TextLength::Exactly(text.len() as u64);
        assert_eq!(printed_length(&store, term, TextLimit::DEFAULT), length);
        assert_eq!(print_within(&store, term, TextLimit::bytes(14)).as_deref(), Ok(text.as_str()));
        assert_eq!(bounded(&store, term, TextLimit::DEFAULT).to_string(), text);
        let mut written = Vec::new();
        write(&store, term, &mut written).expect("a vector takes every byte");
        assert_eq!(written, text.as_bytes());
    }
}
