//! The printer shared by the named and the de Bruijn notation.
//!
//! The two notations print the same grammar (see `crate::text::parser`) with
//! the same parentheses and differ only in how they write a binder and a
//! variable, which a `Notation` decides. Everything a notation offers is
//! built here from two walks:
//!
//! * `write` goes over the term as a tree and produces the text, onto a
//!   string, a formatter or a writer;
//! * `measure` goes over the term as a graph and produces the length of
//!   that text without producing the text, so that the size of an output is
//!   known, and can be refused, before anything is allocated for it.
//!
//! The two share the rule for parentheses (`Shape::needs_parentheses`),
//! the punctuation of the notation and the notation's own account of its
//! variables and binders, and the tests check on every small term and for
//! every option that they agree to the byte.

mod digits;
mod length;
mod limit;
mod notation;
mod position;
mod sink;
#[cfg(test)]
pub(crate) mod specification;
#[cfg(test)]
mod tests;
mod write;

use std::{fmt, io};

use lambda_term::{TermId, TermStore};

pub(crate) use self::digits::{decimal_length, write_decimal};
pub(crate) use self::length::measure;
pub use self::limit::{TextLength, TextLimit, TextTooLong};
pub(crate) use self::notation::{Notation, Punctuation, ScopeLevel};
use self::sink::Formatted;
pub(crate) use self::sink::Sink;
use self::write::write;
use crate::buffered::Buffered;

/// The number of bytes the text of `term` has in the given notation,
/// whatever it takes to find out. Saturates at `u64::MAX`.
///
/// For a notation without names that is one visit to every distinct
/// subterm. A notation with names measures with [`length_within`].
pub(crate) fn length<N: Notation>(store: &TermStore, term: TermId, notation: &N) -> u64 {
    measure(store, term, notation, TextLimit::UNLIMITED).length.bytes()
}

/// The length of the text of `term` in the given notation, as far as it
/// takes to know whether the text is within `limit`: exact for a text that
/// is, and exact or a lower bound above the limit for one that is not.
pub(crate) fn length_within<N: Notation>(
    store: &TermStore,
    term: TermId,
    notation: &N,
    limit: TextLimit,
) -> TextLength {
    measure(store, term, notation, limit).length
}

/// Whether the text of `term` in the given notation is no longer than
/// `limit`, found out in a number of steps in proportion to the term as a
/// graph and to the limit.
pub(crate) fn is_within<N: Notation>(
    store: &TermStore,
    term: TermId,
    notation: &N,
    limit: TextLimit,
) -> bool {
    match length_within(store, term, notation, limit) {
        TextLength::Exactly(length) => length <= limit.get(),
        TextLength::AtLeast(_) => false,
    }
}

/// The text of `term` in the given notation.
pub(crate) fn print<N: Notation>(store: &TermStore, term: TermId, notation: &mut N) -> String {
    let mut text = String::new();
    let Ok(()) = write(store, term, notation, &mut text);
    text
}

/// The text of `term` in the given notation, if it is no longer than
/// `limit`. The string is allocated once, at its final size.
pub(crate) fn print_within<N: Notation>(
    store: &TermStore,
    term: TermId,
    notation: &mut N,
    limit: TextLimit,
) -> Result<String, TextTooLong> {
    let length = length_within(store, term, notation, limit);
    if length.bytes() > limit.get() {
        return Err(TextTooLong { length, limit });
    }
    // Only a length that does not fit 64 bits is still inexact here, under
    // no limit at all. It cannot be allocated, and asking for it fails like
    // any allocation that is too large.
    let capacity = usize::try_from(length.bytes()).unwrap_or(usize::MAX);
    let mut text = String::with_capacity(capacity);
    let Ok(()) = write(store, term, notation, &mut text);
    debug_assert_eq!(text.len(), capacity, "the text has the length that was measured");
    Ok(text)
}

/// Writes the text of `term` in the given notation to `writer`.
pub(crate) fn write_to<N: Notation>(
    store: &TermStore,
    term: TermId,
    notation: &mut N,
    writer: impl io::Write,
) -> io::Result<()> {
    let mut buffered = Buffered::new(writer);
    write(store, term, notation, &mut buffered)?;
    buffered.finish()
}

/// Writes the text of `term` in the given notation to a formatter.
pub(crate) fn format<N: Notation>(
    store: &TermStore,
    term: TermId,
    notation: &mut N,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    write(store, term, notation, &mut Formatted(formatter))
}
