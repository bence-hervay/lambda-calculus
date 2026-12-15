//! Writing terms as their graphs.

use std::convert::Infallible;
use std::io;

use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{TermId, TermStore, TermTable};

use super::limit::{ByteLimit, EncodingTooLong};
use super::number::{self, MOST_BYTES};
use crate::buffered::Buffered;

/// What a node is written as: its head, and for an application the number
/// that places its argument.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Written {
    pub(super) head: u64,
    pub(super) argument: Option<u64>,
}

impl Written {
    /// The node numbered `number` whose subterms are numbered as `folded`
    /// says.
    ///
    /// This is the one place that knows how a node is written; the decoder
    /// reads it back, and the tests hold the two together.
    fn of(number: u32, folded: Folded<u32>) -> Self {
        // A node refers only to nodes before it, at least one place back.
        let back = |earlier: u32| u64::from(number - earlier - 1);
        match folded {
            Folded::Var(index) => Self { head: 3 * u64::from(index.get()), argument: None },
            Folded::Abs(body) => Self { head: 3 * back(body) + 1, argument: None },
            Folded::App(function, argument) => {
                Self { head: 3 * back(function) + 2, argument: Some(back(argument)) }
            }
        }
    }

    /// How many bytes it takes.
    const fn length(self) -> u64 {
        number::length(self.head)
            + match self.argument {
                Some(argument) => number::length(argument),
                None => 0,
            }
    }
}

/// Calls `each` with every node of `term` as it is written, in order, and
/// gives the count of them.
fn nodes(store: &TermStore, term: TermId, mut each: impl FnMut(Written)) -> u64 {
    let mut numbers: TermTable<u32> = TermTable::new();
    let mut count: u32 = 0;
    tabulate(store, term, &mut numbers, |_, folded| {
        let number = count;
        each(Written::of(number, folded));
        // A store holds fewer than 2³² nodes.
        count += 1;
        number
    });
    u64::from(count)
}

/// The count of the nodes of `term`, and the length of its encoding.
fn measured(store: &TermStore, term: TermId) -> (u64, u64) {
    let mut length: u64 = 0;
    let count = nodes(store, term, |written| length += written.length());
    (count, number::length(count) + length)
}

/// Sends the bytes of the encoding of `term`, which has `count` nodes, to
/// `sink`, in order, a few at a time.
fn emit<E>(
    store: &TermStore,
    term: TermId,
    count: u64,
    mut sink: impl FnMut(&[u8]) -> Result<(), E>,
) -> Result<(), E> {
    let mut buffer = [0; MOST_BYTES];
    sink(number::written(count, &mut buffer))?;
    let mut failed = None;
    nodes(store, term, |written| {
        if failed.is_some() {
            return;
        }
        let sent = sink(number::written(written.head, &mut buffer)).and_then(|()| {
            written.argument.map_or(Ok(()), |argument| sink(number::written(argument, &mut buffer)))
        });
        if let Err(error) = sent {
            failed = Some(error);
        }
    });
    failed.map_or(Ok(()), Err)
}

/// Sends the bytes of the encoding of `term` to `sink`, in order, a few at
/// a time: what the decoder compares the bytes it read with.
pub(super) fn emit_measured<E>(
    store: &TermStore,
    term: TermId,
    sink: impl FnMut(&[u8]) -> Result<(), E>,
) -> Result<(), E> {
    let (count, _) = measured(store, term);
    emit(store, term, count, sink)
}

/// Encodes a term as its graph.
///
/// Free variables are encoded like bound ones, by their index; such output
/// is only meaningful to a decoder that allows the same number of free
/// variables.
///
/// The encoding has [`encoded_length`] bytes, which grow with the term as
/// a graph. [`encode_within`] encodes only up to a limit, and [`write()`]
/// encodes without holding the bytes in memory.
///
/// ```
/// use lambda_syntax::graph;
/// use lambda_term::{Index, TermStore};
///
/// // λx. x x: the variable, the application of the node before it to
/// // itself, and the abstraction of the node before it.
/// let mut store = TermStore::new();
/// let x = store.var(Index::ZERO);
/// let twice = store.app(x, x);
/// let term = store.abs(twice);
/// assert_eq!(graph::encode(&store, term), [3, 0, 2, 0, 1]);
/// ```
#[must_use]
pub fn encode(store: &TermStore, term: TermId) -> Vec<u8> {
    let (count, length) = measured(store, term);
    built(store, term, count, length)
}

/// The number of bytes [`encode`] produces, computed without encoding.
///
/// The length is exact and costs one visit to every distinct subterm.
#[must_use]
pub fn encoded_length(store: &TermStore, term: TermId) -> u64 {
    measured(store, term).1
}

/// Encodes a term if its encoding is no longer than `limit`.
///
/// ```
/// use lambda_syntax::graph::{self, ByteLimit, EncodingTooLong};
/// use lambda_term::{Index, TermStore};
///
/// let mut store = TermStore::new();
/// let variable = store.var(Index::ZERO);
/// let identity = store.abs(variable);
/// let limit = ByteLimit::bytes(3);
/// assert_eq!(graph::encode_within(&store, identity, limit), Ok(vec![2, 0, 1]));
///
/// let twice = store.app(identity, identity);
/// assert_eq!(
///     graph::encode_within(&store, twice, limit),
///     Err(EncodingTooLong { length: 5, limit })
/// );
/// ```
///
/// # Errors
///
/// Fails, without building anything, if the encoding would be longer than
/// the limit. The error states the length.
pub fn encode_within(
    store: &TermStore,
    term: TermId,
    limit: ByteLimit,
) -> Result<Vec<u8>, EncodingTooLong> {
    let (count, length) = measured(store, term);
    if length > limit.get() {
        return Err(EncodingTooLong { length, limit });
    }
    Ok(built(store, term, count, length))
}

/// The encoding of `term`, which has `count` nodes and `length` bytes.
fn built(store: &TermStore, term: TermId, count: u64, length: u64) -> Vec<u8> {
    // An encoding is no longer than ten bytes a node of a store in memory,
    // and fits the address space.
    let mut bytes = Vec::with_capacity(usize::try_from(length).unwrap_or(usize::MAX));
    let Ok(()) = emit(store, term, count, |piece| {
        bytes.extend_from_slice(piece);
        Ok::<(), Infallible>(())
    });
    debug_assert_eq!(bytes.len() as u64, length, "the encoding has the length that was measured");
    bytes
}

/// Writes the encoding of `term` to `writer`, without building it in
/// memory: the bytes [`encode`] gives.
///
/// The bytes are handed over in chunks of a few kilobytes, so the writer
/// need not be buffered. It is not flushed.
///
/// # Errors
///
/// Fails if the writer does. Part of the encoding may have been written by
/// then.
pub fn write(store: &TermStore, term: TermId, writer: impl io::Write) -> io::Result<()> {
    let (count, _) = measured(store, term);
    let mut buffered = Buffered::new(writer);
    emit(store, term, count, |piece| buffered.push(piece))?;
    buffered.finish()
}
