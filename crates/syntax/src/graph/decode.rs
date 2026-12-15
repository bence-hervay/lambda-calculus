//! Reading terms from their graphs.

use std::fmt;

use lambda_term::{Depth, Index, Node, TermId, TermStore};

use super::encode::emit_measured;
use super::number::{self, NumberProblem};
use super::position::BytePosition;
use crate::error::UnboundIndex;

/// How an encoding is read.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DecodeOptions {
    /// The largest [free depth](TermStore::free_depth) the term may have:
    /// variables may reach this far past the binders above them. Zero
    /// accepts closed terms only.
    pub free_depth: Depth,
}

/// A problem in an encoding, and the byte at which it was found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DecodeError {
    /// What is wrong.
    pub kind: DecodeErrorKind,
    /// The byte at which the problem was found: the first of the number
    /// that is wrong, the first of the node of a variable that is unbound,
    /// the first that differs from the encoding of the term read, and the
    /// byte that is missing or left over.
    pub position: BytePosition,
}

/// The ways bytes can fail to be the encoding of a term.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DecodeErrorKind {
    /// The bytes end in the middle of a number or before the last node.
    UnexpectedEnd,
    /// A number is larger than 2⁶⁴ − 1.
    NumberTooLarge,
    /// The count of nodes is zero.
    NoNodes,
    /// A node refers to one before the first.
    ReferenceOutOfRange,
    /// A variable whose index would be larger than
    /// [`Index::MAX`](lambda_term::Index::MAX).
    IndexTooLarge,
    /// A variable whose index reaches past all the binders above it.
    UnboundIndex(UnboundIndex),
    /// The nodes make a term, but not in the one way the term is written:
    /// some node is listed twice, or out of its order, or a number takes
    /// more bytes than it needs.
    NotCanonical,
    /// A whole term was read, but bytes remain after it.
    TrailingBytes,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            DecodeErrorKind::UnexpectedEnd => formatter.write_str("the encoding is incomplete")?,
            DecodeErrorKind::NumberTooLarge => {
                formatter.write_str("a number is larger than 64 bits")?;
            }
            DecodeErrorKind::NoNodes => formatter.write_str("the encoding has no nodes")?,
            DecodeErrorKind::ReferenceOutOfRange => {
                formatter.write_str("a node refers to one before the first")?;
            }
            DecodeErrorKind::IndexTooLarge => formatter.write_str("index is too large")?,
            DecodeErrorKind::UnboundIndex(unbound) => unbound.fmt(formatter)?,
            DecodeErrorKind::NotCanonical => {
                formatter.write_str("the nodes are not written the one way the term is")?;
            }
            DecodeErrorKind::TrailingBytes => formatter.write_str("bytes remain after the term")?,
        }
        write!(formatter, " at byte {}", self.position)
    }
}

impl std::error::Error for DecodeError {}

/// Decodes a closed term that spans all of the bytes.
///
/// ```
/// use lambda_syntax::graph;
/// use lambda_term::TermStore;
///
/// let mut store = TermStore::new();
/// let identity = graph::decode(&[2, 0, 1], &mut store)?;
/// assert_eq!(graph::encode(&store, identity), [2, 0, 1]);
/// # Ok::<(), graph::DecodeError>(())
/// ```
///
/// # Errors
///
/// Fails if the bytes are not exactly the encoding of one closed term.
pub fn decode(bytes: &[u8], store: &mut TermStore) -> Result<TermId, DecodeError> {
    decode_with(bytes, store, DecodeOptions::default())
}

/// Decodes a term that spans all of the bytes, as `options` say.
///
/// # Errors
///
/// Fails if the bytes are not exactly the encoding of one term, and if a
/// variable reaches further past its binders than the options allow.
pub fn decode_with(
    bytes: &[u8],
    store: &mut TermStore,
    options: DecodeOptions,
) -> Result<TermId, DecodeError> {
    let (term, end) = decode_prefix_with(bytes, store, options)?;
    if end == BytePosition::at(bytes.len()) {
        Ok(term)
    } else {
        Err(DecodeError { kind: DecodeErrorKind::TrailingBytes, position: end })
    }
}

/// Decodes the closed term at the start of the bytes and returns it
/// together with the position at which its encoding ends. Whatever
/// follows is left to the caller.
///
/// # Errors
///
/// Fails if the bytes do not start with the encoding of a closed term.
pub fn decode_prefix(
    bytes: &[u8],
    store: &mut TermStore,
) -> Result<(TermId, BytePosition), DecodeError> {
    decode_prefix_with(bytes, store, DecodeOptions::default())
}

/// Decodes the term at the start of the bytes as `options` say, and
/// returns it together with the position at which its encoding ends.
///
/// A node is made in the store for every node read, and every node takes
/// a byte at least, so the store grows by no more nodes than there are
/// bytes, whatever the count at the start says.
///
/// # Errors
///
/// Fails if the bytes do not start with the encoding of a term, and if a
/// variable reaches further past its binders than the options allow.
pub fn decode_prefix_with(
    bytes: &[u8],
    store: &mut TermStore,
    options: DecodeOptions,
) -> Result<(TermId, BytePosition), DecodeError> {
    let mut reader = Reader { bytes, at: 0 };
    let count = reader.number()?;
    if count == 0 {
        return Err(reader.error(DecodeErrorKind::NoNodes, 0));
    }
    let room = bytes.len() - reader.at;
    let mut nodes: Vec<TermId> =
        Vec::with_capacity(usize::try_from(count).map_or(room, |count| count.min(room)));
    for _ in 0..count {
        let start = reader.at;
        let term = match reader.node(nodes.len())? {
            Listed::Var(index) => store.var(index),
            Listed::Abs(body) => store.abs(nodes[body]),
            Listed::App(function, argument) => store.app(nodes[function], nodes[argument]),
        };
        debug_assert!(reader.at > start, "every node takes a byte at least");
        nodes.push(term);
    }
    let term = *nodes.last().expect("one node at least");
    let end = reader.at;
    if store.free_depth(term) > options.free_depth {
        return Err(unbound(bytes, store, &nodes, term, options.free_depth));
    }
    canonical(bytes, end, store, term)?;
    Ok((term, BytePosition::at(end)))
}

/// A node as it is read: its kind and the places of the nodes it refers
/// to.
enum Listed {
    Var(Index),
    Abs(usize),
    App(usize, usize),
}

/// The bytes of an encoding, read from the start.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    /// The error of `kind` at `offset`.
    const fn error(&self, kind: DecodeErrorKind, offset: usize) -> DecodeError {
        DecodeError { kind, position: BytePosition::at(offset) }
    }

    /// The next number.
    fn number(&mut self) -> Result<u64, DecodeError> {
        match number::read(self.bytes, self.at) {
            Ok((number, after)) => {
                self.at = after;
                Ok(number)
            }
            Err(NumberProblem::End) => {
                Err(self.error(DecodeErrorKind::UnexpectedEnd, self.bytes.len()))
            }
            Err(NumberProblem::TooLarge) => {
                Err(self.error(DecodeErrorKind::NumberTooLarge, self.at))
            }
        }
    }

    /// The place of the node `back` places before the node at `place`,
    /// which the number at `offset` gives.
    fn before(&self, place: usize, back: u64, offset: usize) -> Result<usize, DecodeError> {
        usize::try_from(back)
            .ok()
            .and_then(|back| place.checked_sub(back)?.checked_sub(1))
            .ok_or(self.error(DecodeErrorKind::ReferenceOutOfRange, offset))
    }

    /// The next node, the one at `place`.
    fn node(&mut self, place: usize) -> Result<Listed, DecodeError> {
        let start = self.at;
        let head = self.number()?;
        let rest = head / 3;
        match head % 3 {
            0 => {
                let index = u32::try_from(rest).ok().and_then(Index::try_new);
                index.map(Listed::Var).ok_or(self.error(DecodeErrorKind::IndexTooLarge, start))
            }
            1 => Ok(Listed::Abs(self.before(place, rest, start)?)),
            _ => {
                let function = self.before(place, rest, start)?;
                let offset = self.at;
                let back = self.number()?;
                Ok(Listed::App(function, self.before(place, back, offset)?))
            }
        }
    }
}

/// The error of the variable of `term` that reaches furthest past the
/// binders above it, `allowed` free ones among them: a variable whose
/// index is unbound, at the first node the bytes list it as.
fn unbound(
    bytes: &[u8],
    store: &TermStore,
    nodes: &[TermId],
    term: TermId,
    allowed: Depth,
) -> DecodeError {
    // Down from the term, every subterm reaches past the binders above it.
    let (mut subterm, mut binders) = (term, allowed.get());
    let index = loop {
        match store.node(subterm) {
            Node::Var(index) => break index,
            Node::Abs(body) => {
                binders += 1;
                subterm = body;
            }
            Node::App(function, argument) => {
                let reaches = store.free_depth(function).get() > binders;
                subterm = if reaches { function } else { argument };
            }
        }
    };
    let place = nodes.iter().position(|&node| node == subterm).expect("a node of the term");
    let mut reader = Reader { bytes, at: 0 };
    reader.number().expect("read before");
    for listed in 0..place {
        reader.node(listed).expect("read before");
    }
    let unbound = UnboundIndex { index, binders: Depth::new(binders) };
    reader.error(DecodeErrorKind::UnboundIndex(unbound), reader.at)
}

/// Whether the first `end` bytes are the encoding of `term`, and if not,
/// the first byte at which they differ.
fn canonical(bytes: &[u8], end: usize, store: &TermStore, term: TermId) -> Result<(), DecodeError> {
    let read = &bytes[..end];
    let mut offset = 0;
    let differs = |at: usize| DecodeError {
        kind: DecodeErrorKind::NotCanonical,
        position: BytePosition::at(at),
    };
    emit_measured(store, term, |piece| {
        let here = &read[offset.min(end)..];
        if let Some(first) = piece.iter().zip(here).position(|(written, read)| written != read) {
            return Err(differs(offset + first));
        }
        if piece.len() > here.len() {
            return Err(differs(end));
        }
        offset += piece.len();
        Ok(())
    })?;
    if offset == end { Ok(()) } else { Err(differs(offset)) }
}
