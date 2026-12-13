//! Reading the bytes of a stream out of a normal form.

use lambda_term::{Index, Node, TermId, TermStore};

use super::error::{StreamError, StreamErrorKind, StreamPosition};
use crate::TextLimit;
use crate::named;

/// The longest text of a term an error shows; a longer term is shown as a
/// note of its size.
const SHOWN: TextLimit = TextLimit::bytes(80);

/// What a term of a stream is at the top.
enum Cell {
    /// `λz. z head tail`, both closed.
    Pair(TermId, TermId),
    /// `λx y. y`: the end, or the bit 1.
    Nil,
    /// `λx y. x`: the bit 0.
    Zero,
    /// Anything else.
    Other,
}

/// What `term` is at the top.
fn cell(store: &TermStore, term: TermId) -> Cell {
    let Node::Abs(body) = store.node(term) else {
        return Cell::Other;
    };
    match store.node(body) {
        Node::App(function, tail) => match store.node(function) {
            Node::App(selector, head)
                if store.node(selector) == Node::Var(Index::ZERO)
                    && store.is_closed(head)
                    && store.is_closed(tail) =>
            {
                Cell::Pair(head, tail)
            }
            Node::Var(_) | Node::Abs(_) | Node::App(..) => Cell::Other,
        },
        Node::Abs(inner) => match store.node(inner) {
            Node::Var(index) if index == Index::ZERO => Cell::Nil,
            Node::Var(index) if index == Index::new(1) => Cell::Zero,
            Node::Var(_) | Node::Abs(_) | Node::App(..) => Cell::Other,
        },
        Node::Var(_) => Cell::Other,
    }
}

/// The bytes of the stream `term`, a normal form: every byte a list of
/// eight bits, the most significant first.
///
/// # Errors
///
/// Fails at the first place where `term` is not a stream: a part that is
/// neither a pair nor the end, an element of a byte that is no bit, and a
/// byte of other than eight bits. A term that is not in normal form is no
/// stream where its redexes are.
pub fn decode(store: &TermStore, term: TermId) -> Result<Vec<u8>, StreamError> {
    let mut bytes = Vec::new();
    let mut rest = term;
    loop {
        let byte = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let error = |kind, bit, found| StreamError {
            kind,
            position: StreamPosition { byte, bit },
            found: named::bounded(store, found, SHOWN).to_string(),
        };
        match cell(store, rest) {
            Cell::Nil => return Ok(bytes),
            Cell::Pair(head, tail) => {
                bytes.push(
                    byte_value(store, head)
                        .map_err(|(kind, bit, found)| error(kind, Some(bit), found))?,
                );
                rest = tail;
            }
            Cell::Zero | Cell::Other => return Err(error(StreamErrorKind::NotAList, None, rest)),
        }
    }
}

/// The value of the byte `term` alone, the list of its eight bits, the
/// most significant first.
///
/// # Errors
///
/// Fails, as at byte 0 of a stream, if `term` is no byte: a part of it is
/// neither a pair nor the end, an element is no bit, or it has other than
/// eight bits.
pub fn decode_byte(store: &TermStore, term: TermId) -> Result<u8, StreamError> {
    byte_value(store, term).map_err(|(kind, bit, found)| StreamError {
        kind,
        position: StreamPosition { byte: 0, bit: Some(bit) },
        found: named::bounded(store, found, SHOWN).to_string(),
    })
}

/// The value of the byte `term`, or what is wrong with it, at which bit,
/// and the term found there.
fn byte_value(store: &TermStore, term: TermId) -> Result<u8, (StreamErrorKind, u8, TermId)> {
    let mut value = 0_u8;
    let mut rest = term;
    for bit in 0..8 {
        let Cell::Pair(head, tail) = cell(store, rest) else {
            return Err(match cell(store, rest) {
                Cell::Nil => (StreamErrorKind::ShortByte, bit, rest),
                Cell::Zero | Cell::Other | Cell::Pair(..) => (StreamErrorKind::NotAList, bit, rest),
            });
        };
        let one = match cell(store, head) {
            Cell::Zero => false,
            Cell::Nil => true,
            Cell::Pair(..) | Cell::Other => return Err((StreamErrorKind::NotABit, bit, head)),
        };
        value = (value << 1) | u8::from(one);
        rest = tail;
    }
    match cell(store, rest) {
        Cell::Nil => Ok(value),
        Cell::Pair(..) => Err((StreamErrorKind::LongByte, 8, rest)),
        Cell::Zero | Cell::Other => Err((StreamErrorKind::NotAList, 8, rest)),
    }
}
