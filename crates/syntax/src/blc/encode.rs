//! Writing terms as binary lambda calculus.

use std::io;

use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{Node, TermId, TermStore, TermTable};

use super::bits::Bits;
use super::limit::{BitLimit, EncodingTooLong};
use super::sink::{BitSink, Characters, Packed};

/// Encodes a term.
///
/// Free variables are encoded like bound ones, by their index; such output is
/// only meaningful to a decoder that allows the same number of free variables.
///
/// The encoding has [`encoded_length`] bits: as large as the term written out
/// as a tree, which sharing can make exponentially larger than the stored
/// graph. [`encode_within`] encodes only up to a limit, and [`write()`] and
/// [`write_text`] encode without holding the bits in memory.
#[must_use]
pub fn encode(store: &TermStore, term: TermId) -> Bits {
    let mut bits = Bits::new();
    let Ok(()) = emit(store, term, &mut bits);
    bits
}

/// The number of bits [`encode`] produces, computed without encoding.
/// Saturates at `u64::MAX`.
///
/// The length is exact and costs one visit to every distinct subterm: a
/// subterm that occurs many times is measured once.
///
/// It is a plain number, where
/// [`named::printed_length`](crate::named::printed_length) takes a limit and
/// may answer with a lower bound, because the bits of a subterm are the same
/// wherever the subterm stands: the length of an encoding is a function of
/// the term as it is stored.
#[must_use]
pub fn encoded_length(store: &TermStore, term: TermId) -> u64 {
    let mut lengths: TermTable<u64> = TermTable::new();
    tabulate(store, term, &mut lengths, |_, folded| match folded {
        Folded::Var(index) => u64::from(index.get()) + 2,
        Folded::Abs(body) => body.saturating_add(2),
        Folded::App(function, argument) => function.saturating_add(argument).saturating_add(2),
    })
}

/// Encodes a term if its encoding is no longer than `limit`.
///
/// ```
/// use lambda_syntax::blc::{self, BitLimit, EncodingTooLong};
/// use lambda_term::{Index, TermStore};
///
/// let mut store = TermStore::new();
/// let variable = store.var(Index::ZERO);
/// let identity = store.abs(variable);
/// let limit = BitLimit::bits(4);
/// assert_eq!(blc::encode_within(&store, identity, limit).unwrap().to_text(), "0010");
///
/// let twice = store.app(identity, identity);
/// assert_eq!(
///     blc::encode_within(&store, twice, limit),
///     Err(EncodingTooLong { length: 10, limit })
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
    limit: BitLimit,
) -> Result<Bits, EncodingTooLong> {
    let length = encoded_length(store, term);
    if length > limit.get() {
        return Err(EncodingTooLong { length, limit });
    }
    // A length that does not fit the address space cannot be allocated, and
    // asking for it fails like any allocation that is too large.
    let mut bits = Bits::with_capacity(usize::try_from(length).unwrap_or(usize::MAX));
    let Ok(()) = emit(store, term, &mut bits);
    debug_assert_eq!(bits.len() as u64, length, "the encoding has the length that was measured");
    Ok(bits)
}

/// Writes the encoding of `term` to `writer` as bytes, without building it
/// in memory.
///
/// The bits are packed eight to a byte, the first in the most significant
/// position, and the last byte is padded with zero bits: the layout binary
/// lambda calculus uses for files, and the bytes
/// [`encode(store, term).as_bytes()`](Bits::as_bytes) holds.
///
/// The bytes are handed over in chunks of a few kilobytes, so the writer need
/// not be buffered. It is not flushed.
///
/// # Errors
///
/// Fails if the writer does. Part of the encoding may have been written by
/// then.
pub fn write(store: &TermStore, term: TermId, writer: impl io::Write) -> io::Result<()> {
    let mut packed = Packed::new(writer);
    emit(store, term, &mut packed)?;
    packed.finish()
}

/// Writes the encoding of `term` to `writer` as the characters `0` and `1`,
/// without building it in memory: the text
/// [`encode(store, term).to_text()`](Bits::to_text) holds.
///
/// The text is handed over in chunks of a few kilobytes, so the writer need
/// not be buffered. It is not flushed.
///
/// # Errors
///
/// Fails if the writer does. Part of the encoding may have been written by
/// then.
pub fn write_text(store: &TermStore, term: TermId, writer: impl io::Write) -> io::Result<()> {
    let mut characters = Characters::new(writer);
    emit(store, term, &mut characters)?;
    characters.finish()
}

/// Sends the bits of the encoding of `term` to `sink`, in order.
///
/// This is the one place that knows the encoding; [`encoded_length`] is its
/// count, and the tests hold the two together.
fn emit<S: BitSink>(store: &TermStore, term: TermId, sink: &mut S) -> Result<(), S::Error> {
    let mut pending = vec![term];
    while let Some(term) = pending.pop() {
        match store.node(term) {
            Node::Var(index) => {
                for _ in 0..=index.get() {
                    sink.bit(true)?;
                }
                sink.bit(false)?;
            }
            Node::Abs(body) => {
                sink.bit(false)?;
                sink.bit(false)?;
                pending.push(body);
            }
            Node::App(function, argument) => {
                sink.bit(false)?;
                sink.bit(true)?;
                pending.push(argument);
                pending.push(function);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use lambda_term::{Index, TermTree};

    use super::*;

    fn encode_tree(tree: &TermTree) -> String {
        let mut store = TermStore::new();
        let term = store.insert_tree(tree);
        let bits = encode(&store, term);
        assert_eq!(encoded_length(&store, term), bits.len() as u64);
        bits.to_text()
    }

    #[test]
    fn well_known_terms_have_their_published_encodings() {
        let identity = TermTree::abs(TermTree::var(0));
        assert_eq!(encode_tree(&identity), "0010");

        let k = TermTree::abs(TermTree::abs(TermTree::var(1)));
        assert_eq!(encode_tree(&k), "0000110");

        // S = λx y z. x z (y z)
        let s = TermTree::abs(TermTree::abs(TermTree::abs(TermTree::app(
            TermTree::app(TermTree::var(2), TermTree::var(0)),
            TermTree::app(TermTree::var(1), TermTree::var(0)),
        ))));
        assert_eq!(encode_tree(&s), "00000001011110100111010");
    }

    #[test]
    fn length_is_computed_without_writing_out_shared_subterms() {
        let mut store = TermStore::new();
        let mut term = store.var(Index::ZERO);
        for _ in 0..80 {
            term = store.app(term, term);
        }
        assert_eq!(encoded_length(&store, term), u64::MAX);
    }

    /// Every tree of exactly `nodes` nodes whose variables have an index
    /// below `binders + 2`: closed terms and terms with free variables.
    fn trees_of_size(nodes: usize, binders: u32) -> Vec<TermTree> {
        if nodes == 1 {
            return (0..binders + 2).map(TermTree::var).collect();
        }
        let mut found: Vec<TermTree> =
            trees_of_size(nodes - 1, binders + 1).into_iter().map(TermTree::abs).collect();
        for function_nodes in 1..nodes - 1 {
            let arguments = trees_of_size(nodes - 1 - function_nodes, binders);
            for function in trees_of_size(function_nodes, binders) {
                for argument in &arguments {
                    found.push(TermTree::app(function.clone(), argument.clone()));
                }
            }
        }
        found
    }

    /// The encoding as the definition gives it, on a tree.
    fn specified(tree: &TermTree) -> String {
        match tree {
            TermTree::Var(index) => format!("{}0", "1".repeat(index.get() as usize + 1)),
            TermTree::Abs(body) => format!("00{}", specified(body)),
            TermTree::App(function, argument) => {
                format!("01{}{}", specified(function), specified(argument))
            }
        }
    }

    fn written(write: impl FnOnce(&mut Vec<u8>) -> io::Result<()>) -> Vec<u8> {
        let mut bytes = Vec::new();
        write(&mut bytes).expect("writing to a vector cannot fail");
        bytes
    }

    #[test]
    fn every_small_term_is_encoded_as_defined_by_every_encoder() {
        let trees: Vec<TermTree> = (1..=8).flat_map(|nodes| trees_of_size(nodes, 0)).collect();
        assert!(trees.len() > 5_000, "only {} trees", trees.len());
        for tree in &trees {
            let mut store = TermStore::new();
            let term = store.insert_tree(tree);
            let expected = specified(tree);
            let length = expected.len() as u64;

            let bits = encode(&store, term);
            assert_eq!(bits.to_text(), expected);
            assert_eq!(encoded_length(&store, term), length);
            assert_eq!(written(|writer| write(&store, term, writer)), bits.as_bytes());
            assert_eq!(written(|writer| write_text(&store, term, writer)), expected.as_bytes());

            // The limit at exactly the length, and one bit below it.
            assert_eq!(encode_within(&store, term, BitLimit::bits(length)), Ok(bits));
            let limit = BitLimit::bits(length - 1);
            assert_eq!(encode_within(&store, term, limit), Err(EncodingTooLong { length, limit }));
        }
    }

    #[test]
    fn the_last_byte_is_padded_only_when_it_is_not_full() {
        // Lengths of every remainder modulo eight: a variable of index n is
        // n + 2 bits long.
        for index in 0..40 {
            let mut store = TermStore::new();
            let term = store.var(Index::new(index));
            let bytes = written(|writer| write(&store, term, writer));
            assert_eq!(bytes.len(), (index as usize + 2).div_ceil(8));
            assert_eq!(bytes, encode(&store, term).as_bytes());
        }
    }

    /// A variable applied to itself, the result applied to itself, and so
    /// on: `2^doublings` variables in `doublings + 1` nodes.
    fn doubled(store: &mut TermStore, doublings: u32) -> TermId {
        let variable = store.var(Index::ZERO);
        (0..doublings).fold(variable, |term, _| store.app(term, term))
    }

    #[test]
    fn an_encoding_larger_than_one_chunk_is_written_whole() {
        // 2¹⁶ variables of two bits and 2¹⁶ − 1 applications of two.
        let mut store = TermStore::new();
        let term = doubled(&mut store, 16);
        let bits = encode(&store, term);
        assert_eq!(bits.len(), 4 * (1 << 16) - 2);
        assert_eq!(written(|writer| write(&store, term, writer)), bits.as_bytes());
        assert_eq!(written(|writer| write_text(&store, term, writer)), bits.to_text().as_bytes());
    }

    #[test]
    fn an_encoding_far_too_long_to_build_is_refused_at_once() {
        let mut store = TermStore::new();
        let term = doubled(&mut store, 40);
        let length = 4 * (1 << 40) - 2;
        assert_eq!(encoded_length(&store, term), length);
        let limit = BitLimit::DEFAULT;
        assert_eq!(encode_within(&store, term, limit), Err(EncodingTooLong { length, limit }));

        // And one whose length does not fit 64 bits, under the largest
        // limit that is one.
        let term = doubled(&mut store, 80);
        let limit = BitLimit::bits(u64::MAX - 1);
        assert_eq!(
            encode_within(&store, term, limit),
            Err(EncodingTooLong { length: u64::MAX, limit })
        );
    }

    #[test]
    fn a_writer_that_fails_stops_the_writing() {
        struct Full;
        impl io::Write for Full {
            fn write(&mut self, _bytes: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::StorageFull, "no space"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut store = TermStore::new();
        // Smaller than one chunk of the writer, and larger than several.
        for doublings in [0, 3, 18] {
            let term = doubled(&mut store, doublings);
            assert_eq!(write(&store, term, Full).unwrap_err().kind(), io::ErrorKind::StorageFull);
            let error = write_text(&store, term, Full).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::StorageFull);
        }
    }
}
