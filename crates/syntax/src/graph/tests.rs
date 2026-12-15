//! The graph format: what it writes, what it reads, and what it refuses.

use std::io;

use lambda_term::testing::{
    abs, app, church_numeral, closed_trees, doubled, doubled_term, small_trees, tower, trees, var,
    with_small_stack,
};
use lambda_term::{Depth, Digester, Index, TermId, TermStore, TermTree};
use proptest::prelude::*;

use super::*;
use crate::error::UnboundIndex;

/// The encoding of `tree`, checked against its length and what is
/// written to a writer.
fn encoded(tree: &TermTree) -> Vec<u8> {
    let mut store = TermStore::new();
    let term = store.insert_tree(tree);
    encoded_term(&store, term)
}

/// The encoding of `term`, checked against its length, what is written
/// to a writer and the limit at that length.
fn encoded_term(store: &TermStore, term: TermId) -> Vec<u8> {
    let bytes = encode(store, term);
    let length = bytes.len() as u64;
    assert_eq!(encoded_length(store, term), length);
    let mut written = Vec::new();
    write(store, term, &mut written).expect("a vector takes every byte");
    assert_eq!(written, bytes);
    assert_eq!(encode_within(store, term, ByteLimit::bytes(length)).as_ref(), Ok(&bytes));
    let short = ByteLimit::bytes(length - 1);
    assert_eq!(encode_within(store, term, short), Err(EncodingTooLong { length, limit: short }));
    bytes
}

/// The term `bytes` decode to, as a tree, or the error, with `free`
/// variables allowed.
fn decoded(bytes: &[u8], free: u32) -> Result<TermTree, DecodeError> {
    let mut store = TermStore::new();
    let options = DecodeOptions { free_depth: Depth::new(free) };
    decode_with(bytes, &mut store, options).map(|term| store.extract_tree(term))
}

/// The error of `kind` at `byte`.
fn error(kind: DecodeErrorKind, byte: u64) -> DecodeError {
    DecodeError { kind, position: BytePosition::new(byte) }
}

#[test]
fn small_terms_have_the_encodings_the_format_describes() {
    // A variable is three times its index, and the term is the last node.
    assert_eq!(encoded(&var(0)), [1, 0]);
    assert_eq!(encoded(&var(5)), [1, 15]);
    assert_eq!(encoded(&abs(var(0))), [2, 0, 1]);
    // K = λx y. x
    assert_eq!(encoded(&abs(abs(var(1)))), [3, 3, 1, 1]);
    // S = λx y z. x z (y z): z is listed once, before the first
    // application that needs it, and y z refers back past it.
    let s = abs(abs(abs(app(app(var(2), var(0)), app(var(1), var(0))))));
    assert_eq!(encoded(&s), [9, 6, 0, 5, 0, 3, 2, 2, 8, 0, 1, 1, 1]);
    // λx. x x: the application refers to the variable twice.
    assert_eq!(encoded(&abs(app(var(0), var(0)))), [3, 0, 2, 0, 1]);
}

#[test]
fn a_large_index_and_a_far_reference_take_more_bytes() {
    // 3 · 43 = 129 takes two bytes.
    assert_eq!(encoded(&var(43)), [1, 0x81, 0x01]);
    let mut store = TermStore::new();
    let largest = store.var(Index::MAX);
    let bytes = encoded_term(&store, largest);
    assert_eq!(bytes.len(), 1 + 5);
    let options = DecodeOptions { free_depth: Depth::MAX };
    assert_eq!(decode_with(&bytes, &mut store, options), Ok(largest));
    // A tower of 200 binders: the variable is listed first, and the
    // abstraction around it refers one node back however tall it is.
    let tower = tower(&mut store, 200);
    let bytes = encoded_term(&store, tower);
    assert_eq!(bytes[..4], [0xc9, 0x01, 0xd5, 0x04]);
    assert!(bytes[4..].iter().all(|&byte| byte == 1));
}

#[test]
fn a_shared_graph_is_written_once_a_node_and_read_back_as_the_same_graph() {
    let mut store = TermStore::new();
    // 2^80 occurrences of the variable in a graph of 82 nodes.
    let term = doubled(&mut store, 80);
    let bytes = encoded_term(&store, term);
    assert_eq!(bytes.len(), 1 + 1 + 80 * 2 + 1);
    assert_eq!(decode(&bytes, &mut store), Ok(term));
    // In another store, which holds other terms already, it is the same
    // term and encodes to the same bytes.
    let mut other = TermStore::new();
    church_numeral(&mut other, 30);
    let read = decode(&bytes, &mut other).expect("decodes");
    let mut digester = Digester::new();
    assert_eq!(digester.digest(&other, read), digester.digest(&store, term));
    assert_eq!(encode(&other, read), bytes);
    // Of the 82 nodes, the variable was there: the numeral's 34 and 81.
    assert_eq!(other.len(), TermStore::new().len() + 34 + 81);
}

#[test]
fn an_encoding_followed_by_other_bytes_is_read_as_a_prefix() {
    let mut store = TermStore::new();
    let identity = decode(&[2, 0, 1], &mut store).expect("decodes");
    let bytes = [2, 0, 1, 9, 9];
    assert_eq!(decode_prefix(&bytes, &mut store), Ok((identity, BytePosition::new(3))));
    assert_eq!(decode(&bytes, &mut store), Err(error(DecodeErrorKind::TrailingBytes, 3)));
}

#[test]
fn bytes_that_end_too_soon_are_incomplete_where_they_end() {
    let incomplete = |bytes: &[u8]| error(DecodeErrorKind::UnexpectedEnd, bytes.len() as u64);
    for bytes in [&[][..], &[0x80], &[2], &[2, 0], &[2, 0, 0x81], &[3, 0, 2], &[3, 0, 2, 0]] {
        assert_eq!(decoded(bytes, 0), Err(incomplete(bytes)), "{bytes:?}");
    }
    // A count far larger than the bytes allocates no more than they hold.
    let mut huge = vec![0xff; 9];
    huge.extend([0x01, 0x00]);
    assert_eq!(decoded(&huge, 1), Err(incomplete(&huge)));
}

#[test]
fn a_count_of_no_nodes_and_a_number_past_64_bits_are_refused() {
    assert_eq!(decoded(&[0], 0), Err(error(DecodeErrorKind::NoNodes, 0)));
    assert_eq!(decoded(&[0x80, 0x00], 0), Err(error(DecodeErrorKind::NoNodes, 0)));
    let mut past = vec![0x80; 9];
    past.push(0x02);
    assert_eq!(decoded(&past, 0), Err(error(DecodeErrorKind::NumberTooLarge, 0)));
    let mut node = vec![1];
    node.extend(&past);
    assert_eq!(decoded(&node, 0), Err(error(DecodeErrorKind::NumberTooLarge, 1)));
}

#[test]
fn a_reference_before_the_first_node_is_refused_where_its_number_is() {
    let out = |byte| Err(error(DecodeErrorKind::ReferenceOutOfRange, byte));
    // The first node cannot refer to anything.
    assert_eq!(decoded(&[1, 1], 0), out(1));
    assert_eq!(decoded(&[1, 2, 0], 0), out(1));
    // The second, one node back and no further: its function is fine, and
    // its argument two back is not.
    assert_eq!(decoded(&[2, 0, 2, 1], 1), out(3));
    assert_eq!(decoded(&[2, 0, 5, 0], 1), out(2));
    // As far back as a number goes.
    let mut far = vec![2, 0, 0xfe];
    far.extend([0xff; 8]);
    far.push(0x01);
    assert_eq!(decoded(&far, 1), out(2));
}

#[test]
fn an_index_past_the_largest_is_too_large_and_one_past_its_binders_is_unbound() {
    // 3 · (Index::MAX + 1), and three times a number past 32 bits.
    for index in [u64::from(Index::MAX.get()) + 1, 1 << 40] {
        let mut bytes = vec![1];
        let mut buffer = [0; super::number::MOST_BYTES];
        bytes.extend(super::number::written(3 * index, &mut buffer));
        assert_eq!(decoded(&bytes, 0), Err(error(DecodeErrorKind::IndexTooLarge, 1)));
    }
    let unbound = |index, binders, byte| {
        let unbound = UnboundIndex { index: Index::new(index), binders: Depth::new(binders) };
        Err(error(DecodeErrorKind::UnboundIndex(unbound), byte))
    };
    // A free variable is unbound unless it is allowed.
    assert_eq!(decoded(&[1, 3], 0), unbound(1, 0, 1));
    assert_eq!(decoded(&[1, 3], 1), unbound(1, 1, 1));
    assert_eq!(decoded(&[1, 3], 2), Ok(var(1)));
    // λ. 0 (λ. 2): the variable under two binders reaches past them, and
    // is found where it is listed, after the one that is bound.
    let bytes = [5, 0, 6, 1, 8, 0, 1];
    assert_eq!(decoded(&bytes, 0), unbound(2, 2, 2));
    assert!(decoded(&bytes, 1).is_ok());
}

#[test]
fn nodes_that_make_the_term_but_not_its_one_encoding_are_refused_where_they_differ() {
    let differs = |byte| Err(error(DecodeErrorKind::NotCanonical, byte));
    // The count written in two bytes.
    assert_eq!(decoded(&[0x82, 0x00, 0, 1], 0), differs(0));
    // A head written in two bytes.
    assert_eq!(decoded(&[2, 0, 0x81, 0x00], 0), differs(2));
    // The variable of x x listed twice.
    assert_eq!(decoded(&[3, 0, 0, 5, 0], 1), differs(0));
    // λλ. 1 0 with its argument before its function.
    assert_eq!(encoded(&abs(abs(app(var(1), var(0))))), [5, 3, 0, 5, 0, 1, 1]);
    assert_eq!(decoded(&[5, 0, 3, 2, 1, 1, 1], 0), differs(1));
    // A node the term does not reach.
    assert_eq!(decoded(&[3, 3, 0, 1], 0), differs(0));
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
    // More than a chunk of bytes, so that the writer is called before the
    // end.
    let term = church_numeral(&mut store, 10_000);
    let written = write(&store, term, Full);
    assert_eq!(written.map_err(|error| error.kind()), Err(io::ErrorKind::StorageFull));
}

#[test]
fn terms_a_million_nodes_deep_are_written_and_read_on_a_small_stack() {
    with_small_stack(|| {
        let mut store = TermStore::new();
        for term in [church_numeral(&mut store, 1_000_000), tower(&mut store, 1_000_000)] {
            let bytes = encode(&store, term);
            assert_eq!(decode(&bytes, &mut store), Ok(term));
        }
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let deep = (0..1_000_000).fold(variable, |inner, _| store.app(variable, inner));
        let term = store.abs(deep);
        assert_eq!(decode(&encode(&store, term), &mut store), Ok(term));
    });
}

#[test]
fn every_small_term_reads_back_from_its_encoding() {
    let mut store = TermStore::new();
    for tree in small_trees(6, 2) {
        let term = store.insert_tree(&tree);
        let bytes = encoded_term(&store, term);
        let options = DecodeOptions { free_depth: Depth::new(2) };
        assert_eq!(decode_with(&bytes, &mut store, options), Ok(term), "{tree:?}");
    }
}

/// Error messages say what is wrong and at which byte.
#[test]
fn an_error_says_what_is_wrong_and_at_which_byte() {
    let messages = [
        (DecodeErrorKind::UnexpectedEnd, "the encoding is incomplete at byte 4"),
        (DecodeErrorKind::NumberTooLarge, "a number is larger than 64 bits at byte 4"),
        (DecodeErrorKind::NoNodes, "the encoding has no nodes at byte 4"),
        (DecodeErrorKind::ReferenceOutOfRange, "a node refers to one before the first at byte 4"),
        (DecodeErrorKind::IndexTooLarge, "index is too large at byte 4"),
        (
            DecodeErrorKind::NotCanonical,
            "the nodes are not written the one way the term is at byte 4",
        ),
        (DecodeErrorKind::TrailingBytes, "bytes remain after the term at byte 4"),
    ];
    for (kind, message) in messages {
        assert_eq!(error(kind, 4).to_string(), message);
    }
    let unbound = UnboundIndex { index: Index::new(1), binders: Depth::ZERO };
    let message = error(DecodeErrorKind::UnboundIndex(unbound), 4).to_string();
    assert!(message.starts_with(&unbound.to_string()) && message.ends_with(" at byte 4"));
}

/// A store of terms built from one another at random, with much sharing.
fn shared_graph(choices: &[(u8, u8, u8)]) -> (TermStore, TermId) {
    let mut store = TermStore::new();
    let mut built = vec![store.var(Index::ZERO)];
    for &(kind, first, second) in choices {
        let pick = |choice: u8| built[usize::from(choice) % built.len()];
        let made = match kind % 3 {
            0 => store.var(Index::new(u32::from(first % 4))),
            1 => store.abs(pick(first)),
            _ => store.app(pick(first), pick(second)),
        };
        built.push(made);
    }
    let last = *built.last().expect("one term at least");
    let term = doubled_term(&mut store, last, 3);
    (store, term)
}

proptest! {
    #[test]
    fn a_closed_term_reads_back_from_its_encoding(tree in closed_trees(160)) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let bytes = encoded_term(&store, term);
        prop_assert_eq!(decode(&bytes, &mut store), Ok(term));
        let mut other = TermStore::new();
        let read = decode(&bytes, &mut other).expect("decodes");
        prop_assert_eq!(other.extract_tree(read), tree);
    }

    #[test]
    fn an_open_term_reads_back_with_its_free_variables_allowed(tree in trees(160, 3)) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let bytes = encoded_term(&store, term);
        let free_depth = store.free_depth(term);
        prop_assert_eq!(decode_with(&bytes, &mut store, DecodeOptions { free_depth }), Ok(term));
        if let Some(fewer) = free_depth.get().checked_sub(1) {
            let options = DecodeOptions { free_depth: Depth::new(fewer) };
            let refused = decode_with(&bytes, &mut store, options);
            let unbound = matches!(
                refused,
                Err(DecodeError { kind: DecodeErrorKind::UnboundIndex(_), .. })
            );
            prop_assert!(unbound, "{:?}", refused);
        }
    }

    #[test]
    fn a_shared_graph_reads_back_as_itself(
        choices in proptest::collection::vec(any::<(u8, u8, u8)>(), 0..60),
    ) {
        let (store, term) = shared_graph(&choices);
        let bytes = encoded_term(&store, term);
        let mut other = TermStore::new();
        let free_depth = store.free_depth(term);
        let read = decode_with(&bytes, &mut other, DecodeOptions { free_depth }).expect("decodes");
        let mut digester = Digester::new();
        prop_assert_eq!(digester.digest(&other, read), digester.digest(&store, term));
        prop_assert_eq!(encode(&other, read), bytes);
        // Nodes of the term and no others were made.
        let fresh = TermStore::new().len();
        prop_assert!(other.len() - fresh <= store.len() - fresh);
    }

    #[test]
    fn whatever_decodes_encodes_back_to_the_bytes_it_came_from(
        bytes in proptest::collection::vec(any::<u8>(), 0..40),
        free in 0..4_u32,
    ) {
        let mut store = TermStore::new();
        let options = DecodeOptions { free_depth: Depth::new(free) };
        if let Ok((term, end)) = decode_prefix_with(&bytes, &mut store, options) {
            let end = usize::try_from(end.get()).expect("within the bytes");
            prop_assert_eq!(encode(&store, term), &bytes[..end]);
        }
    }

    #[test]
    fn the_bytes_of_an_encoding_cut_or_changed_are_refused_or_another_term(
        tree in closed_trees(80),
        cut in any::<prop::sample::Index>(),
        changed in any::<(prop::sample::Index, u8)>(),
    ) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let bytes = encode(&store, term);
        let short = &bytes[..cut.index(bytes.len())];
        let refused = decode(short, &mut store);
        prop_assert!(
            matches!(refused, Err(DecodeError { kind: DecodeErrorKind::UnexpectedEnd, .. })),
            "{:?}", refused
        );
        let mut other = bytes.clone();
        let (at, byte) = changed;
        let at = at.index(other.len());
        other[at] = byte;
        if let Ok(read) = decode(&other, &mut store) {
            prop_assert_eq!(read == term, other == bytes);
        }
    }
}
