use lambda_term::{TermId, TermStore};

use super::*;
use crate::named;

/// The term of a text in the named notation.
fn term(text: &str, store: &mut TermStore) -> TermId {
    named::parse(text, store).unwrap()
}

#[test]
fn bits_and_pairs_are_those_of_binary_lambda_calculus() {
    let mut store = TermStore::new();
    let zero = term("λx y. x", &mut store);
    let one = term("λx y. y", &mut store);
    assert_eq!(bit(false, &mut store), zero);
    assert_eq!(bit(true, &mut store), one);
    assert_eq!(nil(&mut store), one);
    let pair_term = pair(zero, one, &mut store);
    assert_eq!(pair_term, term("λz. z (λx y. x) (λx y. y)", &mut store));
}

#[test]
fn a_byte_is_its_bits_most_significant_first() {
    let mut store = TermStore::new();
    // "A" is 01000001.
    let expected = term(
        "λs. s (λz. z (λx y. x) (λz. z (λx y. y) (λz. z (λx y. x) (λz. z (λx y. x) \
         (λz. z (λx y. x) (λz. z (λx y. x) (λz. z (λx y. x) (λz. z (λx y. y) \
         (λx y. y))))))))) (λx y. y)",
        &mut store,
    );
    assert_eq!(encode(b"A", &mut store), expected);
    let byte = encode_byte(b'A', &mut store);
    assert_eq!(pair(byte, nil(&mut store), &mut store), expected);
    assert_eq!(decode_byte(&store, byte), Ok(b'A'));
    assert_eq!(encode(b"", &mut store), nil(&mut store));
}

#[test]
fn every_byte_string_comes_back_from_its_stream() {
    let mut store = TermStore::new();
    let every_byte: Vec<u8> = (0..=u8::MAX).collect();
    for bytes in [&b""[..], b"\0", b"\xFF", b"Once upon a time", &every_byte, b"aaaa"] {
        let stream = encode(bytes, &mut store);
        assert!(store.is_closed(stream) && store.is_normal(stream));
        assert_eq!(decode(&store, stream).as_deref(), Ok(bytes));
    }
}

#[test]
fn a_long_stream_is_decoded_without_recursion() {
    let mut store = TermStore::new();
    let bytes = vec![0x5A; 1_000_000];
    let stream = encode(&bytes, &mut store);
    assert_eq!(decode(&store, stream), Ok(bytes));
}

/// The error of decoding the stream written in the named notation.
fn error_of(text: &str) -> StreamError {
    let mut store = TermStore::new();
    let stream = term(text, &mut store);
    decode(&store, stream).unwrap_err()
}

/// A list of `elements` ending in `end`, in the named notation.
fn list_text(elements: &[&str], end: &str) -> String {
    let mut text = end.to_owned();
    for element in elements.iter().rev() {
        text = format!("(λz. z {element} {text})");
    }
    text
}

/// A byte of the given bits, in the named notation.
fn byte_text(bits: &[&str]) -> String {
    list_text(bits, ONE)
}

const ZERO: &str = "(λx y. x)";
const ONE: &str = "(λx y. y)";

#[test]
fn a_stream_that_is_no_list_says_after_how_many_bytes() {
    let error = error_of("λx. x");
    assert_eq!(error.kind, StreamErrorKind::NotAList);
    assert_eq!(error.position, StreamPosition { byte: 0, bit: None });
    assert_eq!(
        error.to_string(),
        "the stream after 0 bytes is λa. a, which is neither a pair λz. z byte rest nor the end \
         λx y. y"
    );
    let byte = byte_text(&[ZERO; 8]);
    let error = error_of(&format!("λz. z {byte} (λz. z {byte} (λx y. x))"));
    assert_eq!(
        (error.kind, error.position),
        (StreamErrorKind::NotAList, StreamPosition { byte: 2, bit: None })
    );
    assert_eq!(error.found, "λa b. a");
}

#[test]
fn a_pair_whose_parts_use_its_binder_is_no_pair() {
    let byte = byte_text(&[ZERO; 8]);
    let error = error_of(&format!("λz. z {byte} z"));
    assert_eq!(
        (error.kind, error.position),
        (StreamErrorKind::NotAList, StreamPosition { byte: 0, bit: None })
    );
    let error = error_of(&format!("λz. z (λw. z) {ONE}"));
    assert_eq!(error.kind, StreamErrorKind::NotAList);
}

#[test]
fn an_element_of_a_byte_that_is_no_bit_says_which_bit() {
    let mut bits = [ONE; 8];
    bits[5] = "(λx. x)";
    let good = byte_text(&[ONE; 8]);
    let error = error_of(&format!("λz. z {good} (λz. z {} {ONE})", byte_text(&bits)));
    assert_eq!(error.kind, StreamErrorKind::NotABit);
    assert_eq!(error.position, StreamPosition { byte: 1, bit: Some(5) });
    assert_eq!(
        error.to_string(),
        "bit 5 of byte 1 of the stream is λa. a, which is neither 0, λx y. x, nor 1, λx y. y"
    );
    // A redex is no bit either: a decoder reads normal forms.
    bits[5] = "((λx. x) (λx y. x))";
    let error = error_of(&format!("λz. z {} {ONE}", byte_text(&bits)));
    assert_eq!((error.kind, error.position.bit), (StreamErrorKind::NotABit, Some(5)));
}

#[test]
fn a_byte_of_other_than_eight_bits_says_where_it_ends() {
    let short = byte_text(&[ZERO; 7]);
    let error = error_of(&format!("λz. z {short} {ONE}"));
    assert_eq!(error.kind, StreamErrorKind::ShortByte);
    assert_eq!(error.position, StreamPosition { byte: 0, bit: Some(7) });
    assert_eq!(error.to_string(), "byte 0 of the stream ends after 7 bits, short of eight");
    let error = error_of(&format!("λz. z {ONE} {ONE}"));
    assert_eq!((error.kind, error.position.bit), (StreamErrorKind::ShortByte, Some(0)));
    let long = byte_text(&[ONE; 9]);
    let error = error_of(&format!("λz. z {long} {ONE}"));
    assert_eq!(error.kind, StreamErrorKind::LongByte);
    assert_eq!(error.position, StreamPosition { byte: 0, bit: Some(8) });
    assert!(error.to_string().starts_with("byte 0 of the stream goes on after its eighth bit"));
}

#[test]
fn a_byte_that_is_no_list_says_after_how_many_bits() {
    let error = error_of(&format!("λz. z (λz. z {ZERO} (λz. z {ONE} {ZERO})) {ONE}"));
    assert_eq!(error.kind, StreamErrorKind::NotAList);
    assert_eq!(error.position, StreamPosition { byte: 0, bit: Some(2) });
    assert_eq!(
        error.to_string(),
        "byte 0 of the stream after 2 bits is λa b. a, which is neither a pair λz. z bit rest \
         nor the end λx y. y"
    );
    // Eight bits ending in the bit 0 instead of the end.
    let error = error_of(&format!("λz. z {} {ONE}", list_text(&[ONE; 8], ZERO)));
    assert_eq!((error.kind, error.position.bit), (StreamErrorKind::NotAList, Some(8)));
}

#[test]
fn a_byte_alone_is_refused_as_the_first_byte_of_a_stream() {
    let mut store = TermStore::new();
    let short = term(&byte_text(&[ONE; 3]), &mut store);
    let error = decode_byte(&store, short).unwrap_err();
    assert_eq!(error.kind, StreamErrorKind::ShortByte);
    assert_eq!(error.position, StreamPosition { byte: 0, bit: Some(3) });
    for value in 0..=u8::MAX {
        let byte = encode_byte(value, &mut store);
        assert_eq!(decode_byte(&store, byte), Ok(value));
    }
}

#[test]
fn a_large_term_is_shown_by_its_size() {
    let mut store = TermStore::new();
    let stream = encode(&[7; 64], &mut store);
    let applied = store.app(stream, stream);
    let error = decode(&store, applied).unwrap_err();
    assert!(error.found.starts_with("a term of"), "{}", error.found);
}
