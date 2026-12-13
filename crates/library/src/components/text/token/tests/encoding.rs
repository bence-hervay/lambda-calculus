//! Bytes and tokens as binary numerals, and texts as lists of bytes.

use lambda_term::{Index, TermStore};

use super::super::TokenId;
use crate::encoding::{DecodeError, Encoding, Found};
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Byte, List, TermType, Text, Token};

#[test]
fn a_byte_and_a_token_are_the_numerals_of_their_values() {
    let mut store = TermStore::new();
    for value in [0, 1, 97, 255] {
        let byte = Byte::encode(&value, &mut store).term();
        assert_eq!(byte, Binary::encode(&Natural::from(u64::from(value)), &mut store).term());
        assert_eq!(Byte::decode(&store, byte), Ok(value));
    }
    for value in [0, 256, u32::MAX] {
        let token = Token::encode(&TokenId::new(value), &mut store).term();
        assert_eq!(token, Binary::encode(&Natural::from(u64::from(value)), &mut store).term());
        assert_eq!(Token::decode(&store, token), Ok(TokenId::new(value)));
    }
}

#[test]
fn a_numeral_of_nine_bits_is_no_byte() {
    let mut store = TermStore::new();
    let numeral = Binary::encode(&Natural::from(256), &mut store).term();
    assert_eq!(
        Byte::decode(&store, numeral),
        Err(DecodeError::new(Byte::signature(), Found::Width { expected: 8, found: 9 }, numeral))
    );
}

#[test]
fn a_numeral_of_thirty_three_bits_is_no_token() {
    let mut store = TermStore::new();
    let numeral = Binary::encode(&Natural::from(1_u64 << 32), &mut store).term();
    assert_eq!(
        Token::decode(&store, numeral),
        Err(DecodeError::new(
            Token::signature(),
            Found::Width { expected: 32, found: 33 },
            numeral
        ))
    );
}

#[test]
fn a_term_that_is_no_numeral_is_no_byte_and_no_token() {
    let mut store = TermStore::new();
    let variable = store.var(Index::ZERO);
    let identity = store.abs(variable);
    let byte = Byte::decode(&store, identity).unwrap_err();
    assert_eq!(
        (byte.expected, byte.found),
        (Byte::signature(), Found::Binders { expected: 3, found: 1 })
    );
    let token = Token::decode(&store, identity).unwrap_err();
    assert_eq!(
        (token.expected, token.found),
        (Token::signature(), Found::Binders { expected: 3, found: 1 })
    );
}

#[test]
fn a_text_is_the_list_of_its_bytes() {
    let mut store = TermStore::new();
    for value in ["", "a", "it's", "é😀 中"] {
        let text = Text::encode(&value.to_owned(), &mut store).term();
        let bytes = List::<Byte>::encode(&value.as_bytes().to_vec(), &mut store).term();
        assert_eq!(text, bytes);
        assert_eq!(Text::decode(&store, text), Ok(value.to_owned()));
    }
}

#[test]
fn bytes_that_are_no_utf8_are_no_text() {
    let mut store = TermStore::new();
    // A character cut short at position 2, and a byte that starts nothing
    // at position 1.
    for (bytes, position) in [(&b"ab\xC3"[..], 2), (b"a\x80b", 1)] {
        let list = List::<Byte>::encode(&bytes.to_vec(), &mut store).term();
        let error = Text::decode(&store, list).unwrap_err();
        assert_eq!(
            (&error.expected, error.found),
            (&Text::signature(), Found::NotUtf8 { position })
        );
        assert_eq!(error.term, list);
        assert!(
            error.to_string().contains(&format!("no UTF-8 from position {position} on")),
            "{error}"
        );
    }
    // A list of numerals one of which is no byte is no text either.
    let wide = List::<Binary>::encode(&vec![Natural::from(256)], &mut store).term();
    let error = Text::decode(&store, wide).unwrap_err();
    assert_eq!(
        (error.expected, error.found),
        (Text::signature(), Found::Width { expected: 8, found: 9 })
    );
}
