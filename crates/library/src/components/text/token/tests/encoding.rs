//! Bytes and tokens as binary numerals.

use lambda_term::{Index, TermStore};

use super::super::TokenId;
use crate::encoding::{DecodeError, Encoding, Found};
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Byte, TermType, Token};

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
