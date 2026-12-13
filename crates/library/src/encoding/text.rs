//! Bytes and tokens, binary numerals of a bounded size, and texts, lists of
//! bytes that are UTF-8.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, Found};
use crate::components::text::token::TokenId;
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Byte, List, TermType, Text, Token, Typed};

/// A byte is the [`Binary`] numeral of its value. A numeral of more than
/// eight bits is no byte ([`Found::Width`]).
impl Encoding for Byte {
    fn encode(value: &u8, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(Binary::encode(&Natural::from(u64::from(*value)), store).term())
    }

    fn decode(store: &TermStore, term: TermId) -> Result<u8, DecodeError> {
        let number = Binary::decode(store, term)
            .map_err(|error| DecodeError { expected: Self::signature(), ..error })?;
        let byte = u32::try_from(&number).ok().and_then(|value| u8::try_from(value).ok());
        byte.ok_or_else(|| {
            DecodeError::new(
                Self::signature(),
                Found::Width { expected: 8, found: number.bit_length() },
                term,
            )
        })
    }
}

/// A token is the [`Binary`] numeral of its number. A numeral of more than
/// 32 bits is no token ([`Found::Width`]).
impl Encoding for Token {
    fn encode(value: &TokenId, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(Binary::encode(&Natural::from(u64::from(value.get())), store).term())
    }

    fn decode(store: &TermStore, term: TermId) -> Result<TokenId, DecodeError> {
        let number = Binary::decode(store, term)
            .map_err(|error| DecodeError { expected: Self::signature(), ..error })?;
        u32::try_from(&number).map(TokenId::new).map_err(|_| {
            DecodeError::new(
                Self::signature(),
                Found::Width { expected: 32, found: number.bit_length() },
                term,
            )
        })
    }
}

/// A text is the list of its bytes. A list of bytes that is no UTF-8 is no
/// text ([`Found::NotUtf8`]).
impl Encoding for Text {
    fn encode(value: &String, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(List::<Byte>::encode(&value.as_bytes().to_vec(), store).term())
    }

    fn decode(store: &TermStore, term: TermId) -> Result<String, DecodeError> {
        let bytes = List::<Byte>::decode(store, term)
            .map_err(|error| DecodeError { expected: Self::signature(), ..error })?;
        String::from_utf8(bytes).map_err(|error| {
            let position = error.utf8_error().valid_up_to();
            let position = u64::try_from(position).unwrap_or(u64::MAX);
            DecodeError::new(Self::signature(), Found::NotUtf8 { position }, term)
        })
    }
}
