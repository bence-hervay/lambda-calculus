//! The two types of the convention: a byte as its bits, and a stream as
//! its bytes.

use lambda_syntax::blc::stream::{self, StreamError, StreamErrorKind};
use lambda_term::{TermId, TermStore};

use crate::encoding::{DecodeError, Encoding, Found};
use crate::typed::{Signature, TermType, Typed};

/// A byte in the convention of binary lambda calculus: the list of its
/// eight bits, the most significant first, the bit 0 `λx y. x` and the bit
/// 1 `λx y. y`, in pairs `λz. z head tail` ending in `λx y. y`. The native
/// value is a `u8`.
pub struct BlcByte(());

/// A stream of bytes in the convention of binary lambda calculus, what a
/// program in its byte-oriented form reads and writes: the list of its
/// [bytes](BlcByte), in pairs ending in `λx y. y`. The native value is the
/// bytes.
pub struct BlcStream(());

impl TermType for BlcByte {
    type Value = u8;

    fn signature() -> Signature {
        Signature::named("BlcByte")
    }
}

impl TermType for BlcStream {
    type Value = Vec<u8>;

    fn signature() -> Signature {
        Signature::named("BlcStream")
    }
}

/// What a decoder of the library says a problem of a stream is.
fn found(error: &StreamError) -> Found {
    match error.kind {
        StreamErrorKind::NotAList | StreamErrorKind::NotABit => Found::Body,
        StreamErrorKind::ShortByte => {
            Found::Length { expected: 8, found: u64::from(error.position.bit.unwrap_or(0)) }
        }
        StreamErrorKind::LongByte => Found::Length { expected: 8, found: 9 },
    }
}

/// A byte is written and read by `lambda-syntax`, as a stream's are.
impl Encoding for BlcByte {
    fn encode(value: &u8, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(stream::encode_byte(*value, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<u8, DecodeError> {
        stream::decode_byte(store, term)
            .map_err(|error| DecodeError::new(Self::signature(), found(&error), term))
    }
}

/// A stream is written and read by `lambda-syntax`, which says where a
/// term stops being one.
impl Encoding for BlcStream {
    fn encode(value: &Vec<u8>, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(stream::encode(value, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Vec<u8>, DecodeError> {
        stream::decode(store, term)
            .map_err(|error| DecodeError::new(Self::signature(), found(&error), term))
    }
}
