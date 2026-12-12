//! The tokenizer of llama2.c's models: sentencepiece's byte-pair encoding
//! with byte fallback, on a [`Vocabulary`] of scored pieces.
//!
//! Token 0 is unknown, 1 is [`BEGINNING`] and 2 is [`END`]; tokens 3 to
//! 258 are the 256 bytes, written `<0x00>` to `<0xFF>`; the rest are
//! pieces of text, a space written as itself. [`encode`] makes a text into
//! tokens, and [`decode`] a token, after the one before it, into bytes.
//! [`llama2c`](crate::llama2c) reads a vocabulary from llama2.c's file.
//!
//! Text is UTF-8 by its type, so a character is its bytes; llama2.c reads
//! bytes, and groups a stray continuation byte by itself, which a `&str`
//! cannot hold. Two pieces that are the same bytes are one piece to the
//! encoder, the first token's; llama2.c's binary search finds either.
//!
//! This is a prototype. The tokenizer belongs to the control family of
//! `lambda-library`, whose native `encode` and `decode` are the
//! specification; when they land, this module gives way to them, built
//! from the vocabulary [`llama2c`](crate::llama2c) reads.

mod decode;
mod encode;
#[cfg(test)]
mod tests;
mod vocabulary;

pub use self::decode::{TokenOutOfRange, decode, decode_all};
pub use self::encode::{EncodeError, EncodeOptions, encode};
pub use self::vocabulary::{Piece, Vocabulary, VocabularyError};
use crate::model::Token;

/// The token that begins a sequence, and ends one when a model generates
/// it.
pub const BEGINNING: Token = Token(1);

/// The token that ends a text when it is asked for.
pub const END: Token = Token(2);

/// The token of byte 0; byte `b` is `FIRST_BYTE + b`.
pub const FIRST_BYTE: Token = Token(3);
