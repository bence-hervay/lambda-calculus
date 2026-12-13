//! Bytes in the convention of binary lambda calculus: what a program in
//! the byte-oriented form, BLC8, reads and writes.
//!
//! A program is applied to its input, and its normal form is its output.
//! Both are a stream of bytes, written as John Tromp writes them:
//!
//! | what         | term                                    |
//! |--------------|-----------------------------------------|
//! | the bit 0    | `λx y. x`, true                         |
//! | the bit 1    | `λx y. y`, false                        |
//! | a pair       | `λz. z head tail`                       |
//! | the end      | `λx y. y`, false again, named nil       |
//! | a byte       | its eight bits, most significant first, in pairs ending in nil |
//! | a stream     | its bytes, in pairs ending in nil       |
//!
//! So `"A"`, the byte `01000001`, is
//! `λz. z (λz. z 0 (λz. z 1 (… (λz. z 1 nil)))) nil`.
//!
//! [`encode`] builds the stream of some bytes, and [`decode`] reads the
//! bytes of a stream back out of a normal form; [`encode_byte`] and
//! [`decode_byte`] do the same for one byte alone. A [`StreamError`] says
//! where a term stops being a stream, as a [`StreamPosition`]: the byte,
//! and the bit within it, both counted from zero.
//!
//! A stream is no larger than its graph: every pair of the stream and of a
//! byte has a tail of a length of its own, so it is a node of its own, and
//! decoding visits every node of the stream once. Nothing needs measuring
//! before it is built.

mod decode;
mod encode;
mod error;
#[cfg(test)]
mod tests;

pub use self::decode::{decode, decode_byte};
pub use self::encode::{bit, encode, encode_byte, nil, pair};
pub use self::error::{StreamError, StreamErrorKind, StreamPosition};
