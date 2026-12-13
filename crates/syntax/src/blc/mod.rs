//! John Tromp's binary lambda calculus.
//!
//! A term is a string of bits, read left to right:
//!
//! | bits            | meaning                                         |
//! |-----------------|-------------------------------------------------|
//! | `00` *body*     | abstraction                                     |
//! | `01` *f* *a*    | application                                     |
//! | `1`ⁿ`0`, n ≥ 1  | the variable bound by the n-th enclosing lambda |
//!
//! The encoding is self-delimiting: a decoder knows where a term ends without
//! being told its length. [`decode`] reads a term that takes up all of the
//! bits, and [`decode_prefix`] one that is followed by something else and
//! says where it ends, as a [`BitPosition`]; [`Bits::after`] is what
//! follows. Both read closed terms, and their `_with` forms take
//! [`DecodeOptions`] that allow free variables.
//!
//! A [`DecodeError`] says at which bit a problem lies. For bits that were
//! read from text with [`Bits::from_text`], [`BitPosition::span_in`] finds
//! that bit in the text and [`DecodeError::render`] shows it on its line,
//! as a [`SyntaxError`](crate::SyntaxError) is shown in the other notations.
//!
//! # How long an encoding is
//!
//! The bits of a subterm are the same wherever it stands, so the length of
//! an encoding is a function of the term as it is stored: [`encoded_length`]
//! is a plain number that costs one visit to every distinct subterm. Of the
//! three formats only the [named notation](crate::named) cannot offer that:
//! there a length takes a limit and may come back as a lower bound.
//!
//! # What a program reads and writes
//!
//! A program in the byte-oriented form is applied to a [`stream`] of
//! bytes and reduces to one: [`stream::encode`] and [`stream::decode`].

mod bits;
mod decode;
mod encode;
mod limit;
mod position;
mod sink;
pub mod stream;

pub use self::bits::{Bits, InvalidBitCharacter};
pub use self::decode::{
    DecodeError, DecodeErrorKind, DecodeOptions, decode, decode_prefix, decode_prefix_with,
    decode_with,
};
pub use self::encode::{encode, encode_within, encoded_length, write, write_text};
pub use self::limit::{BitLimit, EncodingTooLong};
pub use self::position::BitPosition;
