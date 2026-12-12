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
//! being told its length.
//!
//! # How long an encoding is
//!
//! The bits of a subterm are the same wherever it stands, so the length of
//! an encoding is a function of the term as it is stored: [`encoded_length`]
//! is a plain number that costs one visit to every distinct subterm. Of the
//! three formats only the [named notation](crate::named) cannot offer that:
//! there a length takes a limit and may come back as a lower bound.

mod bits;
mod decode;
mod encode;
mod limit;
mod sink;

pub use self::bits::{Bits, InvalidBitCharacter};
pub use self::decode::{DecodeError, DecodeErrorKind, DecodeOptions, decode, decode_prefix};
pub use self::encode::{encode, encode_within, encoded_length, write, write_text};
pub use self::limit::{BitLimit, EncodingTooLong};
