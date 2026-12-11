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

mod bits;
mod decode;
mod encode;

pub use self::bits::{Bits, InvalidBitCharacter};
pub use self::decode::{DecodeError, DecodeErrorKind, DecodeOptions, decode, decode_prefix};
pub use self::encode::{encode, encoded_length};
