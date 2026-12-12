//! Floating-point numbers, and the formats they come in.
//!
//! | marker                  | value                     | term                                       |
//! |-------------------------|---------------------------|--------------------------------------------|
//! | [`Float<P, W>`](Float)  | [`Floating<P, W>`]        | zero, a finite number, an infinity or NaN  |
//! | [`FloatFormat<P, W>`]   | `()`                      | the precision and exponent width, `λk. k p w` |
//!
//! A format is fixed by its precision `P` and exponent width `W`, which are
//! part of the types, as the scale of a [`Fixed`](super::Fixed) number is;
//! [`Float32`] and the others name the formats of the standard. The
//! operations of the [float family](crate::components::float) take the
//! format as a term first, `float_add float32 x y`, and the types hold that
//! term to the format of the numbers.

use super::marker::TermType;
use super::signature::{Signature, SignatureArgument};
#[cfg(doc)]
use crate::number::FloatParts;
use crate::number::Floating;

/// A floating-point number of the binary format of precision `P` and
/// exponent width `W`: one of four constructors, taken apart in one step.
///
/// ```text
/// λz f i n. z s          zero, negative if the boolean s says so
/// λz f i n. f s e m      a finite number other than zero
/// λz f i n. i s          an infinity
/// λz f i n. n            the NaN
/// ```
///
/// A finite number has a sign `s`, an exponent `e` and a significand `m`,
/// both [`Binary`](super::Binary) numerals, and stands for
/// `±m · 2^(e − L)`: the [`FloatParts`] of the native value, under which
/// every number has one term. An operation cases on its operands' kinds
/// once and goes on with the fields, so a number is unpacked between
/// operations and only a conversion reads or writes its bit pattern.
///
/// The native value is a [`Floating<P, W>`].
pub struct Float<const P: usize, const W: usize>(());

/// A format of floating-point numbers as a term: its precision `P` and
/// exponent width `W` as [`Church`](super::Church) numerals, `λk. k p w`.
///
/// The type has one value, so its native value is `()`.
pub struct FloatFormat<const P: usize, const W: usize>(());

/// IEEE 754 binary16, half precision.
pub type Float16 = Float<11, 5>;

/// bfloat16: the exponent of binary32 with eight bits of precision.
pub type BFloat16 = Float<8, 8>;

/// IEEE 754 binary32, single precision: Rust's `f32`.
pub type Float32 = Float<24, 8>;

/// IEEE 754 binary64, double precision: Rust's `f64`.
pub type Float64 = Float<53, 11>;

/// The arguments of a float type: its precision and its exponent width.
fn parameters<const P: usize, const W: usize>() -> [SignatureArgument; 2] {
    [SignatureArgument::Size(P as u64), SignatureArgument::Size(W as u64)]
}

impl<const P: usize, const W: usize> TermType for Float<P, W> {
    type Value = Floating<P, W>;

    fn signature() -> Signature {
        Signature::data("Float", parameters::<P, W>())
    }
}

impl<const P: usize, const W: usize> TermType for FloatFormat<P, W> {
    type Value = ();

    fn signature() -> Signature {
        Signature::data("FloatFormat", parameters::<P, W>())
    }
}
