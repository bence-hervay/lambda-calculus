//! Conversions of floats: to and from their bit patterns, to and from
//! integers, and between formats.
//!
//! A bit pattern is a [binary numeral](crate::components::natural::binary)
//! read as IEEE 754 lays it out (clause 3.4): the fraction in the lowest
//! `p − 1` bits, the biased exponent in the next `w`, the sign on top.
//! Every pattern of a NaN reads as the one NaN, and so does a pattern too
//! wide for the format; the NaN's own pattern is the quiet one with no
//! payload.
//!
//! An integer is a [signed integer](crate::components::integer::signed) of
//! any size. `float_from_integer` rounds one to the nearest number of a
//! format, a tie to the even significand (`convertFromInt`, clause 5.4.1):
//! exact where it has at most `p` significant bits, and an infinity past
//! the largest number. A float goes the other way in one of the four
//! [directions](crate::number::RoundingDirection) of the standard, each a
//! definition of its own as the standard has them (clauses 5.8 and 5.3.1):
//! `float_to_integer_nearest` and its siblings give the integer, and
//! `float_to_integral_nearest` and its siblings the same integer as a
//! number of the format, which keeps the sign of a zero. The standard
//! signals the invalid operation where a NaN or an infinity has no
//! integer; with one NaN and no flags here, `float_to_integer_*` gives an
//! optional integer, none for those three, and the integer is all a finite
//! number needs, since an integer has no width. `float_to_integer_saturated
//! format b x` is the conversion of a quantisation: the nearest integer
//! held to `b` bits of two's complement, an infinity to the end of its
//! sign and the NaN to zero, as the saturating conversions of processors
//! and of Rust's `as` give.
//!
//! Between formats, `float_widen narrow format` is exact for a format that
//! holds the narrow one, at least its precision and its exponent width, as
//! binary32 holds bfloat16 and binary16; `float_convert source target`
//! converts between any two (`convertFormat`, clause 5.4.2), rounded to
//! the nearest, a tie to the even significand, past the largest number to
//! an infinity and among the subnormals gradually, as the arithmetic
//! rounds. It works out from the two formats once which way to go: it
//! widens where the target holds the source, and narrows a normal number
//! that stays normal by dropping the bits below the target's precision.
//!
//! # Cost
//!
//! The [laws](crate::cost::law) of the group bound each conversion by the
//! conversions of a list. Widening a normal number moves its exponent and
//! shifts its significand by a count fixed by the formats, and narrowing
//! one drops the bits a fixed chain says; a conversion to an integer
//! compares the exponent with that of the unit 1 and cuts the bits below
//! it, and one from an integer walks its magnitude as the rounding of a
//! sum walks an exact sum.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::{Floating, Integer, Natural, RoundingDirection};
use crate::reference::native::{binary, ternary};
use crate::typed::{Binary, Church, Float, FloatFormat, Function2, Function3, Optional, Signed};

component_group! {
    /// Bit patterns of floats, integers and other formats.
    pub struct FloatConversions {
        family: "float",
        group: "conversions",
        names: Naming::Prefixed(&["float"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The number of a bit pattern, the NaN for any NaN's pattern and for
    /// a pattern wider than the format.
    from_bits[P = 24, W = 8] = "float_from_bits":
        Function2<FloatFormat<P, W>, Binary, Float<P, W>>
        => binary(|(): (), pattern: Natural| from_pattern::<P, W>(&pattern));

    /// The bit pattern of a number.
    to_bits[P = 24, W = 8] = "float_to_bits":
        Function2<FloatFormat<P, W>, Float<P, W>, Binary>
        => binary(|(): (), number: Floating<P, W>| Natural::from(number.to_bits()));

    /// The number of an integer, rounded to the nearest, a tie to the even
    /// significand: exact where the integer has at most `p` significant
    /// bits, and an infinity past the largest number.
    from_integer[P = 24, W = 8] = "float_from_integer":
        Function2<FloatFormat<P, W>, Signed, Float<P, W>>
        => binary(|(): (), integer: Integer| Floating::<P, W>::from_integer(&integer));

    /// The nearest integer, a tie to the even one; none for the NaN and the infinities.
    to_integer_nearest[P = 24, W = 8] = "float_to_integer_nearest":
        Function2<FloatFormat<P, W>, Float<P, W>, Optional<Signed>>
        => binary(|(): (), number: Floating<P, W>| {
            number.to_integer(RoundingDirection::NearestEven)
        });

    /// The integer nearer zero, its integer part; none for the NaN and the infinities.
    to_integer_toward_zero[P = 24, W = 8] = "float_to_integer_toward_zero":
        Function2<FloatFormat<P, W>, Float<P, W>, Optional<Signed>>
        => binary(|(): (), number: Floating<P, W>| {
            number.to_integer(RoundingDirection::TowardZero)
        });

    /// The integer below, its floor; none for the NaN and the infinities.
    to_integer_toward_negative[P = 24, W = 8] = "float_to_integer_toward_negative":
        Function2<FloatFormat<P, W>, Float<P, W>, Optional<Signed>>
        => binary(|(): (), number: Floating<P, W>| {
            number.to_integer(RoundingDirection::TowardNegative)
        });

    /// The integer above, its ceiling; none for the NaN and the infinities.
    to_integer_toward_positive[P = 24, W = 8] = "float_to_integer_toward_positive":
        Function2<FloatFormat<P, W>, Float<P, W>, Optional<Signed>>
        => binary(|(): (), number: Floating<P, W>| {
            number.to_integer(RoundingDirection::TowardPositive)
        });

    /// The nearest integer, a tie to the even one, as a number of the format: a zero
    /// keeps the number's sign, and the NaN and the infinities stay.
    to_integral_nearest[P = 24, W = 8] = "float_to_integral_nearest":
        Function2<FloatFormat<P, W>, Float<P, W>, Float<P, W>>
        => binary(|(): (), number: Floating<P, W>| {
            number.round_to_integral(RoundingDirection::NearestEven)
        });

    /// The integer nearer zero, as a number of the format: a zero
    /// keeps the number's sign, and the NaN and the infinities stay.
    to_integral_toward_zero[P = 24, W = 8] = "float_to_integral_toward_zero":
        Function2<FloatFormat<P, W>, Float<P, W>, Float<P, W>>
        => binary(|(): (), number: Floating<P, W>| {
            number.round_to_integral(RoundingDirection::TowardZero)
        });

    /// The integer below, as a number of the format: a zero
    /// keeps the number's sign, and the NaN and the infinities stay.
    to_integral_toward_negative[P = 24, W = 8] = "float_to_integral_toward_negative":
        Function2<FloatFormat<P, W>, Float<P, W>, Float<P, W>>
        => binary(|(): (), number: Floating<P, W>| {
            number.round_to_integral(RoundingDirection::TowardNegative)
        });

    /// The integer above, as a number of the format: a zero
    /// keeps the number's sign, and the NaN and the infinities stay.
    to_integral_toward_positive[P = 24, W = 8] = "float_to_integral_toward_positive":
        Function2<FloatFormat<P, W>, Float<P, W>, Float<P, W>>
        => binary(|(): (), number: Floating<P, W>| {
            number.round_to_integral(RoundingDirection::TowardPositive)
        });

    /// `float_to_integer_saturated format b x`: the nearest integer, a tie
    /// to the even one, held to `b` bits of two's complement, an infinity
    /// to the end of its sign and the NaN to zero.
    to_integer_saturated[P = 24, W = 8] = "float_to_integer_saturated":
        Function3<FloatFormat<P, W>, Church, Float<P, W>, Signed>
        => ternary(|(): (), width: u64, number: Floating<P, W>| number.to_integer_saturated(width));

    /// `float_widen narrow format x`: `x` of the narrow format as a number
    /// of a format that holds it, of at least its precision and its
    /// exponent width: exact.
    widen[Q = 8, V = 8, P = 24, W = 8] = "float_widen":
        Function3<FloatFormat<Q, V>, FloatFormat<P, W>, Float<Q, V>, Float<P, W>>
        => ternary(|(): (), (): (), number: Floating<Q, V>| number.convert::<P, W>());

    /// `float_convert source target x`: `x` as a number of the target
    /// format, rounded to the nearest, a tie to the even significand, past
    /// the largest number to an infinity and among the subnormals
    /// gradually.
    convert[P = 24, W = 8, Q = 8, V = 8] = "float_convert":
        Function3<FloatFormat<P, W>, FloatFormat<Q, V>, Float<P, W>, Float<Q, V>>
        => ternary(|(): (), (): (), number: Floating<P, W>| number.convert::<Q, V>());
}

/// The number of a pattern, the NaN for one too wide for the format.
fn from_pattern<const P: usize, const W: usize>(pattern: &Natural) -> Floating<P, W> {
    u64::try_from(pattern)
        .ok()
        .and_then(|bits| Floating::from_bits(bits).ok())
        .unwrap_or(Floating::NAN)
}
