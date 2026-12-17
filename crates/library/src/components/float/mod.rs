//! The float family: IEEE 754 binary floating point as terms, bit for bit.
//!
//! [`formats`] has the formats and the constructors of a number,
//! [`arithmetic`] sums, differences, products, quotients, square roots and
//! scalings by powers of two, [`conversions`] bit patterns, integers and
//! other formats, [`comparison`] comparisons and the smaller and the
//! larger of two, [`linear`] dot products, in a loop's order and exactly
//! rounded, and products of matrices with vectors, [`elementary`] the
//! exponentials of binary32 and binary64, [`network`] the pieces of a
//! Llama layer in the order of its float pass and those `BitNet` b1.58's
//! adds, its quantisation and dequantisation among them, and the choice
//! of the next token. [`components`] makes these terms components of
//! [`evaluation`](crate::evaluation), from a scalar operation through a
//! row and a vector to a head of attention. Every name starts with
//! `float` (`float_add`), but for the format `bfloat16`.
//!
//! # A float as a term
//!
//! A number is one of four Scott constructors, `λz f i n.`: `z s` for a
//! zero, `f s e m` for a finite number, `i s` for an infinity and `n` for
//! the NaN, with the sign `s` a boolean (true for a negative number) and
//! `e` and `m` [binary numerals](crate::components::natural::binary),
//! least significant bit first. The finite number is `±m · 2^(e − L)`
//! ([`Floating`](crate::number::Floating)'s parts): `e` counts binades up
//! from the subnormals, whose unit is `2^−L`, and `m` has exactly `p` bits
//! above `e = 0` and fewer only at it, for a subnormal number. Every number
//! has one term.
//!
//! An operation learns what kind of number it has in one case, a handful
//! of beta-steps, where a bit pattern has to be walked to its exponent and
//! the exponent compared with all zeros and all ones; the significand has
//! its leading one, so subnormal and normal numbers add alike; and the
//! fields are the library's own numerals, so the sums, differences and
//! products of the significands are those of the naturals.
//!
//! The alternative measured against it is the bit pattern itself, a
//! binary numeral of `p + w` bits. Any operation on a pattern has to take
//! its fields apart and put them back; [`conversions`] does exactly that,
//! and a binary32 step `a + w · x` on patterns, three read and one
//! written, costs about one and a half times the same step on the parts.
//! Kept in parts, a number pays for its pattern only where one is asked
//! for.
//!
//! # Formats
//!
//! A format is the term `λk. k p w` of its precision and exponent width as
//! Church numerals ([`FloatFormat`](crate::typed::FloatFormat)), and every
//! operation takes it first: `float_add float32 x y`. One definition
//! serves every format, and the named ones are `float16` (11, 5),
//! `bfloat16` (8, 8), `float32` (24, 8) and `float64` (53, 11). Applied to
//! its format and kept, an operation works out once what depends on the
//! format alone: the constants of its exponents and, unrolled from the
//! Church numeral `p` into chains of closures, the walkers that find
//! where the exact result's top `p` bits end. A dot product applies the
//! operation to its format once and reuses it.
//!
//! # NaN, rounding and flags
//!
//! There is one NaN, the quiet one with no payload, as in
//! [`number::float`](crate::number::float): every NaN pattern reads as it,
//! and every operation without a number for its result gives it, so tests
//! compare NaN like any other value. It has no sign, so negating it or
//! taking its absolute value leaves it as it is, where the standard's
//! bit-level negate would flip the sign of its pattern.
//!
//! An integer has no NaN and no infinity, so a conversion of a float to
//! an integer (`float_to_integer_nearest` and the others) gives an
//! optional integer, none where the standard signals the invalid
//! operation; the saturating conversion of a quantisation takes the NaN
//! to zero and an infinity to the end of its sign instead.
//!
//! Every operation rounds to the nearest, a tie to the even significand
//! (IEEE 754 clause 4.3.1), and raises no flags. The conversions to
//! integers and to integral numbers are the exception the standard makes:
//! each of the four directions of clause 4.3 is a definition of its own,
//! as the standard has them. Another rounding
//! direction would be a parameter beside the format, read where the kept
//! bits are rounded (`_float_kept`): up or not from the round bit, the
//! bits below it and the sign, and to infinity or the largest number on
//! overflow. Flags would be a second result of variants that report them,
//! so that the operations that do not are not made dearer.
//!
//! # Layout
//!
//! [`number::float`](crate::number::float) holds the native numbers and
//! their [specification](crate::number::float::specification);
//! [`typed::float`](crate::typed::float) the types of terms;
//! `encoding::float` the layout of a number's term; and this family the
//! definitions, one group a directory with its tests, its costs stated as
//! laws (`arithmetic::laws`, their exact counts in the
//! [table of closed forms](crate::cost::law)) and its probe of costs as an
//! ignored test.
//!
//! # The specification and the checks
//!
//! The specification computes the exact result in integers of any size
//! and rounds it once. It is checked against the host's `f32` and `f64`,
//! which are correctly rounded, on every pair of special values, random
//! patterns, significands built for carries, ties and cancellation, and
//! pairs whose exponents are close. The terms are checked against the host
//! in binary32 and against the specification in the other formats, on the
//! same kinds of operands; bit patterns are also read and written back for
//! every binary16 pattern.
//!
//! # References
//!
//! IEEE Std 754-2019, *IEEE Standard for Floating-Point Arithmetic*:
//! clause 3.4 for the bit patterns, 4.3 for the rounding directions and
//! 4.3.1 for rounding to the nearest, 5.3.1 for roundToIntegral, 5.4.1 for
//! the arithmetic operations and convertFromInt, 5.4.2 for convertFormat,
//! 5.8 for convertToInteger and 6.2 for NaNs. Rounding with a
//! round bit and a sticky bit as in J.-M. Muller et al., *Handbook of
//! Floating-Point Arithmetic*, 2nd ed., Birkhäuser 2018, chapter 7.

pub mod arithmetic;
pub mod comparison;
pub mod components;
pub mod conversions;
pub mod elementary;
pub mod formats;
pub mod linear;
pub mod network;
mod operands;
#[cfg(test)]
pub(crate) mod testing;

crate::component_family! {
    /// The groups of the float family.
    pub struct FloatFamily in "float" {
        /// Formats, constructors and signs.
        formats: formats::FloatFormats,
        /// Sums, differences and products.
        arithmetic: arithmetic::FloatArithmetic,
        /// Bit patterns, integers and other formats.
        conversions: conversions::FloatConversions,
        /// Comparisons, the smaller and the larger.
        comparison: comparison::FloatComparisons,
        /// Dot products and products of matrices with vectors.
        linear: linear::FloatLinear,
        /// Elementary functions.
        elementary: elementary::FloatElementary,
        /// The pieces of a Llama layer and of `BitNet`'s.
        network: network::FloatNetwork,
    }
}
