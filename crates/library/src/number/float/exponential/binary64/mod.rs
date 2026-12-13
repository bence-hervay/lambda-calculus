//! The exponential in binary64, as a fixed sequence of binary64
//! operations, each rounded to the nearest, ties to even.
//!
//! The algorithm is binary32's with a table of 2048 entries and a cubic
//! in place of `1 + r`. (Tang, ACM TOMS 15(2), 1989, keeps every entry of
//! the table in two parts and comes within a little more than half a
//! unit; one part an entry is cheaper and is enough for a unit.) Write
//! `x = (2048·m + j)·ln2/2048 + r`, so that `eˣ = 2^m · 2^(j/2048) · eʳ`
//! with `|r| ≤ ln2/4096`, take `2^(j/2048)` from a table and `eʳ − 1` as
//! `r + r²/2 + r³/6`. In order, for `|x| < 1024`:
//!
//! ```text
//! z  = x · INVERSE             INVERSE = 2048/ln2 rounded       (0x40A71547652B82FE)
//! t  = z + SHIFT               SHIFT = 1.5 · 2^52               (0x4338000000000000)
//! k  = t − SHIFT               exact: the integer nearest z
//! r  = x − k · HIGH            HIGH = ln2/2048 to 29 bits       (0x3F362E42FF000000), k · HIGH exact
//! r  = r − k · LOW             LOW = ln2/2048 − HIGH rounded    (0xBD1718432A1B0E26)
//! a  = HALF + r · SIXTH        HALF = 1/2, SIXTH = 1/6 rounded  (0x3FC5555555555555)
//! a  = r · a
//! p  = r + r · a               eʳ − 1, to the cube
//! T  = TABLE[k mod 2048]
//! y  = T + T · p
//! eˣ = y · 2^⌊k/2048⌋          scaleB: one rounding, where the result is subnormal
//! ```
//!
//! `t` lies between `2^52` and `2^53`, so its significand is
//! `3 · 2^51 + k`: its lowest eleven bits are `k mod 2048` and the rest,
//! less `3 · 2^40`, is `⌊k/2048⌋`. Every line is one operation of
//! binary64, rounded, so the result is exactly what these operations give
//! on any machine that rounds to the nearest. `NaN` gives the NaN, `±0`
//! gives 1, `+∞` gives `+∞` and `−∞` gives `+0`. The sequence holds for
//! `|x| < 1024`, where `|k| < 2^22`, so that `k · HIGH` is exact and `t`
//! stays between `2^52` and `2^53`; beyond, where the true value is far
//! past the largest number or below the smallest, the result is `+∞` or
//! `+0` directly.
//!
//! Seven multiplications and seven additions. How far the result can be
//! from the true value, in units in the last place of a result between 1
//! and 2 (the units are halved where `y` passes 2, and where `y` is below
//! 1 the entry is 1 exactly and adds nothing):
//!
//! * the entry: half a unit;
//! * the cubic: what it leaves out is at most `r⁴/24 · e^|r|`, below
//!   `3.5 · 10⁻¹⁷`, under 0.16 of a unit; its roundings, and those of `r`
//!   and of `T · p`, are roundings of numbers below `2 · 10⁻⁴` and add
//!   less than a thousandth of a unit together; the error of `HIGH + LOW`
//!   as `ln2/2048`, times `k`, is smaller still;
//! * the sum `T + T · p`: half a unit.
//!
//! So `y` is within 1.16 units of the true value, and where `eˣ` is normal
//! the result is at most one unit from the correctly rounded one. Where
//! it is subnormal, `y`'s error is at most 0.58 of a unit of the
//! subnormals and scaleB rounds once more, half a unit: again at most one
//! unit from the correctly rounded result. Tests check that bound on a
//! corpus against a correctly rounded exponential worked out exactly:
//! arguments near where the result overflows, turns subnormal and
//! vanishes, tiny and subnormal arguments, arguments where `k` changes,
//! and random ones. About three arguments in four get the correctly
//! rounded result and the rest one a unit away; an ignored test counts.
//!
//! On the arguments of a softmax, at or below zero after the greatest is
//! taken away, nothing shorter is exact enough: the reduction, the cubic
//! and the table are what every argument needs, and the tests that a
//! shorter path would leave out (of `NaN`, `±∞` and `|x| ≥ 1024`) cost a
//! few steps of the many thousands.

mod table;
#[cfg(test)]
mod tests;

pub(crate) use self::table::TABLE;
use crate::number::float::{FloatParts, Floating};

/// A binary64 number.
type Double = Floating<53, 11>;

/// `2048/ln2`, rounded.
pub(crate) const INVERSE: u64 = 0x40A7_1547_652B_82FE;
/// `1.5 · 2^52`: added and taken away again, it rounds to an integer.
pub(crate) const SHIFT: u64 = 0x4338_0000_0000_0000;
/// `ln2/2048` to 29 bits, so that its product with any `k` that occurs is
/// exact.
pub(crate) const HIGH: u64 = 0x3F36_2E42_FF00_0000;
/// The rest of `ln2/2048`, rounded: below zero.
pub(crate) const LOW: u64 = 0xBD17_1843_2A1B_0E26;
/// `1/2`.
pub(crate) const HALF: u64 = 0x3FE0_0000_0000_0000;
/// `1/6`, rounded.
pub(crate) const SIXTH: u64 = 0x3FC5_5555_5555_5555;
/// The exponent from which the result is `+∞` or `+0`: `|x| ≥ 1024`.
pub(crate) const LARGE_EXPONENT: u64 = 1032;
/// The bits of `k mod 2048` at the bottom of `t`'s significand.
const TABLE_BITS: u32 = 11;

/// The binary64 number of a pattern.
const fn double(bits: u64) -> Double {
    match Double::from_bits(bits) {
        Ok(number) => number,
        Err(_) => panic!("a pattern of 64 bits"),
    }
}

/// `eˣ` by the algorithm of the [module](self).
#[must_use]
pub fn exp(x: Double) -> Double {
    match x.parts() {
        FloatParts::NotANumber => Double::NAN,
        FloatParts::Zero { .. } => Double::ONE,
        FloatParts::Infinite { negative } => {
            if negative {
                Double::ZERO
            } else {
                Double::INFINITY
            }
        }
        FloatParts::Finite { negative, exponent, .. } if exponent >= LARGE_EXPONENT => {
            if negative {
                Double::ZERO
            } else {
                Double::INFINITY
            }
        }
        FloatParts::Finite { .. } => {
            let z = double(INVERSE) * x;
            let t = z + double(SHIFT);
            let k = t - double(SHIFT);
            let r = x - double(HIGH) * k;
            let r = r - double(LOW) * k;
            let a = double(HALF) + r * double(SIXTH);
            let a = r * a;
            let p = r + r * a;
            let FloatParts::Finite { significand, .. } = t.parts() else {
                unreachable!("t is near 1.5 · 2^52")
            };
            let index = usize::try_from(significand % (1 << TABLE_BITS)).expect("below 2048");
            let scale = i64::try_from(significand >> TABLE_BITS).expect("53 bits") - 3 * (1 << 40);
            let entry = double(TABLE[index]);
            (entry + entry * p).scale_b(scale)
        }
    }
}
