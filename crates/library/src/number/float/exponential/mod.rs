//! The exponential in binary32, as a fixed sequence of binary32
//! operations, each rounded to the nearest, ties to even; in
//! [`binary64`], the exponential of binary64 by the same algorithm with a
//! longer polynomial; and in [`float8`], the correctly rounded exponential
//! of the 8-bit format, read from a table of every pattern.
//! [`FixedExponential`] is any of them, for code written once for every
//! format.
//!
//! The algorithm is the usual one with a table (as in P. T. P. Tang,
//! "Table-driven implementation of the exponential function in IEEE
//! floating-point arithmetic", ACM TOMS 15(2), 1989, with a larger table and
//! a shorter polynomial): write `x = (64·1024·m + j)·ln2/1024 + r`, so that
//! `eˣ = 2^m · 2^(j/1024) · eʳ` with `|r| ≤ ln2/2048`, take `2^(j/1024)` from
//! a table and `eʳ` as `1 + r`. In order, for `|x| < 128`:
//!
//! ```text
//! z  = x · INVERSE              INVERSE = 1024/ln2 rounded  (0x44B8AA3B)
//! t  = z + SHIFT                SHIFT = 1.5 · 2^23          (0x4B400000)
//! k  = t − SHIFT                exact: the integer nearest z
//! r  = x − k · HIGH             HIGH = ln2/1024 to 6 bits   (0x3A300000), k · HIGH exact
//! r  = r − k · LOW              LOW = ln2/1024 − HIGH rounded (0x36B90BFC)
//! p  = 1 + r
//! y  = TABLE[k mod 1024] · p
//! eˣ = y · 2^⌊k/1024⌋           scaleB: one rounding, where the result is subnormal
//! ```
//!
//! Every line is one operation of binary32, rounded, so the result is
//! exactly what these operations give on any machine that rounds to the
//! nearest. `NaN` gives the NaN, `±0` gives 1, `+∞` gives `+∞` and `−∞`
//! gives `+0`. The sequence holds for `|x| < 128`, where `t` stays between
//! `2^23` and `2^24`; beyond, where the true value is far past the largest
//! number or below the smallest, the result is `+∞` or `+0` directly.
//!
//! Four multiplications and five additions: the shortest polynomial,
//! `1 + r`, paid for with a table of 1024 entries. What `1 + r` leaves
//! out, at most `r²/2`, about `2^−24`, is half a unit in the last place,
//! and each of the roundings of `r`, `p`, the table and `y` adds up to
//! half a unit more, so the result can be two or three units from the
//! true value, where a correctly rounded exponential is within half a
//! unit. A test bounds its distance from the host's `expf` at three units;
//! an ignored one counts how often they differ, about two arguments in
//! five by a unit and one in fifty by more.

pub mod binary64;
#[cfg(test)]
pub(crate) mod correct;
pub mod float8;
mod table;

pub(crate) use self::table::TABLE;
use super::{FloatParts, Floating};

/// A format whose exponential is fixed, the same on every machine and in
/// its term: binary32 and binary64, each by a sequence of its own
/// operations, and the 8-bit format by its table.
pub trait FixedExponential: Copy {
    /// `eˣ` by the format's algorithm: [`exp`] for binary32,
    /// [`binary64::exp`] for binary64 and [`float8::exp`] for the 8-bit
    /// format.
    #[must_use]
    fn exponential(self) -> Self;
}

impl FixedExponential for Floating<4, 4> {
    fn exponential(self) -> Self {
        float8::exp(self)
    }
}

impl FixedExponential for Floating<24, 8> {
    fn exponential(self) -> Self {
        exp(self)
    }
}

impl FixedExponential for Floating<53, 11> {
    fn exponential(self) -> Self {
        binary64::exp(self)
    }
}

/// A binary32 number.
type Single = Floating<24, 8>;

/// `1024/ln2`, rounded.
pub(crate) const INVERSE: u32 = 0x44B8_AA3B;
/// `1.5 · 2^23`: added and taken away again, it rounds to an integer.
pub(crate) const SHIFT: u32 = 0x4B40_0000;
/// `ln2/1024` to six bits, so that its product with any `k` that occurs is
/// exact.
pub(crate) const HIGH: u32 = 0x3A30_0000;
/// The rest of `ln2/1024`, rounded.
pub(crate) const LOW: u32 = 0x36B9_0BFC;
/// The exponent from which the result is `+∞` or `+0`: `|x| ≥ 128`.
pub(crate) const LARGE_EXPONENT: u64 = 133;

/// The binary32 number of a pattern.
const fn single(bits: u32) -> Single {
    match Single::from_bits(bits as u64) {
        Ok(number) => number,
        Err(_) => panic!("a pattern of 32 bits"),
    }
}

/// `eˣ` by the algorithm of the [module](self).
#[must_use]
pub fn exp(x: Single) -> Single {
    match x.parts() {
        FloatParts::NotANumber => Single::NAN,
        FloatParts::Zero { .. } => Single::ONE,
        FloatParts::Infinite { negative } => {
            if negative {
                Single::ZERO
            } else {
                Single::INFINITY
            }
        }
        FloatParts::Finite { negative, exponent, .. } if exponent >= LARGE_EXPONENT => {
            if negative {
                Single::ZERO
            } else {
                Single::INFINITY
            }
        }
        FloatParts::Finite { .. } => {
            let z = single(INVERSE) * x;
            let t = z + single(SHIFT);
            let k = t - single(SHIFT);
            let r = x - single(HIGH) * k;
            let r = r - single(LOW) * k;
            let p = Single::ONE + r;
            let FloatParts::Finite { significand, .. } = t.parts() else {
                unreachable!("t is near 1.5 · 2^23")
            };
            let index = usize::try_from(significand % 1024).expect("below 1024");
            let scale = i64::try_from(significand >> 10).expect("24 bits") - 3 * (1 << 12);
            (single(TABLE[index]) * p).scale_b(scale)
        }
    }
}

#[cfg(test)]
mod tests;
