//! Floating-point numbers of the IEEE 754 binary formats.
//!
//! A format is fixed by two numbers: its precision `P`, the number of
//! significant bits with the leading one that the bit pattern leaves out
//! included, and its exponent width `W`. A number of the format is
//! [`Floating<P, W>`]:
//!
//! | format   | `P` | `W` | bits | in Rust                                |
//! |----------|-----|-----|------|----------------------------------------|
//! | binary16 | 11  | 5   | 16   | none on stable                         |
//! | bfloat16 | 8   | 8   | 16   | none                                   |
//! | binary32 | 24  | 8   | 32   | `f32`                                  |
//! | binary64 | 53  | 11  | 64   | `f64`                                  |
//! | float8   | 4   | 4   | 8    | none                                   |
//!
//! The last is not a format of the standard but one of its rules at
//! eight bits, small enough for a term of it to be watched as it reduces;
//! it has infinities, so it is not the E4M3 of the 8-bit formats of
//! machine learning, which has none and reaches 448.
//!
//! The values are those of IEEE 754: two zeros, the subnormal and the
//! normal numbers, two infinities and NaN. The operations round to the
//! nearest representable number, and on a tie to the one whose last
//! significant bit is zero, which is the default of the standard and what
//! the host does.
//!
//! # One NaN
//!
//! The standard lets a NaN carry a sign and a payload, and leaves open
//! which payload an operation hands on; processors differ there. This
//! module has exactly one NaN, the quiet NaN with a positive sign and the
//! highest fraction bit alone set (`0x7FC0_0000` in binary32): reading a
//! bit pattern turns every NaN into it ([`Floating::from_bits`]), and every
//! operation that has no number for a result gives it. So two values are
//! equal exactly when their bit patterns are, and a result can be compared
//! with the host's by bits once the host's NaN is made this one.
//!
//! # Parts
//!
//! A finite number other than zero is `±m · 2^(e − L)` for its
//! [`FloatParts::Finite`]: a significand `m` of at most `P` bits and an exponent
//! `e` from zero up to `2^W − 3`, where `L = 2^(W−1) + P − 3` puts the unit
//! of the subnormals at `e = 0` (it is `149` in binary32, whose smallest
//! subnormal is `2^−149`). Above zero the significand has its full `P` bits;
//! at zero it may have fewer, and then the number is subnormal. Every
//! number has exactly one decomposition, and the
//! [term of a float](crate::typed::Float) is built from the same three
//! fields.
//!
//! # The specification
//!
//! The arithmetic (`+`, `−`, `·` and the rest) is that of
//! the [`specification`]: the exact result in integers of any size, rounded
//! once by a short routine written from the definition. It is checked
//! against the host's `f32` and `f64`, which are correctly rounded, and is
//! the reference for the formats the host lacks.

pub mod exponential;
pub mod network;
mod rounding;
pub mod specification;
#[cfg(test)]
pub(crate) mod testing;
#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};

pub use self::rounding::RoundingDirection;
use super::{DoesNotFit, Integer, Natural};

/// A number of the IEEE 754 binary format of precision `P` and exponent
/// width `W`, held as its bit pattern: the sign bit on top, `W` bits of
/// biased exponent, and the `P − 1` bits of the fraction below.
///
/// There is one NaN (see the [module](self)), so values are equal exactly
/// when their bit patterns are: unlike `f32`, `Floating` is `Eq`, and
/// `+0 ≠ −0`.
///
/// ```
/// use lambda_library::number::{Floating, FloatParts};
///
/// let one = Floating::<24, 8>::from_f32(1.0);
/// assert_eq!(one.to_bits(), 0x3F80_0000);
/// assert_eq!(one.parts(), FloatParts::Finite { negative: false, exponent: 126, significand: 1 << 23 });
/// let three = one + one + one;
/// assert_eq!(three.to_f32(), 3.0);
/// // Every NaN is the one NaN.
/// let nan = Floating::<24, 8>::from_bits(0xFFC0_1234)?;
/// assert_eq!(nan, Floating::NAN);
/// assert_eq!(nan.to_bits(), 0x7FC0_0000);
/// # Ok::<(), lambda_library::number::DoesNotFit>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Floating<const P: usize, const W: usize> {
    bits: u64,
}

/// A float taken apart: what kind of number it is, and for a finite one
/// other than zero its sign, exponent and significand. See the
/// [module](self) for what the exponent counts.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FloatParts {
    /// Zero, of either sign.
    Zero {
        /// Whether it is −0.
        negative: bool,
    },
    /// A number other than zero: `±significand · 2^(exponent − L)`.
    Finite {
        /// Whether it is below zero.
        negative: bool,
        /// The exponent of the significand's unit, counted from that of the
        /// subnormals.
        exponent: u64,
        /// The significand, from 1 to `2^P − 1`, and at least `2^(P−1)`
        /// where the exponent is above zero.
        significand: u64,
    },
    /// An infinity.
    Infinite {
        /// Whether it is −∞.
        negative: bool,
    },
    /// The NaN.
    NotANumber,
}

/// Why a sign, an exponent and a significand are not a number of a format.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FloatDefect {
    /// An exponent above the largest of the format, `2^W − 3`.
    ExponentTooLarge {
        /// The exponent.
        exponent: u64,
        /// The largest the format has.
        largest: u64,
    },
    /// A significand of more bits than the precision.
    SignificandTooWide {
        /// The bits of the significand.
        bits: u64,
        /// The precision of the format.
        precision: u64,
    },
    /// A significand of zero: zero has its own constructor.
    SignificandZero,
    /// A significand of fewer bits than the precision, above the exponent
    /// of the subnormals: the same number has a significand of full width
    /// and a smaller exponent.
    NotNormalized {
        /// The bits of the significand.
        bits: u64,
        /// The precision of the format.
        precision: u64,
    },
    /// The parameters of another format.
    OtherFormat {
        /// Its precision.
        precision: u64,
        /// Its exponent width.
        exponent_width: u64,
    },
}

impl fmt::Display for FloatDefect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExponentTooLarge { exponent, largest } => {
                write!(formatter, "the exponent {exponent}, above the largest, {largest}")
            }
            Self::SignificandTooWide { bits, precision } => {
                write!(formatter, "a significand of {bits} bit(s) for a precision of {precision}")
            }
            Self::SignificandZero => formatter.write_str("a significand of zero"),
            Self::NotNormalized { bits, precision } => write!(
                formatter,
                "a significand of {bits} bit(s) above the subnormals, for a precision of \
                 {precision}"
            ),
            Self::OtherFormat { precision, exponent_width } => write!(
                formatter,
                "the format of precision {precision} and exponent width {exponent_width}"
            ),
        }
    }
}

impl std::error::Error for FloatDefect {}

impl<const P: usize, const W: usize> Floating<P, W> {
    /// The parameters are those of a format this type can hold: a fraction
    /// of at least one bit (or there is no NaN), an exponent of at least two
    /// (or there are no normal numbers), and a pattern of at most 64 bits.
    const PARAMETERS: () = assert!(
        P >= 2 && W >= 2 && W <= 30 && P + W <= 64,
        "a float format has a precision of at least 2, an exponent width from 2 to 30, and at \
         most 64 bits"
    );

    /// The precision: the significant bits, the leading one included.
    pub const PRECISION: u32 = {
        let () = Self::PARAMETERS;
        P as u32
    };

    /// The exponent width: the bits of the biased exponent.
    pub const EXPONENT_WIDTH: u32 = {
        let () = Self::PARAMETERS;
        W as u32
    };

    /// The bits of the pattern: sign, exponent and fraction.
    pub const WIDTH: u32 = Self::PRECISION + Self::EXPONENT_WIDTH;

    /// The bits of the fraction.
    const FRACTION_BITS: u32 = Self::PRECISION - 1;

    /// The biased exponent of the infinities and the NaN: all ones.
    const EXPONENT_ONES: u64 = (1 << Self::EXPONENT_WIDTH) - 1;

    /// The sign bit.
    const SIGN: u64 = 1 << (Self::WIDTH - 1);

    /// The largest [exponent](FloatParts::Finite) of a finite number, `2^W − 3`.
    pub const LARGEST_EXPONENT: u64 = Self::EXPONENT_ONES - 2;

    /// The power of two of the unit of the subnormals, `−(2^(W−1) + P − 3)`:
    /// a finite number is `±significand · 2^(exponent + LOWEST_UNIT)`.
    pub const LOWEST_UNIT: i64 = -((1_i64 << (Self::EXPONENT_WIDTH - 1)) + P as i64 - 3);

    /// The canonical NaN: quiet, positive, the highest fraction bit alone.
    pub const NAN: Self = Self {
        bits: (Self::EXPONENT_ONES << Self::FRACTION_BITS) | (1 << (Self::FRACTION_BITS - 1)),
    };

    /// +∞.
    pub const INFINITY: Self = Self { bits: Self::EXPONENT_ONES << Self::FRACTION_BITS };

    /// −∞.
    pub const NEGATIVE_INFINITY: Self = Self { bits: Self::INFINITY.bits | Self::SIGN };

    /// +0.
    pub const ZERO: Self = Self { bits: 0 };

    /// −0.
    pub const NEGATIVE_ZERO: Self = Self { bits: Self::SIGN };

    /// One.
    pub const ONE: Self = Self { bits: (Self::EXPONENT_ONES >> 1) << Self::FRACTION_BITS };

    /// The largest finite number, `(2 − 2^(1−P)) · 2^(2^(W−1) − 1)`.
    pub const MAX: Self = Self { bits: Self::INFINITY.bits - 1 };

    /// The smallest normal number, `2^(2 − 2^(W−1))`.
    pub const MIN_POSITIVE: Self = Self { bits: 1 << Self::FRACTION_BITS };

    /// The smallest subnormal number, `2^LOWEST_UNIT`.
    pub const MIN_SUBNORMAL: Self = Self { bits: 1 };

    /// The number with this bit pattern; every NaN pattern gives the one
    /// NaN.
    ///
    /// # Errors
    ///
    /// Fails if the pattern has more bits than the format.
    pub const fn from_bits(bits: u64) -> Result<Self, DoesNotFit> {
        if Self::WIDTH < 64 && bits >> Self::WIDTH != 0 {
            return Err(DoesNotFit {
                target: Self::NAME,
                bit_length: (64 - bits.leading_zeros()) as u64,
                negative: false,
            });
        }
        let fraction = bits & ((1 << Self::FRACTION_BITS) - 1);
        let exponent = (bits >> Self::FRACTION_BITS) & Self::EXPONENT_ONES;
        if exponent == Self::EXPONENT_ONES && fraction != 0 {
            return Ok(Self::NAN);
        }
        Ok(Self { bits })
    }

    /// The bit pattern.
    #[must_use]
    pub const fn to_bits(self) -> u64 {
        self.bits
    }

    /// The name of the format: `binary32` and the like for the formats of
    /// the standard, and `bfloat16`.
    pub const NAME: &'static str = match (P, W) {
        (11, 5) => "binary16",
        (8, 8) => "bfloat16",
        (24, 8) => "binary32",
        (53, 11) => "binary64",
        _ => "a float format",
    };

    /// The number taken apart.
    #[must_use]
    pub const fn parts(self) -> FloatParts {
        let negative = self.bits & Self::SIGN != 0;
        let fraction = self.bits & ((1 << Self::FRACTION_BITS) - 1);
        let biased = (self.bits >> Self::FRACTION_BITS) & Self::EXPONENT_ONES;
        match (biased, fraction) {
            (0, 0) => FloatParts::Zero { negative },
            (0, _) => FloatParts::Finite { negative, exponent: 0, significand: fraction },
            (exponent, 0) if exponent == Self::EXPONENT_ONES => FloatParts::Infinite { negative },
            (exponent, _) if exponent == Self::EXPONENT_ONES => FloatParts::NotANumber,
            (exponent, _) => FloatParts::Finite {
                negative,
                exponent: exponent - 1,
                significand: fraction | 1 << Self::FRACTION_BITS,
            },
        }
    }

    /// The number with these parts.
    ///
    /// # Errors
    ///
    /// Fails if the parts of a finite number break the rules of the format:
    /// an exponent above the largest, a significand of zero or of more
    /// than `P` bits, or one of fewer above the exponent zero.
    pub const fn from_parts(parts: FloatParts) -> Result<Self, FloatDefect> {
        match parts {
            FloatParts::Zero { negative } => Ok(Self { bits: Self::sign(negative) }),
            FloatParts::Infinite { negative } => {
                Ok(Self { bits: Self::INFINITY.bits | Self::sign(negative) })
            }
            FloatParts::NotANumber => Ok(Self::NAN),
            FloatParts::Finite { negative, exponent, significand } => {
                let bits = (64 - significand.leading_zeros()) as u64;
                let precision = Self::PRECISION as u64;
                if exponent > Self::LARGEST_EXPONENT {
                    let largest = Self::LARGEST_EXPONENT;
                    return Err(FloatDefect::ExponentTooLarge { exponent, largest });
                }
                if significand == 0 {
                    return Err(FloatDefect::SignificandZero);
                }
                if bits > precision {
                    return Err(FloatDefect::SignificandTooWide { bits, precision });
                }
                let normal = bits == precision;
                if exponent > 0 && !normal {
                    return Err(FloatDefect::NotNormalized { bits, precision });
                }
                let biased = if normal { exponent + 1 } else { 0 };
                let fraction = significand & ((1 << Self::FRACTION_BITS) - 1);
                Ok(Self { bits: Self::sign(negative) | biased << Self::FRACTION_BITS | fraction })
            }
        }
    }

    /// The sign bit of a number of this sign.
    const fn sign(negative: bool) -> u64 {
        if negative { Self::SIGN } else { 0 }
    }

    /// Whether this is the NaN.
    #[must_use]
    pub const fn is_nan(self) -> bool {
        matches!(self.parts(), FloatParts::NotANumber)
    }

    /// The number with the other sign, as `-x` writes it; the NaN stays the
    /// NaN.
    #[must_use]
    pub const fn negate(self) -> Self {
        if self.is_nan() { self } else { Self { bits: self.bits ^ Self::SIGN } }
    }

    /// The number without its sign; the NaN stays the NaN.
    #[must_use]
    pub const fn absolute(self) -> Self {
        Self { bits: self.bits & !Self::SIGN }
    }

    /// The comparison of IEEE 754 (clause 5.11): `None` where either is the
    /// NaN, which is unordered, and the two zeros equal.
    #[must_use]
    pub fn compare(self, other: Self) -> Option<Ordering> {
        match (self.parts(), other.parts()) {
            (FloatParts::NotANumber, _) | (_, FloatParts::NotANumber) => None,
            (FloatParts::Zero { .. }, FloatParts::Zero { .. }) => Some(Ordering::Equal),
            _ => Some(self.total_compare(other)),
        }
    }

    /// The total order of IEEE 754 (clause 5.10) on the values there are:
    /// −∞, the negative numbers, −0, +0, the positive numbers, +∞, and the
    /// NaN above them all, where the standard puts a NaN of positive sign.
    #[must_use]
    pub fn total_compare(self, other: Self) -> Ordering {
        /// How large a number is, without its sign: zero, the finite
        /// numbers by exponent and significand, infinity.
        const fn magnitude(parts: FloatParts) -> (u8, u64, u64) {
            match parts {
                FloatParts::Zero { .. } => (0, 0, 0),
                FloatParts::Finite { exponent, significand, .. } => (1, exponent, significand),
                FloatParts::Infinite { .. } => (2, 0, 0),
                FloatParts::NotANumber => (3, 0, 0),
            }
        }
        let negative = |number: Self| number.bits & Self::SIGN != 0 && !number.is_nan();
        match (negative(self), negative(other)) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => magnitude(self.parts()).cmp(&magnitude(other.parts())),
            (true, true) => magnitude(other.parts()).cmp(&magnitude(self.parts())),
        }
    }

    /// The smaller, the NaN if either is (IEEE 754 `minimum`, clause
    /// 9.6), and −0 below +0.
    #[must_use]
    pub fn minimum(self, other: Self) -> Self {
        match self.is_nan() || other.is_nan() {
            true => Self::NAN,
            false => self.minimum_number(other),
        }
    }

    /// The larger, the NaN if either is (IEEE 754 `maximum`), and +0 above
    /// −0.
    #[must_use]
    pub fn maximum(self, other: Self) -> Self {
        match self.total_compare(other) {
            Ordering::Less => other,
            Ordering::Equal | Ordering::Greater => self,
        }
    }

    /// The smaller, the number if only one is a number (IEEE 754
    /// `minimumNumber`), and −0 below +0.
    #[must_use]
    pub fn minimum_number(self, other: Self) -> Self {
        match self.total_compare(other) {
            Ordering::Greater => other,
            Ordering::Equal | Ordering::Less => self,
        }
    }

    /// The larger, the number if only one is a number (IEEE 754
    /// `maximumNumber`), and +0 above −0.
    #[must_use]
    pub fn maximum_number(self, other: Self) -> Self {
        match (self.is_nan(), other.is_nan()) {
            (true, _) => other,
            (false, true) => self,
            (false, false) => self.maximum(other),
        }
    }

    /// `self · 2^scale`, rounded where it falls among the subnormals or past
    /// the largest number (IEEE 754 scaleB).
    #[must_use]
    pub fn scale_b(self, scale: i64) -> Self {
        specification::scale_b(self, scale)
    }

    /// The square root, rounded to the nearest, ties to even: the NaN
    /// below zero, and −0 for −0.
    #[must_use]
    pub fn square_root(self) -> Self {
        specification::square_root(self)
    }

    /// `self + left · right` with two roundings, the product's and the
    /// sum's, in the order a loop that accumulates a dot product does
    /// them: the step of a matrix product.
    #[must_use]
    pub fn add_product(self, left: Self, right: Self) -> Self {
        self + left * right
    }

    /// The dot product of `left` and `right` as a plain loop computes it:
    /// `s₀ = +0` and `sᵢ = sᵢ₋₁ + leftᵢ · rightᵢ` for `i` from the first
    /// index to the last, every product and every sum rounded (no fused
    /// multiply-add, no reassociation, no wider sum). Past the shorter of
    /// the two, nothing is added.
    #[must_use]
    pub fn dot(left: &[Self], right: &[Self]) -> Self {
        left.iter()
            .zip(right)
            .fold(Self::ZERO, |sum, (&first, &second)| sum.add_product(first, second))
    }

    /// The number of an integer, rounded to the nearest, a tie to the even
    /// significand, and past the largest number to an infinity (IEEE 754
    /// `convertFromInt`): exact where the integer has at most `P`
    /// significant bits. Zero is +0.
    #[must_use]
    pub fn from_integer(integer: &Integer) -> Self {
        specification::from_integer(integer)
    }

    /// The integer this number rounds to in `direction` (IEEE 754
    /// `convertToInteger`), of any size; `None` for the NaN and the
    /// infinities, for which the standard signals the invalid operation.
    #[must_use]
    pub fn to_integer(self, direction: RoundingDirection) -> Option<Integer> {
        specification::to_integer(self, direction)
    }

    /// The integer nearest this number, a tie to the even one, held to
    /// the `width` bits of two's complement, from `−2^(width−1)` to
    /// `2^(width−1) − 1`: an infinity goes to the end of its sign, and the
    /// NaN to zero, as a saturating conversion does. A width of zero,
    /// which holds no integer, is taken as one.
    #[must_use]
    pub fn to_integer_saturated(self, width: u64) -> Integer {
        let half = Natural::one() << width.saturating_sub(1);
        let least = Integer::from_sign_and_magnitude(true, half.clone());
        let most = Integer::from(half.predecessor());
        match (self.parts(), self.to_integer(RoundingDirection::NearestEven)) {
            (FloatParts::Infinite { negative: true }, _) => least,
            (FloatParts::Infinite { negative: false }, _) => most,
            (_, None) => Integer::zero(),
            (_, Some(integer)) if integer.is_negative() => {
                if integer.magnitude() > half {
                    least
                } else {
                    integer
                }
            }
            (_, Some(integer)) => {
                if integer > most {
                    most
                } else {
                    integer
                }
            }
        }
    }

    /// This number rounded to an integer in `direction`, as a number of the
    /// format (IEEE 754 `roundToIntegral`): a zero result keeps the sign of
    /// the number, and the NaN and the infinities stay as they are.
    #[must_use]
    pub fn round_to_integral(self, direction: RoundingDirection) -> Self {
        specification::round_to_integral(self, direction)
    }

    /// This number in the format of precision `Q` and exponent width `V`,
    /// rounded to the nearest, a tie to the even significand, if it has no
    /// exact counterpart there (IEEE 754 `convertFormat`).
    #[must_use]
    pub fn convert<const Q: usize, const V: usize>(self) -> Floating<Q, V> {
        specification::convert(self)
    }

    /// The number as a binary64 number, rounded if it does not fit; exact
    /// for every format of at most 53 bits of precision and 11 of exponent.
    #[must_use]
    pub fn to_f64(self) -> f64 {
        let wide: Floating<53, 11> = specification::convert(self);
        f64::from_bits(wide.bits)
    }
}

/// The quotient, rounded to the nearest, ties to even.
impl<const P: usize, const W: usize> Div for Floating<P, W> {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        specification::divide(self, other)
    }
}

/// The sum, rounded to the nearest, ties to even.
impl<const P: usize, const W: usize> Add for Floating<P, W> {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        specification::add(self, other)
    }
}

/// The difference, rounded to the nearest, ties to even.
impl<const P: usize, const W: usize> Sub for Floating<P, W> {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        specification::add(self, other.negate())
    }
}

/// The product, rounded to the nearest, ties to even.
impl<const P: usize, const W: usize> Mul for Floating<P, W> {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        specification::multiply(self, other)
    }
}

/// The number with the other sign; the NaN stays the NaN.
impl<const P: usize, const W: usize> Neg for Floating<P, W> {
    type Output = Self;

    fn neg(self) -> Self {
        self.negate()
    }
}

impl Floating<24, 8> {
    /// `eˣ` by the fixed sequence of binary32 operations of
    /// [`exponential`]: within a few units in the last place of the true
    /// value, and exactly what the term `float32_exp` computes.
    #[must_use]
    pub fn exp(self) -> Self {
        exponential::exp(self)
    }

    /// The number of a host `f32`, whatever NaN it is.
    #[must_use]
    pub const fn from_f32(value: f32) -> Self {
        match Self::from_bits(value.to_bits() as u64) {
            Ok(number) => number,
            Err(_) => unreachable!(),
        }
    }

    /// The number as a host `f32`.
    #[must_use]
    pub const fn to_f32(self) -> f32 {
        f32::from_bits(self.bits as u32)
    }
}

impl Floating<4, 4> {
    /// `eˣ` correctly rounded, from the table of
    /// [`exponential::float8`], which the term `float8_exp` reads too.
    #[must_use]
    pub fn exp(self) -> Self {
        exponential::float8::exp(self)
    }
}

impl Floating<53, 11> {
    /// `eˣ` by the fixed sequence of binary64 operations of
    /// [`exponential::binary64`]: at most a unit in the last place from
    /// the correctly rounded value, and exactly what the term
    /// `float64_exp` computes.
    #[must_use]
    pub fn exp(self) -> Self {
        exponential::binary64::exp(self)
    }

    /// The number of a host `f64`, whatever NaN it is.
    #[must_use]
    pub const fn from_f64(value: f64) -> Self {
        match Self::from_bits(value.to_bits()) {
            Ok(number) => number,
            Err(_) => unreachable!(),
        }
    }
}

impl<const P: usize, const W: usize> fmt::Debug for Floating<P, W> {
    /// The bit pattern and the value: `0x3f800000 (1.0)`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits = Self::WIDTH.div_ceil(4) as usize;
        write!(formatter, "{:#0width$x} ({:?})", self.bits, self.to_f64(), width = digits + 2)
    }
}

impl<const P: usize, const W: usize> fmt::Display for Floating<P, W> {
    /// The value, as the host writes an `f64`: exact for the formats of the
    /// [table](self).
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.to_f64())
    }
}

/// The exact value of a finite number other than zero: its sign, its
/// significand, and the power of two of the significand's unit.
pub(crate) fn exact<const P: usize, const W: usize>(
    negative: bool,
    exponent: u64,
    significand: u64,
) -> (bool, Natural, i64) {
    // The largest exponent is below 2^30, so it is an i64.
    (negative, Natural::from(significand), exponent as i64 + Floating::<P, W>::LOWEST_UNIT)
}
