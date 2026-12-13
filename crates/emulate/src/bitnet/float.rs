//! The binary floating-point formats the pass computes in.

use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};

use lambda_library::Floating;

/// A binary floating-point format of IEEE 754, every operation rounded
/// once to nearest, ties to even: binary64 ([`f64`]), the target, or
/// binary32 ([`f32`]), for comparison.
///
/// Addition, subtraction, multiplication, division and the square root
/// are correctly rounded in both, so two implementations of one order of
/// operations agree on them to the bit; the exponential is the library's
/// in binary32 and the host's in binary64.
pub trait Float:
    Copy
    + PartialOrd
    + fmt::Debug
    + fmt::Display
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The format's name in IEEE 754.
    const NAME: &'static str;

    /// Zero, positive.
    const ZERO: Self;

    /// The value of `x`, exactly: binary32 is a subset of both formats.
    fn from_f32(x: f32) -> Self;

    /// The value nearest the decimal that `x` was read from, for a
    /// constant written in decimal (`1e-5`) and given here as the
    /// binary32 nearest it: the shortest decimal that rounds to `x`, read
    /// again in this format.
    fn from_decimal(x: f32) -> Self;

    /// The value of `n`, exactly.
    ///
    /// # Panics
    ///
    /// Panics if `n` has more significant bits than the format, which a
    /// sum of the pass never has: its magnitude is below 2²⁴.
    fn from_integer(n: i32) -> Self;

    /// The value in binary64, exactly.
    fn to_f64(self) -> f64;

    /// `√x`.
    #[must_use]
    fn sqrt(self) -> Self;

    /// `eˣ`: in binary32 the library's
    /// [`Floating::exp`](lambda_library::Floating::exp), which its term
    /// computes bit for bit; in binary64 the host's, until the library
    /// defines one.
    #[must_use]
    fn exp(self) -> Self;

    /// `selfᵉ`, the host's.
    #[must_use]
    fn power(self, exponent: Self) -> Self;

    /// The cosine of `self` radians, the host's.
    #[must_use]
    fn cos(self) -> Self;

    /// The sine of `self` radians, the host's.
    #[must_use]
    fn sin(self) -> Self;

    /// Whether this is the NaN.
    fn is_nan(self) -> bool;

    /// `|x|`.
    #[must_use]
    fn abs(self) -> Self;

    /// The integer nearest `x`, ties to even.
    #[must_use]
    fn round_ties_even(self) -> Self;
}

impl Float for f64 {
    const NAME: &'static str = "binary64";
    const ZERO: Self = 0.0;

    fn from_f32(x: f32) -> Self {
        Self::from(x)
    }

    fn from_decimal(x: f32) -> Self {
        x.to_string().parse().unwrap_or_else(|_| unreachable!("a float prints as a decimal"))
    }

    fn from_integer(n: i32) -> Self {
        Self::from(n)
    }

    fn to_f64(self) -> f64 {
        self
    }

    fn sqrt(self) -> Self {
        self.sqrt()
    }

    fn exp(self) -> Self {
        self.exp()
    }

    fn power(self, exponent: Self) -> Self {
        self.powf(exponent)
    }

    fn cos(self) -> Self {
        self.cos()
    }

    fn sin(self) -> Self {
        self.sin()
    }

    fn is_nan(self) -> bool {
        self.is_nan()
    }

    fn abs(self) -> Self {
        self.abs()
    }

    fn round_ties_even(self) -> Self {
        self.round_ties_even()
    }
}

impl Float for f32 {
    const NAME: &'static str = "binary32";
    const ZERO: Self = 0.0;

    fn from_f32(x: f32) -> Self {
        x
    }

    fn from_decimal(x: f32) -> Self {
        x
    }

    fn from_integer(n: i32) -> Self {
        assert!(n.unsigned_abs() < 1 << 24, "{n} has more bits than binary32");
        n as Self
    }

    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    fn sqrt(self) -> Self {
        self.sqrt()
    }

    fn exp(self) -> Self {
        Floating::<24, 8>::from_f32(self).exp().to_f32()
    }

    fn power(self, exponent: Self) -> Self {
        self.powf(exponent)
    }

    fn cos(self) -> Self {
        self.cos()
    }

    fn sin(self) -> Self {
        self.sin()
    }

    fn is_nan(self) -> bool {
        self.is_nan()
    }

    fn abs(self) -> Self {
        self.abs()
    }

    fn round_ties_even(self) -> Self {
        self.round_ties_even()
    }
}
