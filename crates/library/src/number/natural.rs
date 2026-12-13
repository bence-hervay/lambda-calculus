//! Natural numbers of any size.

use std::fmt;
use std::iter::{Product, Sum};
use std::ops::{Add, AddAssign, BitAnd, BitOr, BitXor, Mul, MulAssign, Shl, Shr};
use std::str::FromStr;

use num_bigint::BigUint;

use super::{DoesNotFit, NotANumber};

/// A natural number: zero, one, two and so on, without an upper limit.
///
/// The native value of a binary numeral. It has the operations the
/// references of the components are written with; the operators take their
/// operands by value or by reference.
///
/// ```
/// use lambda_library::number::Natural;
///
/// let wide = Natural::from(u64::MAX) * Natural::from(u64::MAX);
/// assert_eq!(wide.to_string(), "340282366920938463426481119284349108225");
/// assert_eq!(&wide + Natural::one(), Natural::from(u64::MAX).power(2) + Natural::one());
/// // Subtraction stops at zero, as it does on numerals, unless asked to
/// // say when it would have gone below.
/// assert_eq!(Natural::from(3).saturating_subtract(&Natural::from(5)), Natural::zero());
/// assert_eq!(Natural::from(3).checked_subtract(&Natural::from(5)), None);
/// ```
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Natural(BigUint);

impl Natural {
    /// Zero.
    #[must_use]
    pub fn zero() -> Self {
        Self(BigUint::ZERO)
    }

    /// One.
    #[must_use]
    pub fn one() -> Self {
        Self(BigUint::from(1_u8))
    }

    /// The number with the value of a 128-bit machine number.
    ///
    /// A function and not a second `From`, so that a bare literal such as
    /// `Natural::from(7)` has exactly one type it can be.
    #[must_use]
    pub fn from_u128(value: u128) -> Self {
        Self(BigUint::from(value))
    }

    /// The number whose binary digits are `bits`, least significant first.
    /// Zero bits at the end are allowed and change nothing.
    #[must_use]
    pub fn from_bits(bits: impl IntoIterator<Item = bool>) -> Self {
        let mut bytes = Vec::new();
        for (position, bit) in bits.into_iter().enumerate() {
            if position % 8 == 0 {
                bytes.push(0_u8);
            }
            if bit {
                *bytes.last_mut().expect("a byte was pushed for this position") |=
                    1 << (position % 8);
            }
        }
        Self(BigUint::from_bytes_le(&bytes))
    }

    /// Whether the number is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.0 == BigUint::ZERO
    }

    /// Whether the number is odd.
    #[must_use]
    pub fn is_odd(&self) -> bool {
        self.0.bit(0)
    }

    /// The number of binary digits up to and including the most significant
    /// one: zero for zero, one for one, eight for 255.
    #[must_use]
    pub fn bit_length(&self) -> u64 {
        self.0.bits()
    }

    /// The binary digit at `position`, counted from the least significant
    /// one. Every digit beyond the [`bit_length`](Self::bit_length) is zero.
    #[must_use]
    pub fn bit(&self, position: u64) -> bool {
        self.0.bit(position)
    }

    /// The binary digits, least significant first, ending with the most
    /// significant one: nothing for zero.
    pub fn bits(&self) -> impl DoubleEndedIterator<Item = bool> + ExactSizeIterator + '_ {
        let length = usize::try_from(self.bit_length())
            .expect("a number that is held in memory has fewer bits than memory has");
        (0..length).map(|position| self.0.bit(position as u64))
    }

    /// The next number.
    #[must_use]
    pub fn successor(&self) -> Self {
        Self(&self.0 + 1_u8)
    }

    /// The previous number; the predecessor of zero is zero.
    #[must_use]
    pub fn predecessor(&self) -> Self {
        if self.is_zero() { Self::zero() } else { Self(&self.0 - 1_u8) }
    }

    /// `self - other`, or `None` if that is below zero.
    #[must_use]
    pub fn checked_subtract(&self, other: &Self) -> Option<Self> {
        (self.0 >= other.0).then(|| Self(&self.0 - &other.0))
    }

    /// `self - other`, or zero if that is below zero.
    #[must_use]
    pub fn saturating_subtract(&self, other: &Self) -> Self {
        self.checked_subtract(other).unwrap_or_default()
    }

    /// The quotient and the remainder of the division by `divisor`, or
    /// `None` if the divisor is zero.
    #[must_use]
    pub fn divide(&self, divisor: &Self) -> Option<(Self, Self)> {
        if divisor.is_zero() {
            None
        } else {
            Some((Self(&self.0 / &divisor.0), Self(&self.0 % &divisor.0)))
        }
    }

    /// `self` multiplied by itself `exponent` times; one if `exponent` is
    /// zero.
    #[must_use]
    pub fn power(&self, exponent: u32) -> Self {
        Self(self.0.pow(exponent))
    }

    /// The square root, rounded down: the largest `r` with `r² ≤ self`.
    ///
    /// ```
    /// use lambda_library::number::Natural;
    ///
    /// assert_eq!(Natural::from(99).square_root(), Natural::from(9));
    /// assert_eq!(Natural::from(100).square_root(), Natural::from(10));
    /// ```
    #[must_use]
    pub fn square_root(&self) -> Self {
        Self(self.0.sqrt())
    }

    /// The bytes its digits take on the heap, a word for each.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.0.iter_u64_digits().len() * size_of::<u64>()
    }

    /// The digits behind the number.
    pub(super) fn digits(&self) -> &BigUint {
        &self.0
    }

    /// The number with these digits.
    pub(super) fn from_digits(digits: BigUint) -> Self {
        Self(digits)
    }
}

impl From<u64> for Natural {
    fn from(value: u64) -> Self {
        Self(BigUint::from(value))
    }
}

/// Converts if the number fits.
macro_rules! try_into_machine_number {
    ($($target:ident)+) => {$(
        impl TryFrom<&Natural> for $target {
            type Error = DoesNotFit;

            fn try_from(number: &Natural) -> Result<Self, DoesNotFit> {
                $target::try_from(&number.0).map_err(|_| DoesNotFit {
                    target: stringify!($target),
                    bit_length: number.bit_length(),
                    negative: false,
                })
            }
        }

        impl TryFrom<Natural> for $target {
            type Error = DoesNotFit;

            fn try_from(number: Natural) -> Result<Self, DoesNotFit> {
                Self::try_from(&number)
            }
        }
    )+};
}

try_into_machine_number!(u32 u64 u128 usize);

/// The operators, for every combination of operands by value and by
/// reference.
macro_rules! operator {
    ($Operator:ident $method:ident) => {
        impl $Operator<Natural> for Natural {
            type Output = Natural;

            fn $method(self, other: Natural) -> Natural {
                Natural(self.0.$method(other.0))
            }
        }

        impl $Operator<&Natural> for Natural {
            type Output = Natural;

            fn $method(self, other: &Natural) -> Natural {
                Natural(self.0.$method(&other.0))
            }
        }

        impl $Operator<Natural> for &Natural {
            type Output = Natural;

            fn $method(self, other: Natural) -> Natural {
                Natural((&self.0).$method(other.0))
            }
        }

        impl $Operator<&Natural> for &Natural {
            type Output = Natural;

            fn $method(self, other: &Natural) -> Natural {
                Natural((&self.0).$method(&other.0))
            }
        }
    };
}

operator!(Add add);
operator!(Mul mul);
operator!(BitAnd bitand);
operator!(BitOr bitor);
operator!(BitXor bitxor);

impl AddAssign<&Natural> for Natural {
    fn add_assign(&mut self, other: &Natural) {
        self.0 += &other.0;
    }
}

impl AddAssign<Natural> for Natural {
    fn add_assign(&mut self, other: Natural) {
        self.0 += other.0;
    }
}

impl MulAssign<&Natural> for Natural {
    fn mul_assign(&mut self, other: &Natural) {
        self.0 *= &other.0;
    }
}

impl MulAssign<Natural> for Natural {
    fn mul_assign(&mut self, other: Natural) {
        self.0 *= other.0;
    }
}

/// Multiplies by a power of two: `places` zero bits below the number.
impl Shl<u64> for &Natural {
    type Output = Natural;

    fn shl(self, places: u64) -> Natural {
        Natural(&self.0 << places)
    }
}

/// Multiplies by a power of two.
impl Shl<u64> for Natural {
    type Output = Natural;

    fn shl(self, places: u64) -> Natural {
        Natural(self.0 << places)
    }
}

/// Divides by a power of two, rounding down: the number without its lowest
/// `places` bits.
impl Shr<u64> for &Natural {
    type Output = Natural;

    fn shr(self, places: u64) -> Natural {
        Natural(&self.0 >> places)
    }
}

/// Divides by a power of two, rounding down.
impl Shr<u64> for Natural {
    type Output = Natural;

    fn shr(self, places: u64) -> Natural {
        Natural(self.0 >> places)
    }
}

impl Sum for Natural {
    fn sum<I: Iterator<Item = Self>>(numbers: I) -> Self {
        numbers.fold(Self::zero(), |sum, number| sum + number)
    }
}

impl<'number> Sum<&'number Natural> for Natural {
    fn sum<I: Iterator<Item = &'number Natural>>(numbers: I) -> Self {
        numbers.fold(Self::zero(), |sum, number| sum + number)
    }
}

impl Product for Natural {
    fn product<I: Iterator<Item = Self>>(numbers: I) -> Self {
        numbers.fold(Self::one(), |product, number| product * number)
    }
}

impl<'number> Product<&'number Natural> for Natural {
    fn product<I: Iterator<Item = &'number Natural>>(numbers: I) -> Self {
        numbers.fold(Self::one(), |product, number| product * number)
    }
}

/// A natural number equals a machine number of the same value, so that a
/// test can write `assert_eq!(sum, 12)`.
impl PartialEq<u64> for Natural {
    fn eq(&self, other: &u64) -> bool {
        self.0 == BigUint::from(*other)
    }
}

/// Writes the number in decimal notation, and honours width and alignment.
impl fmt::Display for Natural {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, formatter)
    }
}

/// Writes the number as [`Display`](fmt::Display) does: a number is its own
/// best description.
impl fmt::Debug for Natural {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, formatter)
    }
}

/// Reads decimal notation: digits only, at least one.
impl FromStr for Natural {
    type Err = NotANumber;

    fn from_str(text: &str) -> Result<Self, NotANumber> {
        let wrong = || NotANumber { expected: "natural number", given: text.to_owned() };
        if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(wrong());
        }
        BigUint::from_str(text).map(Self).map_err(|_| wrong())
    }
}
