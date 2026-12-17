//! Whole numbers of any size.

use std::cmp::Ordering;
use std::fmt;
use std::iter::Sum;
use std::ops::{Add, Mul, Neg, Sub};
use std::str::FromStr;

use num_bigint::{BigInt, Sign};

use super::{DoesNotFit, Natural, NotANumber};

/// A whole number: a natural number or the negative of one, without limits.
///
/// The native value of a signed numeral.
///
/// ```
/// use lambda_library::number::{Integer, Natural};
///
/// let debt = Integer::from(-7);
/// assert!(debt.is_negative());
/// assert_eq!(debt.magnitude(), Natural::from(7));
/// assert_eq!(&debt * &debt, Integer::from(49));
/// assert_eq!(-debt + Integer::from(-7), Integer::zero());
/// ```
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Integer(BigInt);

impl Integer {
    /// Zero.
    #[must_use]
    pub fn zero() -> Self {
        Self(BigInt::ZERO)
    }

    /// The number with the given magnitude, negative if `negative` says so.
    /// Zero has no sign: negative zero is zero.
    #[must_use]
    pub fn from_sign_and_magnitude(negative: bool, magnitude: Natural) -> Self {
        let sign = if negative { Sign::Minus } else { Sign::Plus };
        Self(BigInt::from_biguint(sign, magnitude.digits().clone()))
    }

    /// Whether the number is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.0.sign() == Sign::NoSign
    }

    /// Whether the number is below zero.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.0.sign() == Sign::Minus
    }

    /// How the number compares with zero.
    #[must_use]
    pub fn sign(&self) -> Ordering {
        match self.0.sign() {
            Sign::Minus => Ordering::Less,
            Sign::NoSign => Ordering::Equal,
            Sign::Plus => Ordering::Greater,
        }
    }

    /// The distance of the number from zero.
    #[must_use]
    pub fn magnitude(&self) -> Natural {
        Natural::from_digits(self.0.magnitude().clone())
    }

    /// The number `value`. Not a `From` conversion, which would leave an
    /// integer literal's type for `From` to guess.
    pub(crate) fn from_i128(value: i128) -> Self {
        Self(BigInt::from(value))
    }

    /// The number of bits of its magnitude: none for zero.
    pub(crate) fn magnitude_bits(&self) -> u64 {
        self.0.bits()
    }

    /// The bytes its digits take on the heap, a word for each.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.0.magnitude().iter_u64_digits().len() * size_of::<u64>()
    }
}

impl From<i64> for Integer {
    fn from(value: i64) -> Self {
        Self(BigInt::from(value))
    }
}

impl From<Natural> for Integer {
    fn from(number: Natural) -> Self {
        Self::from_sign_and_magnitude(false, number)
    }
}

impl TryFrom<&Integer> for i64 {
    type Error = DoesNotFit;

    fn try_from(number: &Integer) -> Result<Self, DoesNotFit> {
        i64::try_from(&number.0).map_err(|_| DoesNotFit {
            target: "i64",
            bit_length: number.0.bits(),
            negative: number.is_negative(),
        })
    }
}

impl TryFrom<Integer> for i64 {
    type Error = DoesNotFit;

    fn try_from(number: Integer) -> Result<Self, DoesNotFit> {
        Self::try_from(&number)
    }
}

/// The natural number an integer is, if it is not negative.
impl TryFrom<&Integer> for Natural {
    type Error = DoesNotFit;

    fn try_from(number: &Integer) -> Result<Self, DoesNotFit> {
        if number.is_negative() {
            Err(DoesNotFit { target: "Natural", bit_length: number.0.bits(), negative: true })
        } else {
            Ok(number.magnitude())
        }
    }
}

/// The operators, for every combination of operands by value and by
/// reference.
macro_rules! operator {
    ($Operator:ident $method:ident) => {
        impl $Operator<Integer> for Integer {
            type Output = Integer;

            fn $method(self, other: Integer) -> Integer {
                Integer(self.0.$method(other.0))
            }
        }

        impl $Operator<&Integer> for Integer {
            type Output = Integer;

            fn $method(self, other: &Integer) -> Integer {
                Integer(self.0.$method(&other.0))
            }
        }

        impl $Operator<Integer> for &Integer {
            type Output = Integer;

            fn $method(self, other: Integer) -> Integer {
                Integer((&self.0).$method(other.0))
            }
        }

        impl $Operator<&Integer> for &Integer {
            type Output = Integer;

            fn $method(self, other: &Integer) -> Integer {
                Integer((&self.0).$method(&other.0))
            }
        }
    };
}

operator!(Add add);
operator!(Sub sub);
operator!(Mul mul);

impl Neg for Integer {
    type Output = Integer;

    fn neg(self) -> Integer {
        Integer(-self.0)
    }
}

impl Neg for &Integer {
    type Output = Integer;

    fn neg(self) -> Integer {
        Integer(-&self.0)
    }
}

impl Sum for Integer {
    fn sum<I: Iterator<Item = Self>>(numbers: I) -> Self {
        numbers.fold(Self::zero(), |sum, number| sum + number)
    }
}

/// An integer equals a machine number of the same value, so that a test can
/// write `assert_eq!(difference, -2)`.
impl PartialEq<i64> for Integer {
    fn eq(&self, other: &i64) -> bool {
        self.0 == BigInt::from(*other)
    }
}

/// Writes the number in decimal notation, with a minus sign if it is
/// negative, and honours width and alignment.
impl fmt::Display for Integer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, formatter)
    }
}

/// Writes the number as [`Display`](fmt::Display) does.
impl fmt::Debug for Integer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, formatter)
    }
}

/// Reads decimal notation: an optional minus sign, then digits only, at
/// least one.
impl FromStr for Integer {
    type Err = NotANumber;

    fn from_str(text: &str) -> Result<Self, NotANumber> {
        let wrong = || NotANumber { expected: "whole number", given: text.to_owned() };
        let (negative, digits) = match text.strip_prefix('-') {
            Some(digits) => (true, digits),
            None => (false, text),
        };
        let magnitude: Natural = digits.parse().map_err(|_| wrong())?;
        Ok(Self::from_sign_and_magnitude(negative, magnitude))
    }
}

/// `values` as integers of any size.
pub(crate) fn integers(values: &[i64]) -> Vec<Integer> {
    values.iter().map(|&value| Integer::from(value)).collect()
}
