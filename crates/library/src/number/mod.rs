//! Native numbers: the values that numerals stand for.
//!
//! A term computes with numbers of any size: the factorial of 30 is a
//! numeral of 108 bits like any other. A reference that did its arithmetic
//! in `u64` could say nothing about such a term, so the native values of
//! the number types are numbers without a width:
//!
//! * [`Natural`], a natural number, is what a
//!   [`Binary`](crate::typed::number::Binary) numeral stands for, and a
//!   [`Word`](crate::typed::Word) of any width;
//! * [`Integer`], a whole number with a sign, is what a
//!   [`Signed`](crate::typed::Signed) integer stands for, and a
//!   [`Fixed`](crate::typed::Fixed)-point number counts its units in.
//!
//! Both are thin types of this crate with the arithmetic the references
//! need and nothing else. The digits are kept by the `num-bigint` crate,
//! which stays a private detail: nothing of it appears in a signature.
//!
//! ```
//! use lambda_library::number::{Integer, Natural};
//!
//! let factorial: Natural = (1..=30_u64).map(Natural::from).product();
//! assert_eq!(factorial.to_string(), "265252859812191058636308480000000");
//! assert_eq!(factorial.bit_length(), 108);
//! // A number that fits a machine word converts back; one that does not
//! // says so.
//! assert_eq!(u64::try_from(&Natural::from(42)), Ok(42));
//! assert!(u64::try_from(&factorial).is_err());
//!
//! let difference = Integer::from(Natural::from(3)) - Integer::from(Natural::from(5));
//! assert_eq!(difference, Integer::from(-2));
//! assert_eq!(difference.magnitude(), Natural::from(2));
//! ```
//!
//! Church numerals keep `u64` as their value: a unary numeral that does not
//! fit 64 bits does not fit any memory either. Their references can still
//! be asked for a number that does not fit, and answer with a
//! [`ReferenceOverflow`](crate::reference::ReferenceOverflow).

mod bits;
mod compact;
mod divisibility;
pub mod float;
mod integer;
mod natural;
mod power;
mod signed_division;
mod signed_shift;
#[cfg(test)]
mod tests;

use std::fmt;

pub(crate) use self::compact::CompactIntegers;
pub use self::float::exponential::FixedExponential;
pub use self::float::{FloatDefect, FloatParts, Floating, RoundingDirection};
pub use self::integer::Integer;
pub(crate) use self::integer::integers;
pub use self::natural::Natural;

/// A number that is too large for, or of the wrong sign for, the machine
/// type it was to be converted to.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DoesNotFit {
    /// The name of the type the number does not fit: `"u64"`.
    pub target: &'static str,
    /// The number of significant bits of the number's magnitude.
    pub bit_length: u64,
    /// Whether the number is negative.
    pub negative: bool,
}

impl fmt::Display for DoesNotFit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sign = if self.negative { "negative " } else { "" };
        write!(
            formatter,
            "a {sign}number of {} bit(s) does not fit {}",
            self.bit_length, self.target
        )
    }
}

impl std::error::Error for DoesNotFit {}

/// A text that is not a number in decimal notation.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct NotANumber {
    /// What kind of number was expected: `"natural number"`.
    pub expected: &'static str,
    /// The text that was given.
    pub given: String,
}

impl fmt::Display for NotANumber {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?} is not a {} in decimal notation", self.given, self.expected)
    }
}

impl std::error::Error for NotANumber {}
