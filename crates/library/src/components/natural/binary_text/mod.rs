//! Binary numerals in decimal: the digits a number is read and written
//! with, most significant first. A digit is one of ten constructors
//! ([`Digit`]), and the digits of a number are a [`Decimal`]: no zero in
//! front, and zero the one digit 0.
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_library::number::Natural;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let text = components.natural.binary_text;
//! let store = library.store_mut();
//! let digits = text.to_decimal().apply_to(Natural::from(2_026), store);
//! let fuel = Fuel::steps(10_000);
//! assert_eq!(library.evaluate(digits.term().representation(), fuel), Ok(vec![2, 0, 2, 6]));
//! // Read back, zeros in front count for nothing.
//! let read = text.from_decimal().apply_to(vec![0, 0, 4, 2], library.store_mut());
//! assert_eq!(library.evaluate(read.term(), fuel), Ok(Natural::from(42)));
//! ```
//!
//! Dividing by ten is long division whose remainder is a digit: each bit
//! brought down chooses the next remainder and the bit of the quotient by
//! one application of the digit, with no numeral subtracted. That makes
//! [`to_decimal`](BinaryText::to_decimal) about four times cheaper than
//! dividing by the numeral ten, and a digit the natural result.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::Natural;
use crate::reference::native::unary;
use crate::typed::number::Binary;
use crate::typed::{Decimal, Digit, Function, List, Pair};

component_group! {
    /// Decimal digits of binary numerals.
    pub struct BinaryText {
        family: "natural",
        group: "binary_text",
        names: Naming::Prefixed(&["binary"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The value of a digit.
    from_digit = "binary_from_digit": Function<Digit, Binary> => unary(
        |digit: u8| Natural::from(u64::from(digit)),
    );

    /// `n / 10` and `n mod 10`: the number without its last decimal digit,
    /// and that digit.
    divide_by_ten = "binary_divide_by_ten": Function<Binary, Pair<Binary, Digit>> => unary(
        |number: Natural| {
            let (quotient, remainder) =
                number.divide(&Natural::from(10)).expect("ten is not zero");
            let digit = u8::try_from(u64::try_from(remainder).expect("below ten"))
                .expect("below ten");
            (quotient, digit)
        },
    );

    /// The decimal digits of a number, most significant first.
    to_decimal = "binary_to_decimal": Function<Binary, Decimal> => unary(|number: Natural| number);

    /// The number that decimal digits spell, most significant first:
    /// zeros in front count for nothing, and no digits are zero.
    from_decimal = "binary_from_decimal": Function<List<Digit>, Binary> => unary(
        |digits: Vec<u8>| {
            digits.iter().fold(Natural::zero(), |number, &digit| {
                number * Natural::from(10) + Natural::from(u64::from(digit))
            })
        },
    );
}
