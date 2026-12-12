//! Arrays as a program's inputs and results are written: their elements in
//! brackets, separated by commas.

use std::fmt::{self, Write};

use super::super::arithmetic::Arithmetic;
use super::super::value::ArrayValue;
use super::{parse_value, print_value};

/// `array` as text, as [`write_array`] writes it.
///
/// ```
/// use lambda_library::components::control::imperative::ArrayValue;
/// use lambda_library::components::control::imperative::text;
/// use lambda_library::number::Integer;
/// use lambda_library::typed::number::Signed;
///
/// let array = ArrayValue::from_elements([Integer::from(3), Integer::from(-1)]);
/// assert_eq!(text::print_array::<Signed>(&array), "[3, -1]");
/// assert_eq!(text::parse_array::<Signed>("[3, -1]"), Ok(array));
/// ```
#[must_use]
pub fn print_array<N: Arithmetic>(array: &ArrayValue<N::Value>) -> String {
    let mut text = String::new();
    write_array::<N>(array, &mut text).expect("a string takes whatever is written to it");
    text
}

/// Writes `array` as its elements below its length, each as
/// [`print_value`] writes it, in brackets and separated by `, `.
///
/// The text is as long as the array, whose length need not fit in memory:
/// a caller that writes an array it did not build checks its
/// [length](ArrayValue::length) first.
///
/// # Errors
///
/// Fails if the writer does.
pub fn write_array<N: Arithmetic>(
    array: &ArrayValue<N::Value>,
    out: &mut impl Write,
) -> fmt::Result {
    out.write_char('[')?;
    for (position, element) in array.elements().enumerate() {
        if position > 0 {
            out.write_str(", ")?;
        }
        out.write_str(&print_value::<N>(&element))?;
    }
    out.write_char(']')
}

/// The array `text` writes: numbers as [`parse_value`] reads them, in
/// brackets and separated by commas, with blanks around any of them; `[]`
/// is the array of no elements.
///
/// # Errors
///
/// Fails if `text` is not in brackets, or an element is no number of the
/// arithmetic.
pub fn parse_array<N: Arithmetic>(text: &str) -> Result<ArrayValue<N::Value>, NotAnArray> {
    let integers = N::from_sign_and_magnitude(true, 1_u64.into()).is_some();
    let wrong = || NotAnArray {
        numbers: if integers { "whole numbers" } else { "natural numbers" },
        given: text.to_owned(),
    };
    let inside = text
        .trim()
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .ok_or_else(wrong)?
        .trim();
    if inside.is_empty() {
        return Ok(ArrayValue::new());
    }
    let elements: Result<Vec<N::Value>, _> =
        inside.split(',').map(|element| parse_value::<N>(element.trim())).collect();
    elements.map(ArrayValue::from_elements).map_err(|_| wrong())
}

/// A text that is no array of the numbers of a program.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct NotAnArray {
    /// The numbers its elements were to be: `"natural numbers"`.
    pub numbers: &'static str,
    /// The text that was given.
    pub given: String,
}

impl fmt::Display for NotAnArray {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} is not an array of {}: they stand in brackets, separated by commas, as in [3, 1, 2]",
            self.given, self.numbers
        )
    }
}

impl std::error::Error for NotAnArray {}
