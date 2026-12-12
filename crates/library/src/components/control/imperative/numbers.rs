//! The numbers of a program, as a person chooses them.

use lambda_term::option::named_option;

#[cfg(doc)]
use crate::typed::number::{Binary, Signed};

/// The numbers the variables of a program hold, as a person chooses them:
/// [natural](Self::Natural) numbers as [`Binary`] numerals, or
/// [integers](Self::Integer) as [`Signed`] integers. A caller turns the
/// choice into the [`Arithmetic`](super::Arithmetic) to run on:
///
/// ```
/// use lambda_library::components::control::imperative::{Arithmetic, Numbers, text};
/// use lambda_library::typed::number::{Binary, Signed};
///
/// fn variables<N: Arithmetic>(source: &str) -> usize {
///     text::parse::<N>(source).map_or(0, |program| program.names().len())
/// }
///
/// let numbers: Numbers = "integer".parse()?;
/// let count = match numbers {
///     Numbers::Natural => variables::<Binary>("variables a\na := -1"),
///     Numbers::Integer => variables::<Signed>("variables a\na := -1"),
/// };
/// assert_eq!(count, 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Numbers {
    /// Natural numbers, as binary numerals: subtraction stops at zero.
    #[default]
    Natural,
    /// Integers, in sign and magnitude.
    Integer,
}

named_option! {
    Numbers: "numbers" {
        Natural => "natural",
        Integer => "integer",
    }
}
