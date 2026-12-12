//! Unary numerals as data ([`Unary`]): `λz s. z` for zero and `λz s. s n`
//! for the successor of `n`.
//!
//! A [`Church`](crate::Church) numeral is its own loop and cannot be taken
//! apart: its predecessor walks the whole numeral, and comparing two of them
//! took a subtraction. A unary numeral is taken apart in one step, so its
//! predecessor costs one beta-step and comparing stops at the smaller
//! number. It is the unary number to keep as data, an index or a small
//! counter; the [Church numerals](super::church) convert to and from it.
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let unary = components.natural.unary;
//! let store = library.store_mut();
//! let difference = unary.subtract().apply_to(7, store).apply_to(3, store);
//! assert_eq!(library.evaluate(difference.term(), Fuel::steps(1_000)), Ok(4));
//! ```

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::reference::native::{binary, unary};
use crate::typed::{Boolean, Comparison, Function, Function2, Unary};

component_group! {
    /// Arithmetic and comparisons on unary numerals as data.
    pub struct UnaryNumerals {
        family: "natural",
        group: "unary",
        names: Naming::Prefixed(&["unary"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The numeral zero: `λz s. z`.
    zero = "unary_zero": Unary => 0;

    /// The numeral one: `λz s. s (λz s. z)`.
    one = "unary_one": Unary => 1;

    /// The next number.
    successor = "unary_successor": Function<Unary, Unary> => unary(
        |number: u64| number.checked_add(1),
    );

    /// The previous number; the predecessor of zero is zero.
    predecessor = "unary_predecessor": Function<Unary, Unary> => unary(
        |number: u64| number.saturating_sub(1),
    );

    /// Whether the number is zero.
    is_zero = "unary_is_zero": Function<Unary, Boolean> => unary(|number: u64| number == 0);

    /// The sum of two numbers.
    add = "unary_add": Function2<Unary, Unary, Unary> => binary(
        |left: u64, right: u64| left.checked_add(right),
    );

    /// The product of two numbers.
    multiply = "unary_multiply": Function2<Unary, Unary, Unary> => binary(
        |left: u64, right: u64| left.checked_mul(right),
    );

    /// The first number minus the second, or zero if the second is larger.
    subtract = "unary_subtract": Function2<Unary, Unary, Unary> => binary(
        |left: u64, right: u64| left.saturating_sub(right),
    );

    /// Whether the first number is at most the second.
    less_or_equal = "unary_less_or_equal": Function2<Unary, Unary, Boolean> => binary(
        |left: u64, right: u64| left <= right,
    );

    /// Whether the first number is smaller than the second.
    less = "unary_less": Function2<Unary, Unary, Boolean> => binary(
        |left: u64, right: u64| left < right,
    );

    /// Whether two numbers are equal.
    equal = "unary_equal": Function2<Unary, Unary, Boolean> => binary(
        |left: u64, right: u64| left == right,
    );

    /// How the first number compares with the second.
    compare = "unary_compare": Function2<Unary, Unary, Comparison> => binary(
        |left: u64, right: u64| left.cmp(&right),
    );
}
