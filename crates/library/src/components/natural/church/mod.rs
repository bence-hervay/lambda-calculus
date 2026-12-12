//! Church numerals: natural numbers in unary.
//!
//! A Church numeral is its own loop, which makes the arithmetic short to
//! write and free of recursion. The price is that everything is linear in
//! the numbers or worse: the numeral for `n` has `n` nodes and the
//! predecessor takes `n` steps. Comparing races the two numerals, linear
//! in the smaller; subtracting goes through a [unary](super::unary)
//! numeral, which loses a unit in one step. See [`cost`](crate::cost) for
//! measurements against the binary numerals.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::reference::native::{binary, unary};
use crate::typed::{Boolean, Church, Comparison, Function, Function2, Unary};

component_group! {
    /// Arithmetic and comparisons on Church numerals.
    pub struct ChurchNumerals {
        family: "natural",
        group: "church",
        names: Naming::Prefixed(&["church"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The numeral zero: `λf x. x`.
    zero = "church_zero": Church => 0;

    /// The numeral one: `λf x. f x`.
    one = "church_one": Church => 1;

    /// The next number.
    successor = "church_successor": Function<Church, Church> => unary(
        |number: u64| number.checked_add(1),
    );

    /// The sum of two numbers.
    add = "church_add": Function2<Church, Church, Church> => binary(
        |left: u64, right: u64| left.checked_add(right),
    );

    /// Twice a number.
    double = "church_double": Function<Church, Church> => unary(
        |number: u64| number.checked_mul(2),
    );

    /// The product of two numbers.
    multiply = "church_multiply": Function2<Church, Church, Church> => binary(
        |left: u64, right: u64| left.checked_mul(right),
    );

    /// The first number raised to the power of the second; `0⁰` is one.
    power = "church_power": Function2<Church, Church, Church> => binary(
        |base: u64, exponent: u64| power(base, exponent),
    );

    /// Whether a number is zero.
    is_zero = "church_is_zero": Function<Church, Boolean> => unary(|number: u64| number == 0);

    /// The same number as a unary numeral, which can be taken apart.
    to_unary = "church_to_unary": Function<Church, Unary> => unary(|number: u64| number);

    /// The same number as a Church numeral.
    from_unary = "church_from_unary": Function<Unary, Church> => unary(|number: u64| number);

    /// The previous number; the predecessor of zero is zero.
    predecessor = "church_predecessor": Function<Church, Church> => unary(
        |number: u64| number.saturating_sub(1),
    );

    /// The first number minus the second, or zero if the second is larger.
    subtract = "church_subtract": Function2<Church, Church, Church> => binary(
        |left: u64, right: u64| left.saturating_sub(right),
    );

    /// Whether the first number is at most the second.
    less_or_equal = "church_less_or_equal": Function2<Church, Church, Boolean> => binary(
        |left: u64, right: u64| left <= right,
    );

    /// Whether the first number is smaller than the second.
    less = "church_less": Function2<Church, Church, Boolean> => binary(
        |left: u64, right: u64| left < right,
    );

    /// Whether two numbers are equal.
    equal = "church_equal": Function2<Church, Church, Boolean> => binary(
        |left: u64, right: u64| left == right,
    );

    /// How the first number compares with the second.
    compare = "church_compare": Function2<Church, Church, Comparison> => binary(
        |left: u64, right: u64| left.cmp(&right),
    );
}

/// The power of two native numbers, if a `u64` holds it. An exponent beyond
/// 32 bits has a result only for the bases zero and one.
fn power(base: u64, exponent: u64) -> Option<u64> {
    match u32::try_from(exponent) {
        Ok(exponent) => base.checked_pow(exponent),
        Err(_) => (base <= 1).then_some(base),
    }
}
