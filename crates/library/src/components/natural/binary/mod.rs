//! Binary numerals: natural numbers as lists of bits.
//!
//! A binary numeral has one constructor per bit, so its size is the
//! logarithm of the number, and so is the cost of adding, comparing or
//! decrementing. Multiplication reads the bits of its first number as
//! signed digits and costs an addition or a subtraction of the second for
//! each that is not zero, about a third of the bits: quadratic in the
//! number of bits, but linear in a run of ones. It reads the first number
//! before it asks for the second, so `binary_multiply a`, kept and applied
//! to many numbers, reads `a` once; and the shorter or sparser number is
//! the cheaper one to put first. Walking the bits takes explicit
//! recursion, so most of these components are built with
//! [`fix`](crate::components::recursion) and have no normal form on their
//! own. See [`cost`](crate::cost) for measurements against the Church
//! numerals.
//!
//! Every operation returns a canonical numeral (no leading zero bits) when
//! given canonical ones; the strict decoder of
//! [`Binary`] is what the tests hold them to.

mod laws;
#[cfg(test)]
mod tests;

use std::cmp::Ordering;

use crate::component_group;
use crate::components::Naming;
use crate::number::Natural;
use crate::reference::native::{binary, ternary, unary};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, Comparison, Function, Function2, Function3};

component_group! {
    /// Arithmetic, comparisons and conversions on binary numerals.
    pub struct BinaryNumerals {
        family: "natural",
        group: "binary",
        names: Naming::Prefixed(&["binary"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The numeral zero: no bits, `λe z o. e`.
    zero = "binary_zero": Binary => Natural::zero();

    /// The numeral one: a single one bit.
    one = "binary_one": Binary => Natural::one();

    /// Twice a number plus one: a one bit in front.
    double_plus_one = "binary_double_plus_one": Function<Binary, Binary> => unary(
        |number: Natural| (number << 1).successor(),
    );

    /// Twice a number: a zero bit in front, except that twice zero is zero.
    double = "binary_double": Function<Binary, Binary> => unary(
        |number: Natural| number << 1,
    );

    /// Half a number, rounded down: the numeral without its lowest bit.
    halve = "binary_halve": Function<Binary, Binary> => unary(|number: Natural| number >> 1);

    /// Whether a number is zero.
    is_zero = "binary_is_zero": Function<Binary, Boolean> => unary(|number: Natural| number.is_zero());

    /// Whether a number is odd: whether its lowest bit is a one.
    is_odd = "binary_is_odd": Function<Binary, Boolean> => unary(|number: Natural| number.is_odd());

    /// The next number.
    successor = "binary_successor": Function<Binary, Binary> => unary(
        |number: Natural| number.successor(),
    );

    /// The previous number; the predecessor of zero is zero.
    predecessor = "binary_predecessor": Function<Binary, Binary> => unary(
        |number: Natural| number.predecessor(),
    );

    /// The sum of two numbers and a carry bit: the full adder, rippled
    /// through the bits.
    add_with_carry = "binary_add_with_carry": Function3<Boolean, Binary, Binary, Binary>
        => ternary(|carry: bool, left: Natural, right: Natural| {
            left + right + Natural::from(u64::from(carry))
        });

    /// The sum of two numbers.
    add = "binary_add": Function2<Binary, Binary, Binary> => binary(
        |left: Natural, right: Natural| left + right,
    );

    /// The product of two numbers, by shifting and adding: one addition for
    /// every one bit of the first number.
    multiply = "binary_multiply": Function2<Binary, Binary, Binary> => binary(
        |left: Natural, right: Natural| left * right,
    );

    /// How the first number compares with the second, given how their lower
    /// bits compare: the more significant bits decide, and the given
    /// comparison is the answer if they are all equal.
    compare_from = "binary_compare_from": Function3<Comparison, Binary, Binary, Comparison>
        => ternary(|lower: Ordering, left: Natural, right: Natural| {
            left.cmp(&right).then(lower)
        });

    /// How the first number compares with the second.
    compare = "binary_compare": Function2<Binary, Binary, Comparison> => binary(
        |left: Natural, right: Natural| left.cmp(&right),
    );

    /// Whether the first number is at most the second.
    less_or_equal = "binary_less_or_equal": Function2<Binary, Binary, Boolean> => binary(
        |left: Natural, right: Natural| left <= right,
    );

    /// Whether the first number is smaller than the second.
    less = "binary_less": Function2<Binary, Binary, Boolean> => binary(
        |left: Natural, right: Natural| left < right,
    );

    /// Whether two numbers are equal, decided at the lowest bit in which
    /// they differ.
    equal = "binary_equal": Function2<Binary, Binary, Boolean> => binary(
        |left: Natural, right: Natural| left == right,
    );

    /// The binary numeral of a Church numeral, by counting up to it.
    from_church = "binary_from_church": Function<Church, Binary> => unary(
        |number: u64| Natural::from(number),
    );

    /// The Church numeral of a binary numeral, by doubling along its bits.
    to_church = "binary_to_church": Function<Binary, Church> => unary(
        |number: Natural| u64::try_from(&number).ok(),
    );
}
