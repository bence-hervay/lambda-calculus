//! Integers in sign and magnitude: zero, or a sign and a [`Binary`]
//! magnitude that is not zero ([`Signed`]).
//!
//! Every operation cases on the signs and hands the magnitudes to the
//! operation on naturals, so that it costs what that operation costs and a
//! few beta-steps more: adding two numbers of one sign is adding their
//! magnitudes, multiplying is multiplying them, and dividing is dividing
//! them, whatever the signs. Adding two numbers of different signs is the
//! one operation with no counterpart among the naturals: the
//! [difference](SignedIntegers::difference) of two naturals as an integer,
//! found in one pass. See the [laws](crate::cost::law) of the group for the
//! costs.
//!
//! Division comes in two conventions, each with its quotient and its
//! remainder: [truncated](SignedIntegers::divide_truncated), which rounds
//! the quotient towards zero, and [floored](SignedIntegers::divide_floored),
//! which rounds it down. Shifts multiply and divide by powers of two, and
//! a shift to the right names its rounding the same way, with
//! [rounded](SignedIntegers::shift_right_rounded) besides.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::{Integer, Natural};
use crate::reference::native::{binary, unary};
use crate::typed::number::Binary;
use crate::typed::{
    Boolean, Church, Comparison, Function, Function2, List, Optional, Pair, Signed,
};

/// The result of a division by zero: nothing goes in, and the dividend is
/// left over.
fn by_zero(dividend: &Integer) -> (Integer, Integer) {
    (Integer::zero(), dividend.clone())
}

component_group! {
    /// Integers in sign and magnitude.
    pub struct SignedIntegers {
        family: "integer",
        group: "signed",
        names: Naming::Prefixed(&["integer"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// Zero.
    zero = "integer_zero": Signed => Integer::zero();

    /// A natural number as an integer.
    from_natural = "integer_from_natural": Function<Binary, Signed> => unary(
        |number: Natural| Integer::from(number),
    );

    /// The negative of a natural number, as an integer.
    from_negated_natural = "integer_from_negated_natural": Function<Binary, Signed> => unary(
        |number: Natural| -Integer::from(number),
    );

    /// The distance from zero, as a natural number.
    magnitude = "integer_magnitude": Function<Signed, Binary> => unary(
        |number: Integer| number.magnitude(),
    );

    /// `some n` for an integer that is the natural number `n`, and `none`
    /// for a negative one.
    to_natural = "integer_to_natural": Function<Signed, Optional<Binary>> => unary(
        |number: Integer| Natural::try_from(&number).ok(),
    );

    /// The integer with the other sign.
    negate = "integer_negate": Function<Signed, Signed> => unary(|number: Integer| -number);

    /// The distance from zero, as an integer.
    absolute = "integer_absolute": Function<Signed, Signed> => unary(
        |number: Integer| Integer::from(number.magnitude()),
    );

    /// How the integer compares with zero.
    sign = "integer_sign": Function<Signed, Comparison> => unary(|number: Integer| number.sign());

    /// The integer if it is positive, and zero if it is not: what neural
    /// networks call a rectified linear unit.
    positive_part = "integer_positive_part": Function<Signed, Signed> => unary(
        |number: Integer| number.max(Integer::zero()),
    );

    /// `a - b` for two natural numbers, as an integer: found in one pass
    /// over both, without comparing them first.
    difference = "integer_difference": Function2<Binary, Binary, Signed> => binary(
        |left: Natural, right: Natural| Integer::from(left) - Integer::from(right),
    );

    /// The sum.
    add = "integer_add": Function2<Signed, Signed, Signed> => binary(
        |left: Integer, right: Integer| left + right,
    );

    /// The difference `a - b`.
    subtract = "integer_subtract": Function2<Signed, Signed, Signed> => binary(
        |left: Integer, right: Integer| left - right,
    );

    /// The integer one greater.
    successor = "integer_successor": Function<Signed, Signed> => unary(
        |number: Integer| number + Integer::from(1),
    );

    /// The integer one less.
    predecessor = "integer_predecessor": Function<Signed, Signed> => unary(
        |number: Integer| number - Integer::from(1),
    );

    /// The product.
    multiply = "integer_multiply": Function2<Signed, Signed, Signed> => binary(
        |left: Integer, right: Integer| left * right,
    );

    /// How the first integer compares with the second.
    compare = "integer_compare": Function2<Signed, Signed, Comparison> => binary(
        |left: Integer, right: Integer| left.cmp(&right),
    );

    /// Whether two integers are equal: the signs, then the magnitudes up to
    /// their lowest bit that differs.
    equal = "integer_equal": Function2<Signed, Signed, Boolean> => binary(
        |left: Integer, right: Integer| left == right,
    );

    /// Whether the first integer is at most the second.
    less_or_equal = "integer_less_or_equal": Function2<Signed, Signed, Boolean> => binary(
        |left: Integer, right: Integer| left <= right,
    );

    /// Whether the first integer is smaller than the second.
    less = "integer_less": Function2<Signed, Signed, Boolean> => binary(
        |left: Integer, right: Integer| left < right,
    );

    /// The smaller of two integers.
    minimum = "integer_minimum": Function2<Signed, Signed, Signed> => binary(
        |left: Integer, right: Integer| left.min(right),
    );

    /// The larger of two integers.
    maximum = "integer_maximum": Function2<Signed, Signed, Signed> => binary(
        |left: Integer, right: Integer| left.max(right),
    );

    /// The greatest of an integer and the integers of a list, each
    /// compared with the greatest so far as it is reached.
    greatest = "integer_greatest": Function2<Signed, List<Signed>, Signed> => binary(
        |best: Integer, list: Vec<Integer>| list.into_iter().fold(best, Integer::max),
    );

    /// The quotient rounded towards zero and the remainder, which has the
    /// sign of the dividend, as a pair. Dividing by zero gives `pair 0 a`.
    divide_truncated = "integer_divide_truncated": Function2<Signed, Signed, Pair<Signed, Signed>>
        => binary(|left: Integer, right: Integer| {
            left.divide_truncated(&right).unwrap_or_else(|| by_zero(&left))
        });

    /// The quotient rounded towards zero; zero for a divisor of zero.
    quotient_truncated = "integer_quotient_truncated": Function2<Signed, Signed, Signed>
        => binary(|left: Integer, right: Integer| {
            left.divide_truncated(&right).unwrap_or_else(|| by_zero(&left)).0
        });

    /// The remainder of the truncated division, with the sign of the
    /// dividend; the dividend for a divisor of zero.
    remainder_truncated = "integer_remainder_truncated": Function2<Signed, Signed, Signed>
        => binary(|left: Integer, right: Integer| {
            left.divide_truncated(&right).unwrap_or_else(|| by_zero(&left)).1
        });

    /// The quotient rounded down and the remainder, which has the sign of
    /// the divisor, as a pair. Dividing by zero gives `pair 0 a`.
    divide_floored = "integer_divide_floored": Function2<Signed, Signed, Pair<Signed, Signed>>
        => binary(|left: Integer, right: Integer| {
            left.divide_floored(&right).unwrap_or_else(|| by_zero(&left))
        });

    /// The quotient rounded down; zero for a divisor of zero.
    quotient_floored = "integer_quotient_floored": Function2<Signed, Signed, Signed>
        => binary(|left: Integer, right: Integer| {
            left.divide_floored(&right).unwrap_or_else(|| by_zero(&left)).0
        });

    /// The remainder of the floored division, with the sign of the
    /// divisor: the dividend modulo the divisor. The dividend for a divisor
    /// of zero.
    remainder_floored = "integer_remainder_floored": Function2<Signed, Signed, Signed>
        => binary(|left: Integer, right: Integer| {
            left.divide_floored(&right).unwrap_or_else(|| by_zero(&left)).1
        });

    /// `i · 2^c`, for a Church numeral `c`.
    shift_left = "integer_shift_left": Function2<Signed, Church, Signed> => binary(
        |number: Integer, places: u64| number.shift_left(places),
    );

    /// `i / 2^c`, rounded towards zero.
    shift_right_truncated = "integer_shift_right_truncated": Function2<Signed, Church, Signed>
        => binary(|number: Integer, places: u64| number.shift_right_truncated(places));

    /// `i / 2^c`, rounded down.
    shift_right_floored = "integer_shift_right_floored": Function2<Signed, Church, Signed>
        => binary(|number: Integer, places: u64| number.shift_right_floored(places));

    /// `i / 2^c`, rounded to the nearest integer, and a half away from
    /// zero.
    shift_right_rounded = "integer_shift_right_rounded": Function2<Signed, Church, Signed>
        => binary(|number: Integer, places: u64| number.shift_right_rounded(places));
}
