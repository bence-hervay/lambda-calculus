//! Fixed-point numbers: a number of scale `s` is the integer that counts
//! its units of 2⁻ˢ ([`Fixed`]), so 1.5 at scale 4 is 24.
//!
//! The scale is no part of the number. The operations that need it, those
//! that move the point, take it first as a Church numeral, which has to be
//! the `S` of the type: `fixed_multiply_rounded 8 a b` multiplies two
//! numbers of scale 8. Apply it once and keep the result:
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_library::number::Integer;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let store = library.store_mut();
//! // At scale 4: 1.5 × −2.25 = −3.375, which is −54 units.
//! let multiply = components.fraction.fixed.multiply_rounded::<4>().apply_to(4, store);
//! let product = multiply.apply_to(24, store).apply_to(-36, store);
//! assert_eq!(product.reference(), Ok(&Integer::from(-54)));
//! assert_eq!(library.evaluate(product.term(), Fuel::steps(10_000)), Ok(Integer::from(-54)));
//! ```
//!
//! The others are the operations of the [integers](crate::SignedIntegers)
//! under names of their own, the same terms: adding, comparing, the
//! positive part. Whatever drops bits below the point says in its name how
//! it rounds: `rounded`, to the nearest with a half away from zero, or
//! `floored`, down. A product of two numbers of scale `s` is an integer of
//! scale `2s`, and [`rescale_rounded`](FixedPoint::rescale_rounded) brings
//! it back, so a sum of products can be added up exactly and rounded once.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::Integer;
use crate::reference::native::{binary, ternary, unary};
use crate::typed::{Boolean, Church, Comparison, Fixed, Function, Function2, Function3, Signed};

component_group! {
    /// Fixed-point numbers, scaled integers.
    pub struct FixedPoint {
        family: "fraction",
        group: "fixed",
        names: Naming::Prefixed(&["fixed"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// Zero, at every scale.
    zero[S = 4] = "fixed_zero": Fixed<S> => Integer::zero();

    /// `-x`.
    negate[S = 4] = "fixed_negate": Function<Fixed<S>, Fixed<S>> => unary(|number: Integer| -number);

    /// `|x|`.
    absolute[S = 4] = "fixed_absolute": Function<Fixed<S>, Fixed<S>>
        => unary(|number: Integer| Integer::from(number.magnitude()));

    /// `x` where it is positive, zero elsewhere: the rectifier.
    positive_part[S = 4] = "fixed_positive_part": Function<Fixed<S>, Fixed<S>>
        => unary(|number: Integer| if number.is_negative() { Integer::zero() } else { number });

    /// `x + y`.
    add[S = 4] = "fixed_add": Function2<Fixed<S>, Fixed<S>, Fixed<S>>
        => binary(|left: Integer, right: Integer| left + right);

    /// `x - y`.
    subtract[S = 4] = "fixed_subtract": Function2<Fixed<S>, Fixed<S>, Fixed<S>>
        => binary(|left: Integer, right: Integer| left - right);

    /// How `x` compares with `y`.
    compare[S = 4] = "fixed_compare": Function2<Fixed<S>, Fixed<S>, Comparison>
        => binary(|left: Integer, right: Integer| left.cmp(&right));

    /// Whether `x = y`.
    equal[S = 4] = "fixed_equal": Function2<Fixed<S>, Fixed<S>, Boolean>
        => binary(|left: Integer, right: Integer| left == right);

    /// Whether `x < y`.
    less[S = 4] = "fixed_less": Function2<Fixed<S>, Fixed<S>, Boolean>
        => binary(|left: Integer, right: Integer| left < right);

    /// Whether `x ≤ y`.
    less_or_equal[S = 4] = "fixed_less_or_equal": Function2<Fixed<S>, Fixed<S>, Boolean>
        => binary(|left: Integer, right: Integer| left <= right);

    /// The lesser of `x` and `y`.
    minimum[S = 4] = "fixed_minimum": Function2<Fixed<S>, Fixed<S>, Fixed<S>>
        => binary(|left: Integer, right: Integer| left.min(right));

    /// The greater of `x` and `y`.
    maximum[S = 4] = "fixed_maximum": Function2<Fixed<S>, Fixed<S>, Fixed<S>>
        => binary(|left: Integer, right: Integer| left.max(right));

    /// The integer `i` at scale `s`: `i · 2^s` units.
    from_integer[S = 4] = "fixed_from_integer": Function2<Church, Signed, Fixed<S>>
        => binary(|scale: u64, number: Integer| number.shift_left(scale));

    /// One at scale `s`: `2^s` units.
    one[S = 4] = "fixed_one": Function<Church, Fixed<S>>
        => unary(|scale: u64| Integer::from(1).shift_left(scale));

    /// `x` of scale `s` as an integer, rounded down.
    to_integer_floored[S = 4] = "fixed_to_integer_floored": Function2<Church, Fixed<S>, Signed>
        => binary(|scale: u64, number: Integer| number.shift_right_floored(scale));

    /// `x` of scale `s` as an integer, rounded to the nearest, and a half
    /// away from zero.
    to_integer_rounded[S = 4] = "fixed_to_integer_rounded": Function2<Church, Fixed<S>, Signed>
        => binary(|scale: u64, number: Integer| number.shift_right_rounded(scale));

    /// An integer of scale `2s`, such as a product of two numbers of scale
    /// `s` or a sum of them, brought back to scale `s`: rounded to the
    /// nearest, and a half away from zero.
    rescale_rounded[S = 4] = "fixed_rescale_rounded": Function2<Church, Signed, Fixed<S>>
        => binary(|scale: u64, number: Integer| number.shift_right_rounded(scale));

    /// `x · y` at scale `s`, rounded to the nearest, and a half away from
    /// zero.
    multiply_rounded[S = 4] = "fixed_multiply_rounded":
        Function3<Church, Fixed<S>, Fixed<S>, Fixed<S>>
        => ternary(|scale: u64, left: Integer, right: Integer| {
            (left * right).shift_right_rounded(scale)
        });

    /// `x · y` at scale `s`, rounded down.
    multiply_floored[S = 4] = "fixed_multiply_floored":
        Function3<Church, Fixed<S>, Fixed<S>, Fixed<S>>
        => ternary(|scale: u64, left: Integer, right: Integer| {
            (left * right).shift_right_floored(scale)
        });

    /// `x / y` at scale `s`, rounded down; zero for `y = 0`.
    divide_floored[S = 4] = "fixed_divide_floored": Function3<Church, Fixed<S>, Fixed<S>, Fixed<S>>
        => ternary(|scale: u64, left: Integer, right: Integer| {
            left.shift_left(scale).divide_floored(&right).map_or_else(Integer::zero, |(quotient, _)| quotient)
        });

    /// `x / y` at scale `s`, rounded to the nearest, and a half away from
    /// zero; zero for `y = 0`.
    divide_rounded[S = 4] = "fixed_divide_rounded": Function3<Church, Fixed<S>, Fixed<S>, Fixed<S>>
        => ternary(|scale: u64, left: Integer, right: Integer| {
            left.shift_left(scale).divide_rounded(&right).unwrap_or_else(Integer::zero)
        });
}
