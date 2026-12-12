//! Arithmetic on binary numerals beyond adding and multiplying:
//! subtraction in three forms, division with remainder, powers, the
//! greatest common divisor, the minimum and the maximum, and the square
//! root rounded down.
//!
//! Subtraction is written in continuation-passing style
//! ([`subtract_or`](BinaryArithmetic::subtract_or)): whether `a - b` is
//! negative is known only after the last bit, so the bits of the difference
//! go to a continuation that builds them once the answer is known. The
//! other two forms and the division are built on it. See the
//! [laws](crate::cost::law) of the group for how their costs grow.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::Natural;
use crate::reference::ReferenceOverflow;
use crate::reference::native::{binary, ternary, unary};
use crate::typed::number::Binary;
use crate::typed::{Function, Function2, NativeFunction, Optional, Pair};

/// The largest power whose reference is computed, in bits: past it the
/// reference reports an overflow instead of filling memory.
const LARGEST_POWER_BITS: u64 = 1 << 20;

component_group! {
    /// Subtraction, division, powers, divisors and square roots of binary
    /// numerals.
    pub struct BinaryArithmetic {
        family: "natural",
        group: "binary_arithmetic",
        names: Naming::Prefixed(&["binary"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `binary_subtract_or a b found otherwise`: `found (a - b)` if `b` is
    /// at most `a`, and `otherwise` if it is not. The form to branch on,
    /// which builds neither an optional nor a zero.
    subtract_or<A = Binary> = "binary_subtract_or":
        Function2<Binary, Binary, Function2<Function<Binary, A>, A, A>>
        => ternary(|left: Natural, right: Natural, found: NativeFunction<Binary, A>| {
            let chosen: NativeFunction<A, A> = match left.checked_subtract(&right) {
                Some(difference) => unary(move |_otherwise: A::Value| found(difference.clone())),
                None => unary(|otherwise: A::Value| otherwise),
            };
            chosen
        });

    /// `a - b`, or zero if `b` is the greater: subtraction that stops at
    /// zero, as the predecessor does.
    subtract = "binary_subtract": Function2<Binary, Binary, Binary> => binary(
        |left: Natural, right: Natural| left.saturating_subtract(&right),
    );

    /// `some (a - b)`, or `none` if `b` is the greater.
    subtract_checked = "binary_subtract_checked": Function2<Binary, Binary, Optional<Binary>>
        => binary(|left: Natural, right: Natural| left.checked_subtract(&right));

    /// The quotient and the remainder, as a pair: `pair (a / b) (a mod b)`.
    /// Dividing by zero gives `pair 0 a`, so that `a = b q + m` always
    /// holds.
    divide = "binary_divide": Function2<Binary, Binary, Pair<Binary, Binary>> => binary(
        |left: Natural, right: Natural| {
            left.divide(&right).unwrap_or_else(|| (Natural::zero(), left.clone()))
        },
    );

    /// The quotient, rounded down; zero for a divisor of zero.
    quotient = "binary_quotient": Function2<Binary, Binary, Binary> => binary(
        |left: Natural, right: Natural| left.divide(&right).map_or_else(Natural::zero, |(quotient, _)| quotient),
    );

    /// The remainder; the number itself for a divisor of zero.
    remainder = "binary_remainder": Function2<Binary, Binary, Binary> => binary(
        |left: Natural, right: Natural| left.divide(&right).map_or(left, |(_, remainder)| remainder),
    );

    /// `a` to the power `n`, by repeated squaring; zero to the power zero
    /// is one.
    power = "binary_power": Function2<Binary, Binary, Binary> => binary(
        |base: Natural, exponent: Natural| {
            base.bounded_power(&exponent, LARGEST_POWER_BITS)
                .ok_or(ReferenceOverflow { native_type: "Natural below 2^(2^20)" })
        },
    );

    /// The greatest common divisor, by Euclid's algorithm. That of a number
    /// and zero is the number.
    greatest_common_divisor = "binary_greatest_common_divisor": Function2<Binary, Binary, Binary>
        => binary(|left: Natural, right: Natural| left.greatest_common_divisor(&right));

    /// The smaller of two numbers.
    minimum = "binary_minimum": Function2<Binary, Binary, Binary> => binary(
        |left: Natural, right: Natural| left.min(right),
    );

    /// The larger of two numbers.
    maximum = "binary_maximum": Function2<Binary, Binary, Binary> => binary(
        |left: Natural, right: Natural| left.max(right),
    );
    /// The square root, rounded down: the largest `r` with `r² ≤ v`, a bit
    /// of `r` for every two bits of `v`, each found by a trial subtraction.
    square_root = "binary_square_root": Function<Binary, Binary> => unary(
        |v: Natural| v.square_root(),
    );
    /// The square root rounded down and the remainder, as a pair:
    /// `pair r (v − r²)`, so that the remainder says whether the root is
    /// exact.
    square_root_and_remainder = "binary_square_root_and_remainder":
        Function<Binary, Pair<Binary, Binary>> => unary(|v: Natural| {
            let root = v.square_root();
            let remainder = v.saturating_subtract(&(&root * &root));
            (root, remainder)
        });
}
