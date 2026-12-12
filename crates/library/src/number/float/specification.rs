//! The specification of float arithmetic: the exact result, rounded once.
//!
//! Every operation works out its result exactly, as an integer times a
//! power of two in numbers of any size, and hands it to [`round`], which
//! is the rule of IEEE 754 (clause 4.3.1, round to nearest, ties to even,
//! with gradual underflow and overflow to infinity) written out for one
//! integer: keep the `P` most significant bits, or fewer where that would
//! put the unit below the subnormals', and look at what is dropped.
//!
//! Nothing here is fast or clever. It is the meaning of "correctly rounded"
//! for every format, is checked against the host's `f32` and `f64` on
//! binary32 and binary64, and is the reference of the terms on every
//! format.

use super::{FloatParts, Floating, exact};
use crate::number::{Integer, Natural};

/// `±magnitude · 2^exponent`, rounded to the nearest number of the format,
/// ties to the even significand. A result beyond the largest finite
/// number is an infinity, and one that rounds to zero keeps its sign.
#[must_use]
pub fn round<const P: usize, const W: usize>(
    negative: bool,
    magnitude: &Natural,
    exponent: i64,
) -> Floating<P, W> {
    let zero = Floating::from_parts(FloatParts::Zero { negative });
    if magnitude.is_zero() {
        return zero.unwrap_or(Floating::NAN);
    }
    let length = i64::try_from(magnitude.bit_length()).unwrap_or(i64::MAX);
    // The unit of the result: that of the P most significant bits, but
    // never below the unit of the subnormals.
    let unit = exponent
        .saturating_add(length)
        .saturating_sub(i64::from(Floating::<P, W>::PRECISION))
        .max(Floating::<P, W>::LOWEST_UNIT);
    let mut significand = if unit <= exponent {
        magnitude << exponent.abs_diff(unit)
    } else {
        let dropped = unit.abs_diff(exponent);
        let kept = magnitude >> dropped;
        let remainder = magnitude.low_bits(dropped);
        let half = Natural::one() << (dropped - 1);
        let up = remainder > half || (remainder == half && kept.is_odd());
        if up { kept.successor() } else { kept }
    };
    let mut unit = unit;
    // Rounding up a significand of all ones carries out of the precision.
    if significand.bit_length() > u64::from(Floating::<P, W>::PRECISION) {
        significand = significand >> 1;
        unit += 1;
    }
    if significand.is_zero() {
        return zero.unwrap_or(Floating::NAN);
    }
    let largest = Floating::<P, W>::LOWEST_UNIT + Floating::<P, W>::LARGEST_EXPONENT as i64;
    if unit > largest {
        return Floating::from_parts(FloatParts::Infinite { negative }).unwrap_or(Floating::NAN);
    }
    let parts = FloatParts::Finite {
        negative,
        exponent: unit.abs_diff(Floating::<P, W>::LOWEST_UNIT),
        significand: u64::try_from(&significand).unwrap_or(u64::MAX),
    };
    Floating::from_parts(parts).unwrap_or(Floating::NAN)
}

/// The exact value of a finite number as an integer and the power of two
/// of its unit; `None` for zero, the infinities and the NaN.
fn exact_value<const P: usize, const W: usize>(number: Floating<P, W>) -> Option<(Integer, i64)> {
    match number.parts() {
        FloatParts::Finite { negative, exponent, significand } => {
            let (negative, magnitude, unit) = exact::<P, W>(negative, exponent, significand);
            Some((Integer::from_sign_and_magnitude(negative, magnitude), unit))
        }
        FloatParts::Zero { .. } | FloatParts::Infinite { .. } | FloatParts::NotANumber => None,
    }
}

/// The sum.
#[must_use]
pub fn add<const P: usize, const W: usize>(
    left: Floating<P, W>,
    right: Floating<P, W>,
) -> Floating<P, W> {
    match (left.parts(), right.parts()) {
        (FloatParts::NotANumber, _) | (_, FloatParts::NotANumber) => Floating::NAN,
        (FloatParts::Infinite { negative: first }, FloatParts::Infinite { negative: second }) => {
            if first == second {
                left
            } else {
                Floating::NAN
            }
        }
        (FloatParts::Infinite { .. }, _) => left,
        (_, FloatParts::Infinite { .. }) => right,
        (FloatParts::Zero { negative: first }, FloatParts::Zero { negative: second }) => {
            // Only two negative zeros sum to −0.
            if first && second { Floating::NEGATIVE_ZERO } else { Floating::ZERO }
        }
        (FloatParts::Zero { .. }, _) => right,
        (_, FloatParts::Zero { .. }) => left,
        (FloatParts::Finite { .. }, FloatParts::Finite { .. }) => {
            let (Some((first, first_unit)), Some((second, second_unit))) =
                (exact_value(left), exact_value(right))
            else {
                unreachable!("both are finite and not zero")
            };
            let unit = first_unit.min(second_unit);
            let aligned = |value: Integer, from: i64| {
                let magnitude = value.magnitude() << from.abs_diff(unit);
                Integer::from_sign_and_magnitude(value.is_negative(), magnitude)
            };
            let sum = aligned(first, first_unit) + aligned(second, second_unit);
            // An exact zero is +0 when rounding to the nearest.
            round(sum.is_negative(), &sum.magnitude(), unit)
        }
    }
}

/// The product.
#[must_use]
pub fn multiply<const P: usize, const W: usize>(
    left: Floating<P, W>,
    right: Floating<P, W>,
) -> Floating<P, W> {
    let negative = sign_bit(left) != sign_bit(right);
    match (left.parts(), right.parts()) {
        (FloatParts::NotANumber, _) | (_, FloatParts::NotANumber) => Floating::NAN,
        (FloatParts::Infinite { .. }, FloatParts::Zero { .. })
        | (FloatParts::Zero { .. }, FloatParts::Infinite { .. }) => Floating::NAN,
        (FloatParts::Infinite { .. }, _) | (_, FloatParts::Infinite { .. }) => {
            Floating::from_parts(FloatParts::Infinite { negative }).unwrap_or(Floating::NAN)
        }
        (FloatParts::Zero { .. }, _) | (_, FloatParts::Zero { .. }) => {
            Floating::from_parts(FloatParts::Zero { negative }).unwrap_or(Floating::NAN)
        }
        (FloatParts::Finite { .. }, FloatParts::Finite { .. }) => {
            let (Some((first, first_unit)), Some((second, second_unit))) =
                (exact_value(left), exact_value(right))
            else {
                unreachable!("both are finite and not zero")
            };
            let product = first.magnitude() * second.magnitude();
            round(negative, &product, first_unit + second_unit)
        }
    }
}

/// The number in another format, rounded if it has no exact counterpart
/// there.
#[must_use]
pub fn convert<const P: usize, const W: usize, const Q: usize, const V: usize>(
    number: Floating<P, W>,
) -> Floating<Q, V> {
    match number.parts() {
        FloatParts::Zero { negative } => {
            Floating::from_parts(FloatParts::Zero { negative }).unwrap_or(Floating::NAN)
        }
        FloatParts::Infinite { negative } => {
            Floating::from_parts(FloatParts::Infinite { negative }).unwrap_or(Floating::NAN)
        }
        FloatParts::NotANumber => Floating::NAN,
        FloatParts::Finite { negative, exponent, significand } => {
            let (negative, magnitude, unit) = exact::<P, W>(negative, exponent, significand);
            round(negative, &magnitude, unit)
        }
    }
}

/// Whether the sign bit is set; the NaN's is not.
const fn sign_bit<const P: usize, const W: usize>(number: Floating<P, W>) -> bool {
    match number.parts() {
        FloatParts::Zero { negative }
        | FloatParts::Finite { negative, .. }
        | FloatParts::Infinite { negative } => negative,
        FloatParts::NotANumber => false,
    }
}
