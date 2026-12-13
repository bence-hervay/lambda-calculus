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

use super::{FloatParts, Floating, RoundingDirection, exact};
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

/// The dot product worked out exactly and rounded once: `+0` plus the sum
/// of every `leftᵢ · rightᵢ`, as far as the shorter vector goes. The NaN
/// if any product is (a NaN, or a zero times an infinity) or if infinite
/// products of both signs meet; otherwise the infinity of the infinite
/// products if there are any; otherwise the exact sum of the finite
/// products rounded, `+0` where it is zero, as a sum from `+0` is.
#[must_use]
pub fn dot_exact<const P: usize, const W: usize>(
    left: &[Floating<P, W>],
    right: &[Floating<P, W>],
) -> Floating<P, W> {
    let mut infinite: Option<bool> = None;
    let mut finite: Vec<(bool, Natural, i64)> = Vec::new();
    for (&first, &second) in left.iter().zip(right) {
        // The class of the exact product, from its factors: a product of
        // finite numbers is finite however large, and only rounding would
        // make it an infinity.
        match (exact_value(first), exact_value(second)) {
            (Some((a, a_unit)), Some((b, b_unit))) => {
                let negative = a.is_negative() != b.is_negative();
                finite.push((negative, a.magnitude() * b.magnitude(), a_unit + b_unit));
            }
            _ => match multiply(first, second).parts() {
                FloatParts::Infinite { negative } => match infinite {
                    Some(sign) if sign != negative => return Floating::NAN,
                    _ => infinite = Some(negative),
                },
                FloatParts::NotANumber => return Floating::NAN,
                // A zero times a finite number adds nothing; a factor here
                // is not finite, so nothing else is.
                FloatParts::Zero { .. } | FloatParts::Finite { .. } => {}
            },
        }
    }
    if let Some(negative) = infinite {
        return Floating::from_parts(FloatParts::Infinite { negative }).unwrap_or(Floating::NAN);
    }
    let Some(unit) = finite.iter().map(|&(_, _, unit)| unit).min() else {
        return Floating::ZERO;
    };
    let sum: Integer = finite
        .into_iter()
        .map(|(negative, product, from)| {
            Integer::from_sign_and_magnitude(negative, product << from.abs_diff(unit))
        })
        .sum();
    if sum.is_zero() {
        return Floating::ZERO;
    }
    round(sum.is_negative(), &sum.magnitude(), unit)
}

/// The quotient. The exact quotient of two finite numbers is no finite
/// binary fraction in general, so it is cut to an integer quotient `q` of
/// at least `P + 2` bits and a remainder, and handed to [`round`] as
/// `2q + 1` if the remainder is not zero and `2q` if it is: the bit
/// appended lies below every bit that rounding keeps or looks at, and it
/// says only whether anything was cut, which is all rounding needs.
#[must_use]
pub fn divide<const P: usize, const W: usize>(
    left: Floating<P, W>,
    right: Floating<P, W>,
) -> Floating<P, W> {
    let negative = sign_bit(left) != sign_bit(right);
    let infinite = Floating::from_parts(FloatParts::Infinite { negative });
    let zero = Floating::from_parts(FloatParts::Zero { negative });
    match (left.parts(), right.parts()) {
        (FloatParts::NotANumber, _)
        | (_, FloatParts::NotANumber)
        | (FloatParts::Infinite { .. }, FloatParts::Infinite { .. })
        | (FloatParts::Zero { .. }, FloatParts::Zero { .. }) => Floating::NAN,
        (FloatParts::Infinite { .. }, _) | (_, FloatParts::Zero { .. }) => {
            infinite.unwrap_or(Floating::NAN)
        }
        (_, FloatParts::Infinite { .. }) | (FloatParts::Zero { .. }, _) => {
            zero.unwrap_or(Floating::NAN)
        }
        (FloatParts::Finite { .. }, FloatParts::Finite { .. }) => {
            let (Some((first, first_unit)), Some((second, second_unit))) =
                (exact_value(left), exact_value(right))
            else {
                unreachable!("both are finite and not zero")
            };
            let shift = P as u64 + 2 + second.magnitude().bit_length();
            let (quotient, remainder) = (first.magnitude() << shift)
                .divide(&second.magnitude())
                .expect("the divisor is not zero");
            let magnitude = (quotient << 1) + Natural::from(u64::from(!remainder.is_zero()));
            let exponent = first_unit - second_unit - shift as i64 - 1;
            round(negative, &magnitude, exponent)
        }
    }
}

/// The square root: the NaN below zero but for −0, whose root is −0. The
/// exact root is cut and marked as the quotient is in [`divide`], from the
/// integer square root of the significand moved up by an even number of
/// places, to at least `2P + 4` bits.
#[must_use]
pub fn square_root<const P: usize, const W: usize>(number: Floating<P, W>) -> Floating<P, W> {
    match number.parts() {
        FloatParts::NotANumber => Floating::NAN,
        FloatParts::Zero { .. } | FloatParts::Infinite { negative: false } => number,
        FloatParts::Infinite { negative: true } | FloatParts::Finite { negative: true, .. } => {
            Floating::NAN
        }
        FloatParts::Finite { negative: false, .. } => {
            let Some((value, unit)) = exact_value(number) else {
                unreachable!("the number is finite and not zero")
            };
            // An even unit, and as many places again as the root needs.
            let odd = unit.rem_euclid(2);
            let places = 2 * (P as i64 + 2) + odd;
            let radicand = value.magnitude() << places.unsigned_abs();
            let root = integer_square_root(&radicand);
            let exact = &root * &root == radicand;
            let magnitude = (root << 1) + Natural::from(u64::from(!exact));
            round(false, &magnitude, (unit - places) / 2 - 1)
        }
    }
}

/// The largest integer whose square is at most `number`, one bit at a
/// time from the top.
fn integer_square_root(number: &Natural) -> Natural {
    let mut root = Natural::zero();
    for place in (0..=number.bit_length() / 2).rev() {
        let candidate = &root + &(Natural::one() << place);
        if &(&candidate * &candidate) <= number {
            root = candidate;
        }
    }
    root
}

/// `number · 2^scale` (IEEE 754 scaleB, clause 5.3.3), rounded where it
/// falls among the subnormals or past the largest number.
#[must_use]
pub fn scale_b<const P: usize, const W: usize>(
    number: Floating<P, W>,
    scale: i64,
) -> Floating<P, W> {
    match number.parts() {
        FloatParts::NotANumber | FloatParts::Zero { .. } | FloatParts::Infinite { .. } => number,
        FloatParts::Finite { .. } => {
            let Some((value, unit)) = exact_value(number) else {
                unreachable!("the number is finite and not zero")
            };
            round(value.is_negative(), &value.magnitude(), unit.saturating_add(scale))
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

/// The number of an integer: its magnitude at the unit 1, rounded.
#[must_use]
pub fn from_integer<const P: usize, const W: usize>(integer: &Integer) -> Floating<P, W> {
    round(integer.is_negative(), &integer.magnitude(), 0)
}

/// The magnitude of a finite number, `significand · 2^unit`, rounded to an
/// integer in `direction` for a number of this sign: the bits below the
/// unit 1 are cut, and the integer part goes up by one or not as the
/// direction says from the first of them and the rest.
fn integer_magnitude(
    negative: bool,
    significand: &Natural,
    unit: i64,
    direction: RoundingDirection,
) -> Natural {
    if unit >= 0 {
        return significand << unit.unsigned_abs();
    }
    let cut = unit.unsigned_abs();
    let kept = significand >> cut;
    let round = significand.bit(cut - 1);
    let sticky = !significand.low_bits(cut - 1).is_zero();
    if direction.rounds_up(negative, kept.is_odd(), round, sticky) {
        kept.successor()
    } else {
        kept
    }
}

/// The integer a number rounds to in `direction`; `None` for the NaN and
/// the infinities.
#[must_use]
pub fn to_integer<const P: usize, const W: usize>(
    number: Floating<P, W>,
    direction: RoundingDirection,
) -> Option<Integer> {
    match number.parts() {
        FloatParts::Zero { .. } => Some(Integer::zero()),
        FloatParts::Infinite { .. } | FloatParts::NotANumber => None,
        FloatParts::Finite { negative, exponent, significand } => {
            let (negative, magnitude, unit) = exact::<P, W>(negative, exponent, significand);
            let magnitude = integer_magnitude(negative, &magnitude, unit, direction);
            Some(Integer::from_sign_and_magnitude(negative, magnitude))
        }
    }
}

/// A number rounded to an integer in `direction`, as a number of its
/// format: the zero of its sign where nothing is left.
#[must_use]
pub fn round_to_integral<const P: usize, const W: usize>(
    number: Floating<P, W>,
    direction: RoundingDirection,
) -> Floating<P, W> {
    match number.parts() {
        FloatParts::Zero { .. } | FloatParts::Infinite { .. } | FloatParts::NotANumber => number,
        FloatParts::Finite { negative, exponent, significand } => {
            let (negative, magnitude, unit) = exact::<P, W>(negative, exponent, significand);
            let magnitude = integer_magnitude(negative, &magnitude, unit, direction);
            if magnitude.is_zero() {
                Floating::from_parts(FloatParts::Zero { negative }).unwrap_or(Floating::NAN)
            } else {
                round(negative, &magnitude, 0)
            }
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
