//! Floats for the tests: the values where arithmetic changes its
//! behaviour, and generators of numbers built to be hard.

use proptest::prelude::*;

use super::{FloatParts, Floating};
use crate::number::{Integer, Natural};

/// The number with these parts, which the caller has made valid.
fn finite<const P: usize, const W: usize>(
    negative: bool,
    exponent: u64,
    significand: u64,
) -> Floating<P, W> {
    Floating::from_parts(FloatParts::Finite { negative, exponent, significand })
        .expect("the parts were made for the format")
}

/// The numbers where arithmetic changes its behaviour, each with both
/// signs: zero, the smallest and the largest subnormal, the smallest
/// normal, one and its neighbours, powers of two and their neighbours
/// across the range, the largest finite number, infinity, and the NaN once.
pub(crate) fn special_values<const P: usize, const W: usize>() -> Vec<Floating<P, W>> {
    let top = 1_u64 << (P - 1);
    let all_ones = (1_u64 << P) - 1;
    let largest = Floating::<P, W>::LARGEST_EXPONENT;
    let middle = largest / 2;
    let mut positive = vec![
        Floating::ZERO,
        Floating::MIN_SUBNORMAL,
        finite(false, 0, top - 1),
        Floating::MIN_POSITIVE,
        finite(false, 0, top + 1),
        Floating::ONE,
        finite(false, middle, top + 1),
        finite(false, middle - 1, all_ones),
        finite(false, middle, top | top >> 1),
        finite(false, 1, top),
        finite(false, largest, top),
        finite(false, largest - 1, all_ones),
        Floating::MAX,
        Floating::INFINITY,
    ];
    let mut values: Vec<Floating<P, W>> = positive.iter().map(|value| value.negate()).collect();
    values.append(&mut positive);
    values.push(Floating::NAN);
    values
}

/// The numbers where rounding to an integer changes its behaviour, each
/// with both signs: the quarters up to ten, the halves among them the
/// ties; the numbers around `2^(P−1)`, the first binade without a
/// fraction, and around `2^P`, past the largest integer the format holds
/// with all its neighbours, at a few units around one; and the
/// [special values](special_values), with the subnormals and both zeros.
pub(crate) fn integral_boundaries<const P: usize, const W: usize>() -> Vec<Floating<P, W>> {
    let mut positive: Vec<Floating<P, W>> = (0..=40_u64)
        .map(|quarters| super::specification::round(false, &Natural::from(quarters), -2))
        .collect();
    let top = 1_u64 << P;
    for unit in -3..=2_i64 {
        for step in 0..4 {
            for significand in [top - 1 - step, top / 2 + step] {
                positive.push(super::specification::round(
                    false,
                    &Natural::from(significand),
                    unit,
                ));
            }
        }
    }
    let mut values: Vec<Floating<P, W>> = positive.iter().map(|value| value.negate()).collect();
    values.append(&mut positive);
    values.extend(special_values::<P, W>());
    values
}

/// Integers where a conversion to a float changes its behaviour, each
/// with both signs: zero, every power of two up to past the precision and
/// its neighbours, the largest integer the format holds with all its
/// neighbours and the first it does not, `2^P + 1`, the ties above it,
/// and integers past the largest number.
pub(crate) fn integer_boundaries<const P: usize, const W: usize>() -> Vec<Integer> {
    let mut magnitudes = vec![Natural::zero()];
    for power in 0..(P as u64 + 4) {
        let base = Natural::one() << power;
        magnitudes.push(base.clone());
        magnitudes.push(base.successor());
        if power > 0 {
            magnitudes.push(base.predecessor());
        }
    }
    let top = Natural::one() << P as u64;
    for step in 0..8_u64 {
        magnitudes.push(&(&top << 1) + &Natural::from(step));
        magnitudes.push(&(&top << 2) + &Natural::from(2 * step));
    }
    let largest = Floating::<P, W>::MAX.to_integer(super::RoundingDirection::TowardZero);
    let largest = largest.expect("the largest number is finite").magnitude();
    let unit_of_largest = Natural::one() << (largest.bit_length() - P as u64);
    let half_unit = &unit_of_largest >> 1;
    magnitudes.push(largest.clone());
    magnitudes.push(&largest + &half_unit.predecessor());
    magnitudes.push(&largest + &half_unit);
    magnitudes.push(&largest + &unit_of_largest);
    magnitudes.push(&largest << 3);
    let mut values: Vec<Integer> =
        magnitudes.iter().map(|m| Integer::from_sign_and_magnitude(true, m.clone())).collect();
    values.extend(magnitudes.into_iter().map(Integer::from));
    values
}

/// Any bit pattern of the format.
pub(crate) fn any_bits<const P: usize, const W: usize>() -> impl Strategy<Value = Floating<P, W>> {
    let width = Floating::<P, W>::WIDTH;
    let mask = if width == 64 { u64::MAX } else { (1 << width) - 1 };
    any::<u64>().prop_map(move |bits| {
        Floating::from_bits(bits & mask).expect("the pattern was cut to the width")
    })
}

/// Significands that make carries, ties and cancellation likely: a power
/// of two and its neighbours, all ones, a one at both ends, and random
/// bits.
fn significand<const P: usize>() -> impl Strategy<Value = u64> {
    let top = 1_u64 << (P - 1);
    let all_ones = (1_u64 << P) - 1;
    prop_oneof![
        Just(top),
        Just(top + 1),
        Just(all_ones),
        Just(all_ones - 1),
        (0..P as u32 - 1).prop_map(move |position| top | 1 << position),
        (0..P as u32).prop_map(move |shift| (all_ones >> shift) | top),
        any::<u64>().prop_map(move |bits| (bits & (top - 1)) | top),
    ]
}

/// Finite numbers built to be hard: significands of
/// [few patterns](significand) at exponents near the subnormals, near one
/// and near the largest, of either sign, and subnormals.
pub(crate) fn hard<const P: usize, const W: usize>() -> impl Strategy<Value = Floating<P, W>> {
    let largest = Floating::<P, W>::LARGEST_EXPONENT;
    let middle = largest / 2;
    let exponent =
        prop_oneof![0..4_u64, (middle - 4)..(middle + 4), (largest - 3)..=largest, 0..=largest,];
    let normal = (any::<bool>(), exponent, significand::<P>()).prop_map(
        |(negative, exponent, significand)| finite::<P, W>(negative, exponent, significand),
    );
    let subnormal = (any::<bool>(), 1_u64..(1 << (P - 1)))
        .prop_map(|(negative, significand)| finite::<P, W>(negative, 0, significand));
    prop_oneof![4 => normal, 1 => subnormal]
}

/// A pair of hard numbers whose exponents differ by little, so that their
/// sum is not simply the larger: aligned, cancelling, carrying, or with the
/// smaller just below the larger's last place.
pub(crate) fn close_pairs<const P: usize, const W: usize>()
-> impl Strategy<Value = (Floating<P, W>, Floating<P, W>)> {
    let largest = Floating::<P, W>::LARGEST_EXPONENT;
    (hard::<P, W>(), 0..(P as u64 + 4), any::<bool>(), significand::<P>()).prop_map(
        move |(first, distance, negative, significand)| {
            let exponent = match first.parts() {
                FloatParts::Finite { exponent, .. } => exponent,
                FloatParts::Zero { .. } | FloatParts::Infinite { .. } | FloatParts::NotANumber => 0,
            };
            let other = exponent.saturating_sub(distance).min(largest);
            (first, finite(negative, other, significand))
        },
    )
}

/// The host's result as a binary32 number, its NaN made the one NaN.
pub(crate) const fn host32(value: f32) -> Floating<24, 8> {
    Floating::from_f32(value)
}

/// The host's result as a binary64 number, its NaN made the one NaN.
pub(crate) const fn host64(value: f64) -> Floating<53, 11> {
    Floating::from_f64(value)
}
