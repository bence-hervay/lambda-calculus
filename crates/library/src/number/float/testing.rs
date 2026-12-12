//! Floats for the tests: the values where arithmetic changes its
//! behaviour, and generators of numbers built to be hard.

use proptest::prelude::*;

use super::{FloatParts, Floating};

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
