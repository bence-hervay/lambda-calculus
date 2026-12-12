use proptest::prelude::*;

use super::testing::{any_bits, close_pairs, hard, host32, host64, special_values};
use super::{FloatDefect, FloatParts, Floating, specification};
use crate::number::{DoesNotFit, Natural};

type Single = Floating<24, 8>;
type Double = Floating<53, 11>;
type Half = Floating<11, 5>;
type Brain = Floating<8, 8>;

/// Checks the specification's sum, difference and product against the
/// host's on binary32.
fn agrees_with_f32(left: Single, right: Single) -> Result<(), TestCaseError> {
    let (first, second) = (left.to_f32(), right.to_f32());
    prop_assert_eq!(left + right, host32(first + second), "{:?} + {:?}", left, right);
    prop_assert_eq!(left - right, host32(first - second), "{:?} - {:?}", left, right);
    prop_assert_eq!(left * right, host32(first * second), "{:?} × {:?}", left, right);
    prop_assert_eq!(left / right, host32(first / second), "{:?} / {:?}", left, right);
    prop_assert_eq!(left.square_root(), host32(first.sqrt()), "√{:?}", left);
    prop_assert_eq!(left.compare(right), first.partial_cmp(&second), "{:?} ? {:?}", left, right);
    prop_assert_eq!(
        left.total_compare(right),
        first.total_cmp(&second),
        "{:?} ? {:?}",
        left,
        right
    );
    if left.compare(right) != Some(std::cmp::Ordering::Equal) {
        // Where the two are equal the host may give either: two zeros.
        prop_assert_eq!(left.minimum_number(right), host32(first.min(second)));
        prop_assert_eq!(left.maximum_number(right), host32(first.max(second)));
    }
    Ok(())
}

/// The same on binary64.
fn agrees_with_f64(left: Double, right: Double) -> Result<(), TestCaseError> {
    let (first, second) = (f64::from_bits(left.to_bits()), f64::from_bits(right.to_bits()));
    prop_assert_eq!(left + right, host64(first + second), "{:?} + {:?}", left, right);
    prop_assert_eq!(left - right, host64(first - second), "{:?} - {:?}", left, right);
    prop_assert_eq!(left * right, host64(first * second), "{:?} × {:?}", left, right);
    prop_assert_eq!(left / right, host64(first / second), "{:?} / {:?}", left, right);
    prop_assert_eq!(left.square_root(), host64(first.sqrt()), "√{:?}", left);
    prop_assert_eq!(left.compare(right), first.partial_cmp(&second), "{:?} ? {:?}", left, right);
    prop_assert_eq!(
        left.total_compare(right),
        first.total_cmp(&second),
        "{:?} ? {:?}",
        left,
        right
    );
    Ok(())
}

#[test]
fn the_constants_have_the_patterns_of_the_standard() {
    assert_eq!(Single::NAN.to_bits(), 0x7FC0_0000);
    assert_eq!(Single::INFINITY.to_bits(), f32::INFINITY.to_bits().into());
    assert_eq!(Single::NEGATIVE_INFINITY.to_bits(), f32::NEG_INFINITY.to_bits().into());
    assert_eq!(Single::ONE.to_f32(), 1.0);
    assert_eq!(Single::MAX.to_f32(), f32::MAX);
    assert_eq!(Single::MIN_POSITIVE.to_f32(), f32::MIN_POSITIVE);
    assert_eq!(Single::MIN_SUBNORMAL.to_f32(), f32::from_bits(1));
    assert_eq!(Single::NEGATIVE_ZERO.to_bits(), (-0.0_f32).to_bits().into());
    assert_eq!(Single::LOWEST_UNIT, -149);
    assert_eq!(Single::LARGEST_EXPONENT, 253);
    assert_eq!(Double::NAN.to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(Double::MAX.to_f64(), f64::MAX);
    assert_eq!(Double::MIN_SUBNORMAL.to_f64(), f64::from_bits(1));
    assert_eq!(Double::LOWEST_UNIT, -1074);
    assert_eq!(Half::NAN.to_bits(), 0x7E00);
    assert_eq!(Half::MAX.to_f64(), 65504.0);
    assert_eq!(Half::MIN_SUBNORMAL.to_f64(), 2.0_f64.powi(-24));
    assert_eq!(Brain::NAN.to_bits(), 0x7FC0);
    assert_eq!(Brain::ONE.to_bits(), 0x3F80);
    assert_eq!(Brain::MAX.to_f64(), f64::from(f32::from_bits(0x7F7F_0000)));
    for name in [Single::NAME, Double::NAME, Half::NAME, Brain::NAME] {
        assert!(name.contains("16") || name.contains("32") || name.contains("64"));
    }
}

#[test]
fn a_pattern_wider_than_the_format_is_refused_and_every_nan_is_one() {
    assert_eq!(
        Single::from_bits(1 << 32),
        Err(DoesNotFit { target: "binary32", bit_length: 33, negative: false })
    );
    assert_eq!(
        Half::from_bits(0x1_0000).unwrap_err().to_string(),
        "a number of 17 bit(s) does not fit binary16"
    );
    assert!(Double::from_bits(u64::MAX).is_ok());
    for nan in [0x7F80_0001, 0xFF80_0001, 0x7FFF_FFFF, 0xFFC0_0000, 0x7FC0_0000] {
        assert_eq!(Single::from_bits(nan), Ok(Single::NAN), "{nan:#x}");
    }
    assert_eq!(Single::NAN.negate(), Single::NAN);
    assert_eq!(Single::NAN.absolute(), Single::NAN);
}

#[test]
fn parts_break_down_every_kind_of_number_and_build_it_again() {
    assert_eq!(Single::from_f32(-0.0).parts(), FloatParts::Zero { negative: true });
    assert_eq!(
        Single::MIN_SUBNORMAL.parts(),
        FloatParts::Finite { negative: false, exponent: 0, significand: 1 }
    );
    assert_eq!(
        Single::MIN_POSITIVE.parts(),
        FloatParts::Finite { negative: false, exponent: 0, significand: 1 << 23 }
    );
    assert_eq!(
        Single::from_f32(-2.0).parts(),
        FloatParts::Finite { negative: true, exponent: 127, significand: 1 << 23 }
    );
    assert_eq!(Single::NEGATIVE_INFINITY.parts(), FloatParts::Infinite { negative: true });
    assert_eq!(Single::NAN.parts(), FloatParts::NotANumber);
    for bits in [0_u64, 1, 0x7F_FFFF, 0x80_0000, 0x3F80_0000, 0x7F7F_FFFF, 0xFF80_0000] {
        let number = Single::from_bits(bits).unwrap();
        assert_eq!(Single::from_parts(number.parts()), Ok(number));
    }
}

#[test]
fn parts_that_break_the_format_are_refused_and_say_why() {
    let finite =
        |exponent, significand| FloatParts::Finite { negative: false, exponent, significand };
    assert_eq!(
        Single::from_parts(finite(254, 1 << 23)),
        Err(FloatDefect::ExponentTooLarge { exponent: 254, largest: 253 })
    );
    assert_eq!(Single::from_parts(finite(3, 0)), Err(FloatDefect::SignificandZero));
    assert_eq!(
        Single::from_parts(finite(3, 1 << 24)),
        Err(FloatDefect::SignificandTooWide { bits: 25, precision: 24 })
    );
    assert_eq!(
        Single::from_parts(finite(3, 1 << 22)),
        Err(FloatDefect::NotNormalized { bits: 23, precision: 24 })
    );
    let defects = [
        FloatDefect::ExponentTooLarge { exponent: 254, largest: 253 },
        FloatDefect::SignificandTooWide { bits: 25, precision: 24 },
        FloatDefect::SignificandZero,
        FloatDefect::NotNormalized { bits: 23, precision: 24 },
        FloatDefect::OtherFormat { precision: 53, exponent_width: 11 },
    ];
    let messages: std::collections::HashSet<String> =
        defects.iter().map(ToString::to_string).collect();
    assert_eq!(messages.len(), defects.len());
}

#[test]
fn rounding_goes_to_the_nearest_and_a_tie_to_the_even_significand() {
    let round = |magnitude: u64, exponent| {
        specification::round::<24, 8>(false, &Natural::from(magnitude), exponent).to_f32()
    };
    // 2^24 + 1 is a tie between 2^24 and 2^24 + 2: to the even one.
    assert_eq!(round((1 << 24) + 1, 0), 16_777_216.0);
    assert_eq!(round((1 << 24) + 3, 0), 16_777_220.0);
    // One unit either side of a tie goes to the nearer.
    assert_eq!(round((1 << 25) + 3, 0), 33_554_436.0);
    assert_eq!(round((1 << 25) + 5, 0), 33_554_436.0);
    // Half the smallest subnormal is a tie with zero; a little more is not.
    assert_eq!(round(1, -150), 0.0);
    assert_eq!(round(3, -151), f32::from_bits(1));
    // All ones rounded up carries into the next power of two, and past the
    // largest finite number into infinity.
    assert_eq!(round((1 << 25) - 1, 0), 33_554_432.0);
    assert_eq!(round((1 << 25) - 1, 103), f32::INFINITY);
    assert_eq!(round((1 << 24) - 1, 104), f32::MAX);
    assert_eq!(
        specification::round::<24, 8>(true, &Natural::zero(), 5),
        Single::NEGATIVE_ZERO,
        "an exact zero keeps the sign it is given"
    );
}

#[test]
fn the_specification_agrees_with_the_host_on_every_pair_of_special_values() {
    for left in special_values::<24, 8>() {
        for right in special_values::<24, 8>() {
            agrees_with_f32(left, right).unwrap();
        }
    }
    for left in special_values::<53, 11>() {
        for right in special_values::<53, 11>() {
            agrees_with_f64(left, right).unwrap();
        }
    }
}

#[test]
fn conversions_between_formats_round_as_the_host_does() {
    for value in special_values::<53, 11>() {
        let narrowed: Single = specification::convert(value);
        assert_eq!(narrowed, host32(f64::from_bits(value.to_bits()) as f32), "{value:?}");
    }
    for value in special_values::<24, 8>() {
        let widened: Double = specification::convert(value);
        assert_eq!(widened, host64(f64::from(value.to_f32())), "{value:?}");
        assert_eq!(value.to_f64().to_bits(), f64::from(value.to_f32()).to_bits());
    }
}

#[test]
fn the_smaller_and_the_larger_put_negative_zero_first_and_differ_on_the_nan() {
    let (zero, negative_zero, one, nan) =
        (Single::ZERO, Single::NEGATIVE_ZERO, Single::ONE, Single::NAN);
    for (left, right) in [(zero, negative_zero), (negative_zero, zero)] {
        assert_eq!(left.minimum(right), negative_zero);
        assert_eq!(left.minimum_number(right), negative_zero);
        assert_eq!(left.maximum(right), zero);
        assert_eq!(left.maximum_number(right), zero);
    }
    for (left, right) in [(one, nan), (nan, one)] {
        assert_eq!(left.minimum(right), nan);
        assert_eq!(left.maximum(right), nan);
        assert_eq!(left.minimum_number(right), one);
        assert_eq!(left.maximum_number(right), one);
    }
    assert_eq!(nan.minimum_number(nan), nan);
    assert_eq!(nan.compare(nan), None);
    assert_eq!(nan.total_compare(nan), std::cmp::Ordering::Equal);
    assert_eq!(zero.compare(negative_zero), Some(std::cmp::Ordering::Equal));
}

#[test]
fn the_values_print_with_their_patterns() {
    assert_eq!(format!("{:?}", Single::ONE), "0x3f800000 (1.0)");
    assert_eq!(format!("{:?}", Half::NAN), "0x7e00 (NaN)");
    assert_eq!(Brain::from_bits(0xC0C0).unwrap().to_string(), "-6");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    #[test]
    fn the_specification_agrees_with_the_host_on_random_patterns(
        left in any_bits::<24, 8>(),
        right in any_bits::<24, 8>(),
        wide_left in any_bits::<53, 11>(),
        wide_right in any_bits::<53, 11>(),
    ) {
        agrees_with_f32(left, right)?;
        agrees_with_f64(wide_left, wide_right)?;
    }

    #[test]
    fn the_specification_agrees_with_the_host_on_hard_numbers(
        left in hard::<24, 8>(),
        right in hard::<24, 8>(),
        wide_left in hard::<53, 11>(),
        wide_right in hard::<53, 11>(),
    ) {
        agrees_with_f32(left, right)?;
        agrees_with_f64(wide_left, wide_right)?;
    }

    #[test]
    fn the_specification_agrees_with_the_host_on_close_numbers(
        (left, right) in close_pairs::<24, 8>(),
        (wide_left, wide_right) in close_pairs::<53, 11>(),
    ) {
        agrees_with_f32(left, right)?;
        agrees_with_f32(right, left)?;
        agrees_with_f64(wide_left, wide_right)?;
    }
}
