use proptest::prelude::*;

use super::{TABLE, exp};
use crate::number::float::Floating;
use crate::number::float::exponential::correct;
use crate::number::float::testing::any_bits;

type Double = Floating<53, 11>;

#[test]
fn every_entry_of_the_table_is_the_nearest_number_to_its_power_of_two() {
    for (j, &bits) in TABLE.iter().enumerate() {
        let nearest = correct::power_of_two::<53, 11>(j as u64, TABLE.len() as u64);
        assert_eq!(Double::from_bits(bits), Ok(nearest), "entry {j}: {bits:#018x}");
    }
}

#[test]
fn the_edges_give_what_the_standard_asks() {
    let number = Double::from_f64;
    assert_eq!(exp(Double::ZERO), Double::ONE);
    assert_eq!(exp(Double::NEGATIVE_ZERO), Double::ONE);
    assert_eq!(exp(Double::INFINITY), Double::INFINITY);
    assert_eq!(exp(Double::NEGATIVE_INFINITY), Double::ZERO);
    assert_eq!(exp(Double::NAN), Double::NAN);
    assert_eq!(exp(number(1024.0)), Double::INFINITY);
    assert_eq!(exp(number(-1024.0)), Double::ZERO);
    assert_eq!(exp(number(710.0)), Double::INFINITY);
    assert_eq!(exp(number(-746.0)), Double::ZERO);
    assert_eq!(exp(number(1.0e-300)), Double::ONE);
    assert_eq!(exp(number(-1.0e-300)), Double::ONE);
    assert_eq!(exp(Double::MAX), Double::INFINITY);
    assert_eq!(exp(-Double::MAX), Double::ZERO);
}

/// The distance between two numbers of the same sign, in units in the
/// last place: how many numbers lie between them, plus one.
fn units_apart(first: Double, second: Double) -> u64 {
    first.to_bits().abs_diff(second.to_bits())
}

/// Checks the exponential of `x` against the correctly rounded one.
fn within_a_unit(x: Double) -> Result<(), TestCaseError> {
    let ours = exp(x);
    let correct = correct::exp(x);
    prop_assert!(units_apart(ours, correct) <= 1, "e^{x:?}: {ours:?} against {correct:?}");
    Ok(())
}

/// `count` numbers on either side of `centre`, and `centre`.
fn around(centre: f64, count: u64) -> impl Iterator<Item = Double> {
    let bits = centre.to_bits();
    (bits - count..=bits + count).map(|bits| Double::from_f64(f64::from_bits(bits)))
}

#[test]
fn the_exponential_is_within_a_unit_where_it_overflows_and_underflows() {
    // ln of the largest number; ln 2^−1022, below which the result is
    // subnormal; ln 2^−1074, the smallest subnormal; and ln 2^−1075, half
    // of it, below which the result is +0.
    let thresholds = [709.782_712_893_384, -708.396_418_532_264_1, -744.440_071_921_381_2];
    for centre in thresholds.into_iter().chain([-745.133_219_101_941_1]) {
        for x in around(centre, 300) {
            within_a_unit(x).unwrap();
        }
    }
    // Subnormal results all the way down.
    for step in 0..400 {
        within_a_unit(Double::from_f64(-708.4 - f64::from(step) * 0.0918)).unwrap();
    }
}

#[test]
fn the_exponential_of_a_tiny_argument_is_within_a_unit() {
    for exponent in 0..=1074 {
        let power = Double::from_bits(1).unwrap().scale_b(exponent);
        let above = Double::from_bits(power.to_bits() + 1).unwrap();
        for x in [power, -power, above, -above] {
            within_a_unit(x).unwrap();
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::with_cases(20_000) })]

    #[test]
    fn the_exponential_is_within_a_unit_of_the_correctly_rounded_one(x in -746.0_f64..710.0) {
        within_a_unit(Double::from_f64(x))?;
    }

    #[test]
    fn the_exponential_of_a_softmax_argument_is_within_a_unit(x in -40.0_f64..=0.0) {
        within_a_unit(Double::from_f64(x))?;
    }

    #[test]
    fn the_exponential_is_within_a_unit_where_the_table_changes(
        k in -1_500_000_i64..1_450_000,
        nudge in -4_i64..=4,
    ) {
        // Halfway between two multiples of ln2/2048, where z rounds to
        // either neighbour.
        let centre = (k as f64 + 0.5) * core::f64::consts::LN_2 / 2048.0;
        let x = f64::from_bits(centre.to_bits().wrapping_add_signed(nudge));
        within_a_unit(Double::from_f64(x))?;
    }
}

proptest! {
    #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::with_cases(4_000) })]

    #[test]
    fn the_exponential_of_any_pattern_is_within_a_unit(x in any_bits::<53, 11>()) {
        if !x.is_nan() {
            within_a_unit(x)?;
        } else {
            prop_assert!(exp(x).is_nan());
        }
    }
}

#[test]
#[ignore = "prints how often the exponentials differ from the correctly rounded ones, for the documentation"]
fn differences_from_the_correctly_rounded_exponential() {
    use proptest::strategy::ValueTree;
    use proptest::test_runner::TestRunner;
    let samples = 100_000;
    for (name, range) in [("every argument", -746.0_f64..710.0), ("softmax, -20 to 0", -20.0..0.0)]
    {
        let mut runner = TestRunner::deterministic();
        let mut counts = [0_u32; 3];
        for _ in 0..samples {
            let x = Double::from_f64(range.clone().new_tree(&mut runner).unwrap().current());
            let apart = units_apart(exp(x), correct::exp(x));
            counts[usize::try_from(apart.min(2)).unwrap()] += 1;
        }
        println!("binary64, {name}: of {samples}, units apart 0/1/2+: {counts:?}");
    }
    type Single = Floating<24, 8>;
    for (name, range) in [("every argument", -104.0_f32..88.8), ("softmax, -20 to 0", -20.0..0.0)] {
        let mut runner = TestRunner::deterministic();
        let mut counts = [0_u32; 5];
        for _ in 0..samples {
            let x = Single::from_f32(range.clone().new_tree(&mut runner).unwrap().current());
            let apart = x.exp().to_bits().abs_diff(correct::exp(x).to_bits());
            counts[usize::try_from(apart.min(4)).unwrap()] += 1;
        }
        println!("binary32, {name}: of {samples}, units apart 0/1/2/3/4+: {counts:?}");
    }
}
