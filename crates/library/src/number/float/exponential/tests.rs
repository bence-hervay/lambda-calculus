use proptest::prelude::*;

use super::{TABLE, exp};
use crate::number::Natural;
use crate::number::float::Floating;
use crate::number::float::testing::host32;

type Single = Floating<24, 8>;

#[test]
fn every_entry_of_the_table_is_the_nearest_number_to_its_power_of_two() {
    // The entry j is q / 2^23 with q the integer nearest 2^(23 + j/1024):
    // (2q − 1)^1024 < 2^(24·1024 + j) < (2q + 1)^1024.
    for (j, &bits) in TABLE.iter().enumerate() {
        assert_eq!(bits >> 23, 127, "entry {j} lies between 1 and 2");
        let q = u64::from(bits & 0x7F_FFFF | 0x80_0000);
        let target = Natural::one() << (24 * 1024 + j as u64);
        let below = Natural::from(2 * q - 1).power(1024);
        let above = Natural::from(2 * q + 1).power(1024);
        assert!(below < target && target < above, "entry {j}: {bits:#010x}");
    }
}

#[test]
fn the_edges_give_what_the_standard_asks() {
    assert_eq!(exp(Single::ZERO), Single::ONE);
    assert_eq!(exp(Single::NEGATIVE_ZERO), Single::ONE);
    assert_eq!(exp(Single::INFINITY), Single::INFINITY);
    assert_eq!(exp(Single::NEGATIVE_INFINITY), Single::ZERO);
    assert_eq!(exp(Single::NAN), Single::NAN);
    assert_eq!(exp(Single::from_f32(128.0)), Single::INFINITY);
    assert_eq!(exp(Single::from_f32(-128.0)), Single::ZERO);
    assert_eq!(exp(Single::from_f32(89.0)), Single::INFINITY);
    assert_eq!(exp(Single::from_f32(-104.0)), Single::ZERO);
    assert_eq!(exp(Single::from_f32(1.0e-30)), Single::ONE);
    assert_eq!(exp(Single::MAX), Single::INFINITY);
}

/// The distance between two finite numbers of one sign, in units in the
/// last place: how many numbers lie between them, plus one.
fn units_apart(first: Single, second: Single) -> u64 {
    first.to_bits().abs_diff(second.to_bits())
}

proptest! {
    #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::with_cases(20_000) })]

    #[test]
    fn the_exponential_is_within_three_units_of_the_hosts(x in -103.0_f32..88.7) {
        let ours = exp(Single::from_f32(x));
        let host = host32(x.exp());
        prop_assert!(units_apart(ours, host) <= 3, "e^{x}: {ours:?} against {host:?}");
    }
}

#[test]
#[ignore = "prints how often the exponential differs from the host's, for the documentation"]
fn differences_from_the_host() {
    use proptest::strategy::ValueTree;
    use proptest::test_runner::TestRunner;
    for (name, range) in [("every argument", -103.0_f32..88.7), ("softmax, -20 to 0", -20.0..0.0)] {
        let mut runner = TestRunner::deterministic();
        let mut counts = [0_u32; 4];
        let samples = 100_000;
        for _ in 0..samples {
            let x = range.clone().new_tree(&mut runner).unwrap().current();
            let apart = units_apart(exp(Single::from_f32(x)), host32(x.exp()));
            counts[usize::try_from(apart.min(3)).unwrap()] += 1;
        }
        println!("{name}: of {samples}, units apart 0/1/2/3: {counts:?}");
    }
}
