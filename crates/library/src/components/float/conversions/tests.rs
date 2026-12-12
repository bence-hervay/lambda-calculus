use std::cell::RefCell;

use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use crate::StandardLibrary;
use crate::components::ComponentGroup;
use crate::components::float::conversions::FloatConversions;
use crate::library::Library;
use crate::number::float::testing::special_values;
use crate::number::{Floating, Natural};
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::Float;

/// Checks both conversions on every special value of the format, and the
/// reading of their patterns.
fn special_values_convert<const P: usize, const W: usize>(
    library: &mut Library,
    conversions: FloatConversions,
) {
    for number in special_values::<P, W>() {
        let store = library.store_mut();
        let format = Specified::value((), store);
        let pattern = conversions.to_bits::<P, W>().apply(&format, store).apply_to(number, store);
        assert_eq!(pattern.reference(), Ok(&Natural::from(number.to_bits())));
        assert_agrees(library, &pattern);
        let store = library.store_mut();
        let read = conversions
            .from_bits::<P, W>()
            .apply(&format, store)
            .apply_to(Natural::from(number.to_bits()), store);
        assert_eq!(read.reference(), Ok(&number));
        assert_agrees(library, &read);
    }
}

#[test]
fn special_values_convert_in_every_format() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let conversions = components.float.conversions;
    special_values_convert::<11, 5>(&mut library, conversions);
    special_values_convert::<8, 8>(&mut library, conversions);
    special_values_convert::<24, 8>(&mut library, conversions);
    special_values_convert::<53, 11>(&mut library, conversions);
}

#[test]
fn binary32_patterns_read_as_the_host_reads_them() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let library = RefCell::new(library);
    let conversions = components.float.conversions;
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(500) });
    runner
        .run(&any::<u32>(), |bits| {
            let mut library = library.borrow_mut();
            let store = library.store_mut();
            let format = Specified::value((), store);
            let read = conversions
                .from_bits::<24, 8>()
                .apply(&format, store)
                .apply_to(Natural::from(u64::from(bits)), store);
            let host = Floating::from_f32(f32::from_bits(bits));
            prop_assert_eq!(read.reference(), Ok(&host));
            agrees(&mut library, &read)?;
            let store = library.store_mut();
            let written =
                conversions.to_bits::<24, 8>().apply(&format, store).apply_to(host, store);
            agrees(&mut library, &written)?;
            Ok(())
        })
        .unwrap();
}

#[test]
fn every_binary16_pattern_reads_and_writes_back() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let conversions = components.float.conversions;
    let store = library.store_mut();
    let format = Specified::value((), store);
    let from_bits = conversions.from_bits::<11, 5>().apply(&format, store);
    let to_bits = conversions.to_bits::<11, 5>().apply(&format, store);
    for bits in 0..=u16::MAX {
        let store = library.store_mut();
        let pattern = from_bits.apply_to(Natural::from(u64::from(bits)), store);
        let written = to_bits.apply(&pattern, store);
        let number = Floating::<11, 5>::from_bits(u64::from(bits)).unwrap();
        let expected = if number.is_nan() { Floating::<11, 5>::NAN } else { number };
        assert_eq!(written.reference(), Ok(&Natural::from(expected.to_bits())));
        let term = written.term().term();
        let normalized = library.normalize(term, FUEL).unwrap().term;
        let expected = written.reference().unwrap().clone();
        let computed = <crate::typed::Binary as crate::encoding::Encoding>::decode(
            library.store(),
            normalized,
        )
        .unwrap();
        assert_eq!(computed, expected, "{bits:#06x}");
    }
}

#[test]
fn a_pattern_too_wide_for_the_format_reads_as_the_nan() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let conversions = components.float.conversions;
    let one = Floating::<24, 8>::ONE.to_bits();
    for pattern in [1 << 32, (1 << 32) | 1, (1 << 33) | one, (1 << 32) | (1 << 31) | one, u64::MAX]
    {
        let store = library.store_mut();
        let format = Specified::value((), store);
        let read = conversions
            .from_bits::<24, 8>()
            .apply(&format, store)
            .apply_to(Natural::from(pattern), store);
        assert_eq!(read.reference(), Ok(&Floating::NAN));
        assert_agrees(&mut library, &read);
        let normalized = library.normalize(read.term().term(), FUEL).unwrap().term;
        assert!(
            <Float<24, 8> as crate::encoding::Encoding>::decode(library.store(), normalized)
                .unwrap()
                .is_nan()
        );
    }
    let store = library.store_mut();
    let format = Specified::value((), store);
    let huge = Natural::one() << 100;
    let read = conversions.from_bits::<53, 11>().apply(&format, store).apply_to(huge, store);
    assert_eq!(read.reference(), Ok(&Floating::NAN));
    assert_agrees(&mut library, &read);
}

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    assert!(components.float.conversions.check(&mut library, FUEL).is_ok());
}
