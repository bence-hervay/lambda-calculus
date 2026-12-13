use std::cell::RefCell;

use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use crate::StandardLibrary;
use crate::components::ComponentGroup;
use crate::components::float::conversions::FloatConversions;
use crate::library::Library;
use crate::number::float::testing::{
    any_bits, integer_boundaries, integral_boundaries, special_values,
};
use crate::number::{Floating, Natural};
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::{Church, Float, FloatFormat, Function2, Function3, Optional, Signed};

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

/// Checks that every integer of the boundaries of the format converts to
/// the number its reference says.
fn integers_convert<const P: usize, const W: usize>(
    library: &mut Library,
    conversions: FloatConversions,
) {
    let store = library.store_mut();
    let format = Specified::value((), store);
    let from_integer = conversions.from_integer::<P, W>().apply(&format, store);
    for integer in integer_boundaries::<P, W>() {
        let applied = from_integer.apply_to(integer, library.store_mut());
        assert_agrees(library, &applied);
    }
}

#[test]
fn integers_convert_in_every_format() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let conversions = components.float.conversions;
    integers_convert::<11, 5>(&mut library, conversions);
    integers_convert::<8, 8>(&mut library, conversions);
    integers_convert::<24, 8>(&mut library, conversions);
    integers_convert::<53, 11>(&mut library, conversions);
}

/// The conversions of one number of a format: to an integer and to an
/// integral number in every direction, and to an integer of 1, 2, 8 and
/// 64 bits.
fn numbers_convert<const P: usize, const W: usize>(
    library: &mut Library,
    conversions: FloatConversions,
    numbers: &[Floating<P, W>],
) -> Result<(), TestCaseError> {
    type ToInteger<const P: usize, const W: usize> =
        Specified<Function2<FloatFormat<P, W>, Float<P, W>, Optional<Signed>>>;
    type ToIntegral<const P: usize, const W: usize> =
        Specified<Function2<FloatFormat<P, W>, Float<P, W>, Float<P, W>>>;
    let to_integer: [ToInteger<P, W>; 4] = [
        conversions.to_integer_nearest(),
        conversions.to_integer_toward_zero(),
        conversions.to_integer_toward_negative(),
        conversions.to_integer_toward_positive(),
    ];
    let to_integral: [ToIntegral<P, W>; 4] = [
        conversions.to_integral_nearest(),
        conversions.to_integral_toward_zero(),
        conversions.to_integral_toward_negative(),
        conversions.to_integral_toward_positive(),
    ];
    let saturated: Specified<Function3<FloatFormat<P, W>, Church, Float<P, W>, Signed>> =
        conversions.to_integer_saturated();
    let store = library.store_mut();
    let format = Specified::value((), store);
    let to_integer = to_integer.map(|operation| operation.apply(&format, store));
    let to_integral = to_integral.map(|operation| operation.apply(&format, store));
    let saturated = saturated.apply(&format, store);
    let widths: Vec<_> =
        [1, 2, 8, 64].into_iter().map(|width| saturated.apply_to(width, store)).collect();
    for &number in numbers {
        for operation in &to_integer {
            let applied = operation.apply_to(number, library.store_mut());
            agrees(library, &applied)?;
        }
        for operation in &to_integral {
            let applied = operation.apply_to(number, library.store_mut());
            agrees(library, &applied)?;
        }
        for width in &widths {
            let applied = width.apply_to(number, library.store_mut());
            agrees(library, &applied)?;
        }
    }
    Ok(())
}

#[test]
fn numbers_round_to_integers_at_every_boundary_in_every_format() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let conversions = components.float.conversions;
    let library = &mut library;
    numbers_convert(library, conversions, &integral_boundaries::<11, 5>()).unwrap();
    numbers_convert(library, conversions, &integral_boundaries::<8, 8>()).unwrap();
    numbers_convert(library, conversions, &integral_boundaries::<24, 8>()).unwrap();
    numbers_convert(library, conversions, &integral_boundaries::<53, 11>()).unwrap();
}

#[test]
fn random_numbers_round_to_integers_in_every_format() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let library = RefCell::new(library);
    let conversions = components.float.conversions;
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(60) });
    let strategy =
        (any_bits::<11, 5>(), any_bits::<8, 8>(), any_bits::<24, 8>(), any_bits::<53, 11>());
    runner
        .run(&strategy, |(half, brain, single, double)| {
            let library = &mut library.borrow_mut();
            numbers_convert(library, conversions, &[half])?;
            numbers_convert(library, conversions, &[brain])?;
            numbers_convert(library, conversions, &[single])?;
            numbers_convert(library, conversions, &[double])
        })
        .unwrap();
}

/// Checks `float_convert` from the format of `P` and `W` to that of `Q`
/// and `V`, and `float_widen` where the second holds the first, on
/// `numbers`.
fn converts<const P: usize, const W: usize, const Q: usize, const V: usize>(
    library: &mut Library,
    conversions: FloatConversions,
    numbers: &[Floating<P, W>],
) -> Result<(), TestCaseError> {
    let store = library.store_mut();
    let source = Specified::value((), store);
    let target = Specified::value((), store);
    let convert = conversions.convert::<P, W, Q, V>().apply(&source, store).apply(&target, store);
    let widen = (Q >= P && V >= W)
        .then(|| conversions.widen::<P, W, Q, V>().apply(&source, store).apply(&target, store));
    for &number in numbers {
        let applied = convert.apply_to(number, library.store_mut());
        agrees(library, &applied)?;
        if let Some(widen) = &widen {
            let applied = widen.apply_to(number, library.store_mut());
            agrees(library, &applied)?;
        }
    }
    Ok(())
}

/// The numbers of a format to convert: its special values and the
/// special values of the other formats, rounded into it, which are where
/// a conversion overflows, underflows and rounds a tie.
fn numbers_to_convert<const P: usize, const W: usize>() -> Vec<Floating<P, W>> {
    let mut numbers = special_values::<P, W>();
    numbers.extend(special_values::<11, 5>().into_iter().map(Floating::convert::<P, W>));
    numbers.extend(special_values::<8, 8>().into_iter().map(Floating::convert::<P, W>));
    numbers.extend(special_values::<24, 8>().into_iter().map(Floating::convert::<P, W>));
    numbers.extend(special_values::<53, 11>().into_iter().map(Floating::convert::<P, W>));
    numbers.extend(integral_boundaries::<11, 5>().into_iter().map(Floating::convert::<P, W>));
    numbers
}

/// Checks the conversions from the format of `P` and `W` to each of the
/// four formats.
fn converts_to_every_format<const P: usize, const W: usize>(
    library: &mut Library,
    conversions: FloatConversions,
    numbers: &[Floating<P, W>],
) -> Result<(), TestCaseError> {
    converts::<P, W, 11, 5>(library, conversions, numbers)?;
    converts::<P, W, 8, 8>(library, conversions, numbers)?;
    converts::<P, W, 24, 8>(library, conversions, numbers)?;
    converts::<P, W, 53, 11>(library, conversions, numbers)
}

#[test]
fn numbers_convert_between_every_two_formats() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let conversions = components.float.conversions;
    let library = &mut library;
    converts_to_every_format(library, conversions, &numbers_to_convert::<11, 5>()).unwrap();
    converts_to_every_format(library, conversions, &numbers_to_convert::<8, 8>()).unwrap();
    converts_to_every_format(library, conversions, &numbers_to_convert::<24, 8>()).unwrap();
    converts_to_every_format(library, conversions, &numbers_to_convert::<53, 11>()).unwrap();
}

#[test]
fn random_numbers_convert_between_every_two_formats() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let library = RefCell::new(library);
    let conversions = components.float.conversions;
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(100) });
    let strategy =
        (any_bits::<11, 5>(), any_bits::<8, 8>(), any_bits::<24, 8>(), any_bits::<53, 11>());
    runner
        .run(&strategy, |(half, brain, single, double)| {
            let library = &mut library.borrow_mut();
            converts_to_every_format(library, conversions, &[half])?;
            converts_to_every_format(library, conversions, &[brain])?;
            converts_to_every_format(library, conversions, &[single])?;
            converts_to_every_format(library, conversions, &[double])
        })
        .unwrap();
}

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    if let Err(disagreement) = components.float.conversions.check(&mut library, FUEL) {
        panic!("{}", disagreement.render(&library));
    }
}
