use std::cell::RefCell;

use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use crate::StandardLibrary;
use crate::components::{ComponentGroup, FloatComparisons};
use crate::library::Library;
use crate::number::Floating;
use crate::number::float::testing::{any_bits, close_pairs, hard, special_values};
use crate::testing::{FUEL, agrees};

/// Checks every comparison of `left` and `right` against its reference.
fn compare<const P: usize, const W: usize>(
    library: &mut Library,
    comparisons: FloatComparisons,
    left: Floating<P, W>,
    right: Floating<P, W>,
) -> Result<(), TestCaseError> {
    let store = library.store_mut();
    let predicates = [
        comparisons.less::<P, W>(),
        comparisons.less_or_equal::<P, W>(),
        comparisons.equal::<P, W>(),
        comparisons.unordered::<P, W>(),
    ]
    .map(|predicate| predicate.apply_to(left, store).apply_to(right, store));
    let total = comparisons.compare_total::<P, W>().apply_to(left, store).apply_to(right, store);
    let choices = [
        comparisons.minimum::<P, W>(),
        comparisons.maximum::<P, W>(),
        comparisons.minimum_number::<P, W>(),
        comparisons.maximum_number::<P, W>(),
    ]
    .map(|choice| choice.apply_to(left, store).apply_to(right, store));
    for predicate in &predicates {
        agrees(library, predicate)?;
    }
    agrees(library, &total)?;
    for choice in &choices {
        agrees(library, choice)?;
    }
    Ok(())
}

/// Checks the comparisons in the format of `P` and `W` on every pair of
/// its special values and on random, hard and close pairs.
fn format_compares<const P: usize, const W: usize>(cases: u32) {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let comparisons = components.float.comparison;
    let library = RefCell::new(library);
    for left in special_values::<P, W>() {
        for right in special_values::<P, W>() {
            compare(&mut library.borrow_mut(), comparisons, left, right).unwrap();
        }
    }
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(cases) });
    let pairs = prop_oneof![
        (any_bits::<P, W>(), any_bits::<P, W>()),
        (hard::<P, W>(), hard::<P, W>()),
        close_pairs::<P, W>(),
        close_pairs::<P, W>().prop_map(|(left, right)| (right, left)),
        any_bits::<P, W>().prop_map(|number| (number, number)),
    ];
    runner
        .run(&pairs, |(left, right)| compare(&mut library.borrow_mut(), comparisons, left, right))
        .unwrap_or_else(|failure| panic!("{failure}"));
}

#[test]
fn binary32_compares_as_the_specification_does() {
    format_compares::<24, 8>(300);
}

#[test]
fn the_other_formats_compare_as_the_specification_does() {
    format_compares::<11, 5>(100);
    format_compares::<8, 8>(100);
    format_compares::<53, 11>(100);
}

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    assert!(components.float.comparison.check(&mut library, FUEL).is_ok());
}
