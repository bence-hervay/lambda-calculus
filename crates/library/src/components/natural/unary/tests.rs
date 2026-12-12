use std::cmp::Ordering;

use proptest::prelude::*;

use crate::StandardLibrary;
use crate::testing::{agrees, assert_agrees};
use crate::typed::Unary;

#[test]
fn the_constants_are_the_encoded_numerals() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let unary = components.natural.unary;
    assert_eq!(unary.zero().term(), library.encode::<Unary>(&0));
    assert_eq!(unary.one().term(), library.encode::<Unary>(&1));
}

#[test]
fn arithmetic_and_comparisons_on_small_numbers_are_exact() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let unary = components.natural.unary;
    for left in 0..=6_u64 {
        let store = library.store_mut();
        let successor = unary.successor().apply_to(left, store);
        let predecessor = unary.predecessor().apply_to(left, store);
        let is_zero = unary.is_zero().apply_to(left, store);
        assert_eq!(*successor.reference().unwrap(), left + 1);
        assert_eq!(*predecessor.reference().unwrap(), left.saturating_sub(1));
        assert_eq!(*is_zero.reference().unwrap(), left == 0);
        assert_agrees(&mut library, &successor);
        assert_agrees(&mut library, &predecessor);
        assert_agrees(&mut library, &is_zero);
        for right in 0..=6_u64 {
            let store = library.store_mut();
            let numbers = [
                (unary.add().apply_to(left, store).apply_to(right, store), left + right),
                (unary.multiply().apply_to(left, store).apply_to(right, store), left * right),
                (
                    unary.subtract().apply_to(left, store).apply_to(right, store),
                    left.saturating_sub(right),
                ),
            ];
            for (result, expected) in &numbers {
                assert_eq!(*result.reference().unwrap(), *expected);
                assert_agrees(&mut library, result);
            }
            let store = library.store_mut();
            let truths = [
                (unary.less_or_equal().apply_to(left, store).apply_to(right, store), left <= right),
                (unary.less().apply_to(left, store).apply_to(right, store), left < right),
                (unary.equal().apply_to(left, store).apply_to(right, store), left == right),
            ];
            for (result, expected) in &truths {
                assert_eq!(*result.reference().unwrap(), *expected);
                assert_agrees(&mut library, result);
            }
            let compare = unary
                .compare()
                .apply_to(left, library.store_mut())
                .apply_to(right, library.store_mut());
            assert_eq!(*compare.reference().unwrap(), left.cmp(&right));
            assert_agrees(&mut library, &compare);
        }
    }
}

#[test]
fn a_comparison_stops_at_the_smaller_number() {
    // Comparing 3 with a million takes as long as comparing 3 with 3.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let unary = components.natural.unary;
    let steps = |library: &mut crate::library::Library, right: u64| {
        let store = library.store_mut();
        let compare = unary.compare().apply_to(3, store).apply_to(right, store);
        let normalized = library.normalize(compare.term().term(), crate::testing::FUEL).unwrap();
        normalized.metrics.beta_steps
    };
    let small = steps(&mut library, 4);
    assert_eq!(steps(&mut library, 1_000_000), small);
    let compare =
        unary.compare().apply_to(3, library.store_mut()).apply_to(1_000_000, library.store_mut());
    assert_eq!(*compare.reference().unwrap(), Ordering::Less);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn operations_agree_with_their_reference(left in 0_u64..60, right in 0_u64..60) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let unary = components.natural.unary;
        let store = library.store_mut();
        let sum = unary.add().apply_to(left, store).apply_to(right, store);
        let difference = unary.subtract().apply_to(left, store).apply_to(right, store);
        let comparison = unary.compare().apply_to(left, store).apply_to(right, store);
        agrees(&mut library, &sum)?;
        agrees(&mut library, &difference)?;
        agrees(&mut library, &comparison)?;
    }
}
