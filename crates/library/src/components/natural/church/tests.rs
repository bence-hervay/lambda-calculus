use std::cmp::Ordering;

use proptest::prelude::*;

use crate::StandardLibrary;
use crate::reference::DisagreementKind;
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::Church;

#[test]
fn the_constants_are_the_encoded_numerals() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    assert_eq!(components.natural.church.zero().term(), library.encode::<Church>(&0));
    assert_eq!(components.natural.church.one().term(), library.encode::<Church>(&1));
    assert_eq!(components.natural.church.zero().reference(), Ok(&0));
    assert_eq!(components.natural.church.one().reference(), Ok(&1));
}

#[test]
fn arithmetic_on_small_numbers_is_exact() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let church = components.natural.church;
    for left in 0..=6_u64 {
        let store = library.store_mut();
        let unary = [
            (church.successor().apply_to(left, store), left + 1),
            (church.double().apply_to(left, store), 2 * left),
            (church.predecessor().apply_to(left, store), left.saturating_sub(1)),
        ];
        for (result, expected) in &unary {
            assert_eq!(*result.reference().unwrap(), *expected);
            assert_agrees(&mut library, result);
        }
        let is_zero = church.is_zero().apply_to(left, library.store_mut());
        assert_eq!(*is_zero.reference().unwrap(), left == 0);
        assert_agrees(&mut library, &is_zero);

        for right in 0..=6_u64 {
            let store = library.store_mut();
            let numbers = [
                (church.add().apply_to(left, store).apply_to(right, store), left + right),
                (church.multiply().apply_to(left, store).apply_to(right, store), left * right),
                (
                    church.subtract().apply_to(left, store).apply_to(right, store),
                    left.saturating_sub(right),
                ),
            ];
            for (result, expected) in &numbers {
                assert_eq!(*result.reference().unwrap(), *expected, "{left} and {right}");
                assert_agrees(&mut library, result);
            }
            let store = library.store_mut();
            let answers = [
                (church.equal().apply_to(left, store).apply_to(right, store), left == right),
                (church.less().apply_to(left, store).apply_to(right, store), left < right),
                (
                    church.less_or_equal().apply_to(left, store).apply_to(right, store),
                    left <= right,
                ),
            ];
            for (result, expected) in &answers {
                assert_eq!(*result.reference().unwrap(), *expected, "{left} and {right}");
                assert_agrees(&mut library, result);
            }
            let comparison = church
                .compare()
                .apply_to(left, library.store_mut())
                .apply_to(right, library.store_mut());
            assert_eq!(*comparison.reference().unwrap(), left.cmp(&right));
            assert_agrees(&mut library, &comparison);
        }
    }
}

#[test]
fn powers_are_canonical_numerals_at_the_edges_too() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let power = components.natural.church.power();
    for (base, exponent, expected) in [
        (0_u64, 0_u64, 1_u64),
        (0, 3, 0),
        (1, 0, 1),
        (1, 9, 1),
        (5, 0, 1),
        (5, 1, 5),
        (2, 10, 1024),
        (3, 4, 81),
    ] {
        let result =
            power.apply_to(base, library.store_mut()).apply_to(exponent, library.store_mut());
        assert_eq!(*result.reference().unwrap(), expected, "{base} to the power {exponent}");
        assert_agrees(&mut library, &result);
    }
    // The power with exponent zero is the numeral one itself, λf x. f x, and
    // not its eta-short form λf. f.
    let one = power.apply_to(7, library.store_mut()).apply_to(0, library.store_mut());
    let normal_form = library.normalize(one.term().term(), FUEL).unwrap().term;
    assert_eq!(normal_form, components.natural.church.one().term().term());
}

#[test]
fn a_result_beyond_the_native_type_is_an_overflow_of_the_reference_not_a_panic() {
    // A unary numeral near 2⁶⁴ cannot be written down, let alone reduced.
    // The large numbers here are applications that are never evaluated:
    // powers of two, and sums of them.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let church = components.natural.church;
    let store = library.store_mut();
    let nodes = store.len();
    let half = church.power().apply_to(2, store).apply_to(63, store);
    let root = church.power().apply_to(2, store).apply_to(32, store);
    let below_half = church.predecessor().apply(&half, store);
    let largest = church.add().apply(&half, store).apply(&below_half, store);
    // Up to the limit the references are exact.
    assert_eq!(
        (half.reference(), root.reference(), largest.reference()),
        (Ok(&(1 << 63)), Ok(&(1 << 32)), Ok(&u64::MAX))
    );
    let overflowing = [
        church.successor().apply(&largest, store),
        church.double().apply(&half, store),
        church.add().apply(&largest, store).apply_to(1, store),
        church.add().apply(&half, store).apply(&half, store),
        church.multiply().apply(&root, store).apply(&root, store),
        church.power().apply_to(2, store).apply_to(64, store),
        church.power().apply_to(3, store).apply(&largest, store),
    ];
    for result in &overflowing {
        assert_eq!(
            result.reference().unwrap_err().to_string(),
            "the reference cannot hold the result in its native type (u64)"
        );
    }
    // A power whose exponent is that large is still known where the base
    // makes it trivial.
    let one = church.power().apply_to(1, store).apply(&largest, store);
    let zero = church.power().apply_to(0, store).apply(&largest, store);
    assert_eq!((one.reference(), zero.reference()), (Ok(&1), Ok(&0)));
    // All of that was a few hundred nodes.
    assert!(store.len() - nodes < 1_000, "{} nodes", store.len() - nodes);
    // Checking one of them reports the overflow and reduces nothing.
    let [beyond, ..] = overflowing;
    let disagreement = beyond.check(&mut library, FUEL).unwrap_err();
    assert!(matches!(disagreement.kind, DisagreementKind::ReferenceOverflow(_)));
}

#[test]
fn subtraction_stops_at_zero() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let church = components.natural.church;
    let store = library.store_mut();
    let predecessor = church.predecessor().apply_to(0, store);
    let difference = church.subtract().apply_to(3, store).apply_to(10, store);
    assert_eq!((*predecessor.reference().unwrap(), *difference.reference().unwrap()), (0, 0));
    assert_agrees(&mut library, &predecessor);
    assert_agrees(&mut library, &difference);
}

#[test]
fn comparison_orders_numbers_that_differ_by_one() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    for (left, right, expected) in
        [(9_u64, 10_u64, Ordering::Less), (10, 10, Ordering::Equal), (11, 10, Ordering::Greater)]
    {
        let store = library.store_mut();
        let comparison =
            components.natural.church.compare().apply_to(left, store).apply_to(right, store);
        assert_eq!(*comparison.reference().unwrap(), expected);
        assert_agrees(&mut library, &comparison);
    }
}

#[test]
fn numerals_of_tens_of_thousands_are_added_and_decremented() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let church = components.natural.church;
    let store = library.store_mut();
    let sum = church.add().apply_to(20_000, store).apply_to(30_000, store);
    let successor = church.successor().apply(&sum, store);
    let predecessor = church.predecessor().apply_to(3_000, store);
    let product = church.multiply().apply_to(150, store).apply_to(200, store);
    assert_eq!(*successor.reference().unwrap(), 50_001);
    assert_agrees(&mut library, &successor);
    assert_agrees(&mut library, &predecessor);
    assert_agrees(&mut library, &product);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn every_operation_agrees_with_its_reference(left in 0_u64..40, right in 0_u64..40) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let church = components.natural.church;
        let store = library.store_mut();
        let numbers = [
            church.successor().apply_to(left, store),
            church.double().apply_to(left, store),
            church.predecessor().apply_to(left, store),
            church.add().apply_to(left, store).apply_to(right, store),
            church.multiply().apply_to(left, store).apply_to(right, store),
            church.subtract().apply_to(left, store).apply_to(right, store),
        ];
        let answers = [
            church.is_zero().apply_to(left, store),
            church.equal().apply_to(left, store).apply_to(right, store),
            church.equal().apply_to(left, store).apply_to(left, store),
            church.less().apply_to(left, store).apply_to(right, store),
            church.less_or_equal().apply_to(left, store).apply_to(right, store),
        ];
        let comparison = church.compare().apply_to(left, store).apply_to(right, store);
        for result in &numbers {
            agrees(&mut library, result)?;
        }
        for result in &answers {
            agrees(&mut library, result)?;
        }
        agrees(&mut library, &comparison)?;
    }

    #[test]
    fn powers_agree_with_their_reference(base in 0_u64..6, exponent in 0_u64..5) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let store = library.store_mut();
        let power = components.natural.church.power().apply_to(base, store).apply_to(exponent, store);
        agrees(&mut library, &power)?;
    }

    #[test]
    fn the_operations_compose(a in 0_u64..12, b in 0_u64..12, c in 0_u64..12) {
        // (a + b) × c − a, and whether it is less than b × c.
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let church = components.natural.church;
        let store = library.store_mut();
        let sum = church.add().apply_to(a, store).apply_to(b, store);
        let product = church.multiply().apply(&sum, store).apply_to(c, store);
        let difference = church.subtract().apply(&product, store).apply_to(a, store);
        let other = church.multiply().apply_to(b, store).apply_to(c, store);
        let less = church.less().apply(&difference, store).apply(&other, store);
        prop_assert_eq!(*difference.reference().unwrap(), ((a + b) * c).saturating_sub(a));
        agrees(&mut library, &difference)?;
        agrees(&mut library, &less)?;
    }
}
