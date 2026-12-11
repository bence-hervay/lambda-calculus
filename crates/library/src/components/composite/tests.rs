use proptest::prelude::*;

use crate::encoding::{BINARY_BITS, Found};
use crate::library::{EvaluateError, Library};
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::Binary;

const FACTORIALS: [u64; 21] = [
    1,
    1,
    2,
    6,
    24,
    120,
    720,
    5_040,
    40_320,
    362_880,
    3_628_800,
    39_916_800,
    479_001_600,
    6_227_020_800,
    87_178_291_200,
    1_307_674_368_000,
    20_922_789_888_000,
    355_687_428_096_000,
    6_402_373_705_728_000,
    121_645_100_408_832_000,
    2_432_902_008_176_640_000,
];

#[test]
fn the_church_factorial_is_right_up_to_six() {
    // 7! already takes 645 661 beta-steps; see the cost table.
    let (mut library, components) = Library::standard();
    for (number, expected) in (0..=6).zip(FACTORIALS) {
        let factorial =
            components.composites.church_factorial().apply_to(number, library.store_mut());
        assert_eq!(*factorial.reference(), expected);
        assert_agrees(&mut library, &factorial);
    }
}

#[test]
fn the_binary_factorial_is_right_for_every_result_that_fits_in_64_bits() {
    let (mut library, components) = Library::standard();
    for (number, expected) in (0..=20).zip(FACTORIALS) {
        let factorial =
            components.composites.binary_factorial().apply_to(number, library.store_mut());
        assert_eq!(*factorial.reference(), expected);
        assert_agrees(&mut library, &factorial);
    }
}

#[test]
fn the_factorial_of_twenty_one_is_computed_but_has_too_many_bits_to_decode() {
    let (mut library, components) = Library::standard();
    let twenty_one = library.encode::<Binary>(&21);
    let factorial =
        components.composites.binary_factorial().term().apply(twenty_one, library.store_mut());
    let error = library.evaluate(factorial, FUEL).unwrap_err();
    let EvaluateError::WrongShape { error, .. } = error else {
        panic!("expected a wrong shape, got {error}");
    };
    assert_eq!(error.found, Found::TooManyBits { limit: BINARY_BITS });
}

#[test]
fn dot_products_are_right_in_both_numeral_systems() {
    let (mut library, components) = Library::standard();
    let composites = components.composites;
    for (left, right, expected) in [
        (vec![1, 2, 3], vec![4, 5, 6], 32),
        (vec![], vec![], 0),
        (vec![7], vec![6], 42),
        (vec![0, 0, 0], vec![9, 9, 9], 0),
        (vec![1, 0, 1, 0], vec![5, 6, 7, 8], 12),
        // The longer vector's extra elements have no partner.
        (vec![2, 3], vec![10, 10, 10], 50),
        (vec![2, 3, 4], vec![10], 20),
    ] {
        let store = library.store_mut();
        let church = composites
            .church_dot_product()
            .apply_to(left.clone(), store)
            .apply_to(right.clone(), store);
        let binary = composites.binary_dot_product().apply_to(left, store).apply_to(right, store);
        assert_eq!((*church.reference(), *binary.reference()), (expected, expected));
        assert_agrees(&mut library, &church);
        assert_agrees(&mut library, &binary);
    }
}

#[test]
fn a_binary_dot_product_of_large_numbers_fills_64_bits() {
    let (mut library, components) = Library::standard();
    let store = library.store_mut();
    let vector = vec![0x7FFF_FFFF_u64; 4];
    let product = components
        .composites
        .binary_dot_product()
        .apply_to(vector.clone(), store)
        .apply_to(vector, store);
    assert_eq!(*product.reference(), u64::MAX - (1 << 34) + 5);
    assert_agrees(&mut library, &product);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn binary_dot_products_agree_with_their_reference(
        left in proptest::collection::vec(0_u64..(1 << 30), 0..6),
        right in proptest::collection::vec(0_u64..(1 << 30), 0..6),
    ) {
        let (mut library, components) = Library::standard();
        let store = library.store_mut();
        let product = components
            .composites
            .binary_dot_product()
            .apply_to(left, store)
            .apply_to(right, store);
        agrees(&mut library, &product)?;
    }

    #[test]
    fn church_dot_products_agree_with_their_reference(
        left in proptest::collection::vec(0_u64..12, 0..5),
        right in proptest::collection::vec(0_u64..12, 0..5),
    ) {
        let (mut library, components) = Library::standard();
        let store = library.store_mut();
        let product = components
            .composites
            .church_dot_product()
            .apply_to(left, store)
            .apply_to(right, store);
        agrees(&mut library, &product)?;
    }
}
