use proptest::prelude::*;

use crate::StandardLibrary;
use crate::number::Natural;
use crate::testing::{FUEL, agrees, assert_agrees, naturals};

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
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    for (number, expected) in (0..=6).zip(FACTORIALS) {
        let factorial =
            components.composite.numeric.church_factorial().apply_to(number, library.store_mut());
        assert_eq!(*factorial.reference().unwrap(), expected);
        assert_agrees(&mut library, &factorial);
    }
}

#[test]
fn the_binary_factorial_is_right_for_every_result_that_fits_in_64_bits() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    for (number, expected) in (0..=20).zip(FACTORIALS) {
        let factorial =
            components.composite.numeric.binary_factorial().apply_to(number, library.store_mut());
        assert_eq!(*factorial.reference().unwrap(), expected);
        assert_agrees(&mut library, &factorial);
    }
}

#[test]
fn the_binary_factorial_goes_on_past_64_bits() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    // 21! is the first that no machine word holds; 30! has 108 bits.
    for number in [21, 25, 30] {
        let factorial =
            components.composite.numeric.binary_factorial().apply_to(number, library.store_mut());
        let expected: Natural = (1..=number).map(Natural::from).product();
        assert!(expected.bit_length() > 64);
        assert_eq!(factorial.reference(), Ok(&expected));
        assert_agrees(&mut library, &factorial);
    }
    let thirty = components.composite.numeric.binary_factorial().apply_to(30, library.store_mut());
    assert_eq!(
        library.evaluate(thirty.term(), FUEL).unwrap().to_string(),
        "265252859812191058636308480000000"
    );
}

#[test]
fn the_church_factorial_has_no_reference_past_64_bits_and_says_so() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let factorial =
        components.composite.numeric.church_factorial().apply_to(21, library.store_mut());
    assert_eq!(
        factorial.reference().unwrap_err().to_string(),
        "the reference cannot hold the result in its native type (u64)"
    );
}

#[test]
fn dot_products_are_right_in_both_numeral_systems() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let composites = components.composite.numeric;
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
        let binary = composites
            .binary_dot_product()
            .apply_to(naturals(left), store)
            .apply_to(naturals(right), store);
        assert_eq!(church.reference(), Ok(&expected));
        assert_eq!(binary.reference(), Ok(&Natural::from(expected)));
        assert_agrees(&mut library, &church);
        assert_agrees(&mut library, &binary);
    }
}

#[test]
fn a_binary_dot_product_of_large_numbers_fills_64_bits() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let vector = naturals([0x7FFF_FFFF; 4]);
    let product = components
        .composite
        .numeric
        .binary_dot_product()
        .apply_to(vector.clone(), store)
        .apply_to(vector, store);
    assert_eq!(*product.reference().unwrap(), u64::MAX - (1 << 34) + 5);
    assert_agrees(&mut library, &product);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn binary_dot_products_agree_with_their_reference(
        left in proptest::collection::vec(any::<u64>(), 0..6),
        right in proptest::collection::vec(any::<u64>(), 0..6),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let store = library.store_mut();
        let product = components
            .composite
            .numeric
            .binary_dot_product()
            .apply_to(naturals(left), store)
            .apply_to(naturals(right), store);
        agrees(&mut library, &product)?;
    }

    #[test]
    fn church_dot_products_agree_with_their_reference(
        left in proptest::collection::vec(0_u64..12, 0..5),
        right in proptest::collection::vec(0_u64..12, 0..5),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let store = library.store_mut();
        let product = components
            .composite
            .numeric
            .church_dot_product()
            .apply_to(left, store)
            .apply_to(right, store);
        agrees(&mut library, &product)?;
    }
}
