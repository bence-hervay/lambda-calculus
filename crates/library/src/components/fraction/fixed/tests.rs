use proptest::prelude::*;

use crate::StandardLibrary;
use crate::components::integer::testing::wide_integers;
use crate::number::Integer;
use crate::testing::{agrees, assert_agrees};

/// The scale of the types in these tests; the terms are given their scale
/// as an argument.
const SCALE: usize = 8;

#[test]
fn the_operations_that_keep_the_point_are_the_terms_of_the_integers() {
    // Adding, comparing and the positive part do not see the point, and
    // cost nothing beyond the integers' own.
    let StandardLibrary { components, .. } = StandardLibrary::new();
    let fixed = components.fraction.fixed;
    let integers = components.integer.signed;
    let same = [
        (fixed.zero::<SCALE>().term().term(), integers.zero().term().term()),
        (fixed.negate::<SCALE>().term().term(), integers.negate().term().term()),
        (fixed.absolute::<SCALE>().term().term(), integers.absolute().term().term()),
        (fixed.positive_part::<SCALE>().term().term(), integers.positive_part().term().term()),
        (fixed.add::<SCALE>().term().term(), integers.add().term().term()),
        (fixed.subtract::<SCALE>().term().term(), integers.subtract().term().term()),
        (fixed.compare::<SCALE>().term().term(), integers.compare().term().term()),
        (fixed.equal::<SCALE>().term().term(), integers.equal().term().term()),
        (fixed.less::<SCALE>().term().term(), integers.less().term().term()),
        (fixed.less_or_equal::<SCALE>().term().term(), integers.less_or_equal().term().term()),
        (fixed.minimum::<SCALE>().term().term(), integers.minimum().term().term()),
        (fixed.maximum::<SCALE>().term().term(), integers.maximum().term().term()),
    ];
    for (position, (fixed, integer)) in same.into_iter().enumerate() {
        assert_eq!(fixed, integer, "the {position}th operation");
    }
    // Rescaling a product is converting it to an integer, rounded.
    assert_eq!(
        fixed.rescale_rounded::<SCALE>().term().term(),
        fixed.to_integer_rounded::<SCALE>().term().term()
    );
}

#[test]
fn a_product_is_exact_where_the_scale_holds_it() {
    // 1.5 × −2.25 = −3.375, which needs three bits below the point.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let fixed = components.fraction.fixed;
    for scale in [3_u64, 4, 8, 16, 40] {
        // A number of eighths, at the scale.
        let units =
            |eighths: i64| Integer::from(eighths).shift_left(scale).shift_right_truncated(3);
        for multiply in [fixed.multiply_rounded::<SCALE>(), fixed.multiply_floored::<SCALE>()] {
            let store = library.store_mut();
            let product = multiply.apply_to(scale, store).apply_to(units(12), store);
            let product = product.apply_to(units(-18), store);
            assert_eq!(product.reference(), Ok(&units(-27)), "at scale {scale}");
            assert_agrees(&mut library, &product);
        }
    }
}

#[test]
fn rounding_goes_the_way_the_name_says() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let fixed = components.fraction.fixed;
    // At scale 1, a unit is a half: 1 is 0.5 and 3 is 1.5.
    let products = [
        // 0.5 × 0.5 = 0.25: to the nearest a half is away from zero.
        (1, 1, 1, 0),
        (-1, 1, -1, -1),
        // 1.5 × 0.5 = 0.75.
        (3, 1, 2, 1),
        (3, -1, -2, -2),
        // 1.5 × 1.5 = 2.25, four and a half units.
        (3, 3, 5, 4),
        (-3, 3, -5, -5),
    ];
    for (left, right, rounded, floored) in products {
        let store = library.store_mut();
        let results =
            [(fixed.multiply_rounded::<1>(), rounded), (fixed.multiply_floored::<1>(), floored)]
                .map(|(multiply, expected)| {
                    (
                        multiply.apply_to(1, store).apply_to(left, store).apply_to(right, store),
                        expected,
                    )
                });
        for (product, expected) in &results {
            assert_eq!(product.reference(), Ok(&Integer::from(*expected)), "{left} × {right}");
            assert_agrees(&mut library, product);
        }
    }
    // At scale 2, a unit is a quarter: 4 is one.
    let quotients = [
        // 1 / 3 = 0.33, which is 1.33 units.
        (4, 12, 1, 1),
        (-4, 12, -1, -2),
        // 2 / 3 = 0.67, which is 2.67 units.
        (8, 12, 3, 2),
        (8, -12, -3, -3),
        // 1 / 8 = 0.125: half a unit.
        (4, 32, 1, 0),
        (-4, 32, -1, -1),
        // Dividing by zero gives zero.
        (4, 0, 0, 0),
        (0, 4, 0, 0),
    ];
    for (left, right, rounded, floored) in quotients {
        let store = library.store_mut();
        let results =
            [(fixed.divide_rounded::<2>(), rounded), (fixed.divide_floored::<2>(), floored)].map(
                |(divide, expected)| {
                    (
                        divide.apply_to(2, store).apply_to(left, store).apply_to(right, store),
                        expected,
                    )
                },
            );
        for (quotient, expected) in &results {
            assert_eq!(quotient.reference(), Ok(&Integer::from(*expected)), "{left} / {right}");
            assert_agrees(&mut library, quotient);
        }
    }
    // To an integer: −2.5, 2.5 and −2.25.
    for (number, scale, rounded, floored) in [(-5, 1, -3, -3), (5, 1, 3, 2), (-9, 2, -2, -3)] {
        let store = library.store_mut();
        let results = [
            (fixed.to_integer_rounded::<SCALE>(), rounded),
            (fixed.to_integer_floored::<SCALE>(), floored),
        ]
        .map(|(convert, expected)| {
            (convert.apply_to(scale, store).apply_to(number, store), expected)
        });
        for (integer, expected) in &results {
            assert_eq!(integer.reference(), Ok(&Integer::from(*expected)), "{number}");
            assert_agrees(&mut library, integer);
        }
    }
}

#[test]
fn one_is_the_unit_of_multiplication_at_every_scale() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let fixed = components.fraction.fixed;
    for scale in [0_u64, 1, 8, 33] {
        for number in [0_i64, 1, -1, 5, -1_000_000_007] {
            let store = library.store_mut();
            let one = fixed.one::<SCALE>().apply_to(scale, store);
            let multiply = fixed.multiply_rounded::<SCALE>().apply_to(scale, store);
            let product = multiply.apply_to(number, store).apply(&one, store);
            assert_eq!(product.reference(), Ok(&Integer::from(number)), "at scale {scale}");
            assert_agrees(&mut library, &product);
            let store = library.store_mut();
            let divide = fixed.divide_rounded::<SCALE>().apply_to(scale, store);
            let quotient = divide.apply_to(number, store).apply(&one, store);
            assert_eq!(quotient.reference(), Ok(&Integer::from(number)), "at scale {scale}");
            assert_agrees(&mut library, &quotient);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn the_operations_that_move_the_point_agree_with_their_references(
        left in wide_integers(),
        right in wide_integers(),
        scale in 0_u64..48,
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let fixed = components.fraction.fixed;
        let store = library.store_mut();
        let two = [
            fixed.multiply_rounded::<SCALE>(),
            fixed.multiply_floored::<SCALE>(),
            fixed.divide_rounded::<SCALE>(),
            fixed.divide_floored::<SCALE>(),
        ]
        .map(|operation| {
            operation.apply_to(scale, store).apply_to(left.clone(), store).apply_to(right.clone(), store)
        });
        let one = [
            fixed.from_integer::<SCALE>().apply_to(scale, store).apply_to(left.clone(), store),
            fixed.rescale_rounded::<SCALE>().apply_to(scale, store).apply_to(left.clone(), store),
        ];
        let to_integer = [
            fixed.to_integer_rounded::<SCALE>().apply_to(scale, store).apply_to(left.clone(), store),
            fixed.to_integer_floored::<SCALE>().apply_to(scale, store).apply_to(left.clone(), store),
        ];
        for result in &two {
            agrees(&mut library, result)?;
        }
        for result in &one {
            agrees(&mut library, result)?;
        }
        for result in &to_integer {
            agrees(&mut library, result)?;
        }
    }

    #[test]
    fn rounded_results_are_within_half_a_unit_and_floored_ones_below(
        left in wide_integers(),
        right in wide_integers(),
        scale in 0_u64..48,
    ) {
        // The exact product at scale 2s against the results at scale s,
        // all compared at scale 2s+1: rounded is at most half a unit off,
        // floored at most one below and never above.
        let exact = (&left * &right).shift_left(1);
        let at_double = |result: Integer| result.shift_left(scale + 1);
        let unit = Integer::from(1).shift_left(scale + 1);
        let rounded = at_double((&left * &right).shift_right_rounded(scale));
        let floored = at_double((&left * &right).shift_right_floored(scale));
        let distance = Integer::from((&rounded - &exact).magnitude());
        prop_assert!(distance.shift_left(1) <= unit);
        prop_assert!(floored <= exact && exact < &floored + &unit);
        // A whole number goes to fixed point and comes back unchanged.
        let fixed = left.shift_left(scale);
        prop_assert_eq!(fixed.shift_right_rounded(scale), left.clone());
        prop_assert_eq!(fixed.shift_right_floored(scale), left);
    }
}
