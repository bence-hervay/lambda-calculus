use proptest::prelude::*;

use super::super::testing::{EDGES, natural, numbers, wide_numbers};
use crate::StandardLibrary;
use crate::cost::{MeasureOptions, measure_with};
use crate::library::Library;
use crate::number::Natural;
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::number::Binary;

#[test]
fn subtraction_in_each_form_is_right_at_the_edges() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let arithmetic = components.natural.binary_arithmetic;
    let successor = components.natural.binary.successor();
    for left in EDGES {
        for right in EDGES {
            let store = library.store_mut();
            let difference = left.checked_sub(right);
            let saturating = arithmetic.subtract().apply_to(left, store).apply_to(right, store);
            let checked =
                arithmetic.subtract_checked().apply_to(left, store).apply_to(right, store);
            // The continuation sees the difference: here it adds one, and
            // the other way out is a number no difference can be.
            let continued = arithmetic
                .subtract_or::<Binary>()
                .apply_to(left, store)
                .apply_to(right, store)
                .apply(&successor, store)
                .apply_to(natural(1 << 64), store);
            assert_eq!(*saturating.reference().unwrap(), difference.unwrap_or(0));
            assert_eq!(*checked.reference().unwrap(), difference.map(Natural::from));
            let expected =
                difference.map_or(natural(1 << 64), |found| natural(u128::from(found) + 1));
            assert_eq!(*continued.reference().unwrap(), expected, "{left} - {right}");
            assert_agrees(&mut library, &saturating);
            assert_agrees(&mut library, &checked);
            assert_agrees(&mut library, &continued);
        }
    }
}

#[test]
fn a_difference_is_canonical_however_many_of_its_top_bits_cancel() {
    // The decoder rejects a leading zero bit, so agreeing with the
    // reference means being canonical.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let subtract = components.natural.binary_arithmetic.subtract();
    for (left, right) in [
        (1_u64, 1_u64),
        (2, 1),
        (4, 3),
        (0x100, 0xFF),
        (0x1_0000_0000, 0xFFFF_FFFF),
        (u64::MAX, u64::MAX - 1),
        (u64::MAX, 1 << 63),
        (1 << 63, (1 << 63) - 1),
        (0x5555_5555_5555_5555, 0x5555_5555_5555_5554),
    ] {
        let store = library.store_mut();
        let difference = subtract.apply_to(left, store).apply_to(right, store);
        assert_eq!(*difference.reference().unwrap(), left - right);
        assert_agrees(&mut library, &difference);
    }
}

#[test]
fn division_is_right_at_the_edges_and_by_zero() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let arithmetic = components.natural.binary_arithmetic;
    for left in EDGES {
        for right in EDGES {
            let store = library.store_mut();
            let divided = arithmetic.divide().apply_to(left, store).apply_to(right, store);
            let quotient = arithmetic.quotient().apply_to(left, store).apply_to(right, store);
            let remainder = arithmetic.remainder().apply_to(left, store).apply_to(right, store);
            let expected = match (left.checked_div(right), left.checked_rem(right)) {
                (Some(quotient), Some(remainder)) => (quotient, remainder),
                // By zero: nothing goes in, and everything is left over.
                _ => (0, left),
            };
            let (found_quotient, found_remainder) = divided.reference().unwrap().clone();
            assert_eq!((found_quotient, found_remainder), (expected.0.into(), expected.1.into()));
            assert_eq!(*quotient.reference().unwrap(), expected.0);
            assert_eq!(*remainder.reference().unwrap(), expected.1);
            assert_agrees(&mut library, &divided);
            assert_agrees(&mut library, &quotient);
            assert_agrees(&mut library, &remainder);
        }
    }
}

#[test]
fn powers_are_right_for_every_small_base_and_exponent() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let power = components.natural.binary_arithmetic.power();
    for base in 0_u64..=5 {
        for exponent in 0_u32..=9 {
            let store = library.store_mut();
            let result = power.apply_to(base, store).apply_to(u64::from(exponent), store);
            assert_eq!(*result.reference().unwrap(), base.pow(exponent), "{base}^{exponent}");
            assert_agrees(&mut library, &result);
        }
    }
    // Past 64 bits, and a large exponent of a small base.
    let store = library.store_mut();
    let wide = power.apply_to(u64::MAX, store).apply_to(3, store);
    let two = power.apply_to(2, store).apply_to(200, store);
    let one = power.apply_to(1, store).apply_to(u64::MAX, store);
    assert_eq!(*two.reference().unwrap(), Natural::one() << 200);
    for result in [&wide, &two, &one] {
        assert_agrees(&mut library, result);
    }
}

#[test]
fn a_power_too_large_to_compute_natively_has_no_reference_but_a_term() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let power = components.natural.binary_arithmetic.power();
    let store = library.store_mut();
    let huge = power.apply_to(3, store).apply_to(1 << 40, store);
    let overflow = huge.reference().unwrap_err();
    assert!(overflow.to_string().contains("Natural below 2^(2^20)"), "{overflow}");
    // The largest power the reference does compute.
    let largest = power.apply_to(2, store).apply_to((1 << 20) - 1, store);
    assert_eq!(largest.reference().unwrap().bit_length(), 1 << 20);
}

#[test]
fn the_greatest_common_divisor_is_right_at_the_edges() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let divisor = components.natural.binary_arithmetic.greatest_common_divisor();
    let euclid = |mut left: u64, mut right: u64| {
        while right != 0 {
            (left, right) = (right, left % right);
        }
        left
    };
    for left in EDGES {
        for right in EDGES {
            let store = library.store_mut();
            let found = divisor.apply_to(left, store).apply_to(right, store);
            assert_eq!(*found.reference().unwrap(), euclid(left, right), "({left}, {right})");
            assert_agrees(&mut library, &found);
        }
    }
    // Consecutive Fibonacci numbers, the longest run of Euclid's algorithm
    // for their size, have no divisor but one.
    let store = library.store_mut();
    let found = divisor
        .apply_to(12_200_160_415_121_876_738, store)
        .apply_to(7_540_113_804_746_346_429, store);
    assert_eq!(*found.reference().unwrap(), 1);
    assert_agrees(&mut library, &found);
}

#[test]
fn the_minimum_and_the_maximum_pick_one_of_the_two() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let arithmetic = components.natural.binary_arithmetic;
    for left in EDGES {
        for right in EDGES {
            let store = library.store_mut();
            let minimum = arithmetic.minimum().apply_to(left, store).apply_to(right, store);
            let maximum = arithmetic.maximum().apply_to(left, store).apply_to(right, store);
            assert_eq!(*minimum.reference().unwrap(), left.min(right));
            assert_eq!(*maximum.reference().unwrap(), left.max(right));
            assert_agrees(&mut library, &minimum);
            assert_agrees(&mut library, &maximum);
        }
    }
}

/// The beta-steps of the definition `name` applied to two numbers.
#[test]
fn square_roots_are_right_below_four_thousand_and_beside_every_square() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let square_root = components.natural.binary_arithmetic.square_root();
    let mut numbers: Vec<Natural> = (0..4096_u64).map(Natural::from).collect();
    for bits in [7_u64, 12, 20, 31, 32, 33, 40, 41, 64] {
        for root in [
            (Natural::one() << bits).predecessor(),
            Natural::one() << bits,
            (Natural::one() << bits).successor(),
        ] {
            let square = &root * &root;
            numbers.extend([square.predecessor(), square.clone(), &square + &root + &root]);
        }
    }
    let with_remainder = components.natural.binary_arithmetic.square_root_and_remainder();
    for v in numbers {
        let store = library.store_mut();
        let root = square_root.apply_to(v.clone(), store);
        let both = with_remainder.apply_to(v.clone(), store);
        let r = root.reference().unwrap().clone();
        assert!(&r * &r <= v && v < r.successor() * r.successor(), "{v}");
        assert_eq!(both.reference().unwrap(), &(r.clone(), v.saturating_subtract(&(&r * &r))));
        assert_agrees(&mut library, &root);
        assert_agrees(&mut library, &both);
    }
}

fn beta_steps(library: &mut Library, name: &str, left: &Natural, right: &Natural) -> u64 {
    let function = library.lookup(name).expect("the definition exists");
    let left = library.encode::<Binary>(left).term();
    let right = library.encode::<Binary>(right).term();
    let store = library.store_mut();
    let applied = store.app(function, left);
    let term = store.app(applied, right);
    let measured = measure_with(library.store(), term, FUEL, MeasureOptions::MACHINE_ONLY);
    measured.expect("the term reaches its normal form").machine.beta_steps
}

#[test]
fn subtraction_in_one_pass_is_cheaper_than_comparing_first_unless_it_goes_below_zero() {
    // The form the research measured and dropped: compare, then subtract
    // without a way out. It wins only where there is no difference, which
    // the comparison finds sooner than the subtraction.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    library
        .define(
            "two_pass_unchecked",
            "fix (λself borrow a b.
               a binary_zero
                 (λr. b (borrow (binary_predecessor a) a)
                        (λs. borrow (binary_double_plus_one (self true r s))
                                    (binary_double (self false r s)))
                        (λs. borrow (binary_double (self true r s))
                                    (binary_double_plus_one (self true r s))))
                 (λr. b (borrow (binary_double r) a)
                        (λs. borrow (binary_double (self false r s))
                                    (binary_double_plus_one (self false r s)))
                        (λs. borrow (binary_double_plus_one (self true r s))
                                    (binary_double (self false r s)))))",
        )
        .unwrap();
    library
        .define(
            "two_pass_subtract",
            "λa b. binary_less a b binary_zero (two_pass_unchecked false a b)",
        )
        .unwrap();
    for bits in [4, 16, 64] {
        let ones = (Natural::one() << bits).predecessor();
        let power = Natural::one() << (bits - 1);
        for (left, right) in [(&ones, &ones), (&ones, &power), (&power, &ones)] {
            let one_pass = beta_steps(&mut library, "binary_subtract", left, right);
            let two_pass = beta_steps(&mut library, "two_pass_subtract", left, right);
            if left >= right {
                assert!(one_pass < two_pass, "{bits} bits: {one_pass} and {two_pass}");
            } else {
                assert!(one_pass > two_pass, "{bits} bits: {one_pass} and {two_pass}");
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn subtraction_and_division_agree_with_their_references(left in numbers(), right in numbers()) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let arithmetic = components.natural.binary_arithmetic;
        let store = library.store_mut();
        let results = [
            arithmetic.subtract().apply_to(left, store).apply_to(right, store),
            arithmetic.quotient().apply_to(left, store).apply_to(right, store),
            arithmetic.remainder().apply_to(left, store).apply_to(right, store),
            arithmetic.greatest_common_divisor().apply_to(left, store).apply_to(right, store),
            arithmetic.minimum().apply_to(left, store).apply_to(right, store),
            arithmetic.maximum().apply_to(left, store).apply_to(right, store),
        ];
        for result in &results {
            agrees(&mut library, result)?;
        }
        let store = library.store_mut();
        let checked = arithmetic.subtract_checked().apply_to(left, store).apply_to(right, store);
        let divided = arithmetic.divide().apply_to(left, store).apply_to(right, store);
        agrees(&mut library, &checked)?;
        agrees(&mut library, &divided)?;
    }

    #[test]
    fn wide_numbers_divide_into_quotient_and_remainder(
        left in wide_numbers(),
        right in wide_numbers(),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let store = library.store_mut();
        let divided: Specified<_> = components
            .natural
            .binary_arithmetic
            .divide()
            .apply_to(left.clone(), store)
            .apply_to(right.clone(), store);
        let (quotient, remainder) = divided.reference().unwrap().clone();
        prop_assert_eq!(&quotient * &right + &remainder, left);
        prop_assert!(right.is_zero() || remainder < right);
        agrees(&mut library, &divided)?;
    }

    #[test]
    fn a_square_root_of_a_wide_number_is_its_root_rounded_down_and_what_remains(v in wide_numbers()) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let arithmetic = components.natural.binary_arithmetic;
        let store = library.store_mut();
        let root = arithmetic.square_root().apply_to(v.clone(), store);
        let both = arithmetic.square_root_and_remainder().apply_to(v, store);
        agrees(&mut library, &root)?;
        agrees(&mut library, &both)?;
    }

    #[test]
    fn a_power_is_a_product_of_the_base(base in 0_u64..1_000, exponent in 0_u64..12) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let store = library.store_mut();
        let power =
            components.natural.binary_arithmetic.power().apply_to(base, store).apply_to(exponent, store);
        let product: Natural = (0..exponent).map(|_| Natural::from(base)).product();
        prop_assert_eq!(power.reference().unwrap(), &product);
        agrees(&mut library, &power)?;
    }
}
