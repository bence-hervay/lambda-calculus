use std::cmp::Ordering;

use lambda_reduce::MachineOptions;
use proptest::prelude::*;

use super::laws::{applied, negative, positive};
use crate::StandardLibrary;
use crate::components::natural::testing::{EDGES, wide_numbers};
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape, Unit, Workload};
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::testing::{FUEL, agrees, assert_agrees};

/// The magnitudes where the operations on naturals change their behaviour,
/// fewer than the naturals use, as the integers are tried in pairs of
/// every sign.
const MAGNITUDES: [u64; 11] = [0, 1, 2, 3, 7, 8, 0xFF, 0x100, 0xFFFF_FFFF, 0x1_0000_0000, u64::MAX];

/// Every magnitude with both signs, zero once.
fn edges() -> Vec<Integer> {
    let mut integers = Vec::new();
    for magnitude in MAGNITUDES {
        let positive = Integer::from(Natural::from(magnitude));
        if !positive.is_zero() {
            integers.push(-&positive);
        }
        integers.push(positive);
    }
    integers
}

/// Integers of every length up to 160 bits, of both signs.
fn wide_integers() -> impl Strategy<Value = Integer> {
    (wide_numbers(), any::<bool>())
        .prop_map(|(magnitude, negative)| Integer::from_sign_and_magnitude(negative, magnitude))
}

#[test]
fn the_operations_on_one_integer_are_right_at_the_edges() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let integers = components.integer.signed;
    for number in edges() {
        let store = library.store_mut();
        let one = Integer::from(1);
        let results = [
            (integers.negate().apply_to(number.clone(), store), -&number),
            (integers.absolute().apply_to(number.clone(), store), number.magnitude().into()),
            (
                integers.positive_part().apply_to(number.clone(), store),
                number.clone().max(Integer::zero()),
            ),
            (integers.successor().apply_to(number.clone(), store), &number + &one),
            (integers.predecessor().apply_to(number.clone(), store), &number - &one),
        ];
        for (result, expected) in &results {
            assert_eq!(result.reference().unwrap(), expected, "{number}");
            assert_agrees(&mut library, result);
        }
        let store = library.store_mut();
        let sign = integers.sign().apply_to(number.clone(), store);
        let magnitude = integers.magnitude().apply_to(number.clone(), store);
        let natural = integers.to_natural().apply_to(number.clone(), store);
        assert_eq!(*sign.reference().unwrap(), number.cmp(&Integer::zero()));
        assert_eq!(*magnitude.reference().unwrap(), number.magnitude());
        let expected = (!number.is_negative()).then(|| number.magnitude());
        assert_eq!(*natural.reference().unwrap(), expected);
        assert_agrees(&mut library, &sign);
        assert_agrees(&mut library, &magnitude);
        assert_agrees(&mut library, &natural);
    }
}

#[test]
fn naturals_become_integers_of_either_sign_and_zero_has_none() {
    // The decoder rejects a sign on the magnitude zero, so agreeing with
    // the reference means that zero was written as zero.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let integers = components.integer.signed;
    for number in EDGES {
        let store = library.store_mut();
        let positive = integers.from_natural().apply_to(number, store);
        let negative = integers.from_negated_natural().apply_to(number, store);
        let natural = Integer::from(Natural::from(number));
        assert_eq!(*positive.reference().unwrap(), natural);
        assert_eq!(*negative.reference().unwrap(), -natural);
        assert_agrees(&mut library, &positive);
        assert_agrees(&mut library, &negative);
    }
}

#[test]
fn the_difference_of_two_naturals_is_right_whichever_is_greater() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let difference = components.integer.signed.difference();
    for left in EDGES {
        for right in EDGES {
            let store = library.store_mut();
            let found = difference.apply_to(left, store).apply_to(right, store);
            let expected = Integer::from(Natural::from(left)) - Integer::from(Natural::from(right));
            assert_eq!(*found.reference().unwrap(), expected, "{left} - {right}");
            assert_agrees(&mut library, &found);
        }
    }
}

#[test]
fn sums_and_differences_are_right_for_every_pair_of_signs() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let integers = components.integer.signed;
    for left in edges() {
        for right in edges() {
            let store = library.store_mut();
            let sum = integers.add().apply_to(left.clone(), store).apply_to(right.clone(), store);
            let difference =
                integers.subtract().apply_to(left.clone(), store).apply_to(right.clone(), store);
            assert_eq!(*sum.reference().unwrap(), &left + &right, "{left} + {right}");
            assert_eq!(*difference.reference().unwrap(), &left - &right, "{left} - {right}");
            assert_agrees(&mut library, &sum);
            assert_agrees(&mut library, &difference);
        }
    }
}

#[test]
fn products_and_comparisons_are_right_for_every_pair_of_signs() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let integers = components.integer.signed;
    for left in edges() {
        for right in edges() {
            let store = library.store_mut();
            let (first, second) = (left.clone(), right.clone());
            let product =
                integers.multiply().apply_to(first.clone(), store).apply_to(second.clone(), store);
            let minimum =
                integers.minimum().apply_to(first.clone(), store).apply_to(second.clone(), store);
            let maximum =
                integers.maximum().apply_to(first.clone(), store).apply_to(second.clone(), store);
            assert_eq!(*product.reference().unwrap(), &left * &right);
            assert_eq!(*minimum.reference().unwrap(), left.clone().min(right.clone()));
            assert_eq!(*maximum.reference().unwrap(), left.clone().max(right.clone()));
            for result in [&product, &minimum, &maximum] {
                assert_agrees(&mut library, result);
            }
            let store = library.store_mut();
            let compared =
                integers.compare().apply_to(first.clone(), store).apply_to(second.clone(), store);
            let equal =
                integers.equal().apply_to(first.clone(), store).apply_to(second.clone(), store);
            let less =
                integers.less().apply_to(first.clone(), store).apply_to(second.clone(), store);
            let at_most = integers.less_or_equal().apply_to(first, store).apply_to(second, store);
            let ordering = left.cmp(&right);
            assert_eq!(*compared.reference().unwrap(), ordering, "{left} against {right}");
            assert_eq!(*equal.reference().unwrap(), ordering == Ordering::Equal);
            assert_eq!(*less.reference().unwrap(), ordering == Ordering::Less);
            assert_eq!(*at_most.reference().unwrap(), ordering != Ordering::Greater);
            assert_agrees(&mut library, &compared);
            for result in [&equal, &less, &at_most] {
                assert_agrees(&mut library, result);
            }
        }
    }
}

#[test]
fn both_divisions_are_right_for_every_pair_of_signs_and_by_zero() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let integers = components.integer.signed;
    for left in edges() {
        for right in edges() {
            let store = library.store_mut();
            let (first, second) = (left.clone(), right.clone());
            let truncated = integers
                .divide_truncated()
                .apply_to(first.clone(), store)
                .apply_to(second.clone(), store);
            let floored = integers
                .divide_floored()
                .apply_to(first.clone(), store)
                .apply_to(second.clone(), store);
            let by_zero = (Integer::zero(), left.clone());
            let expected_truncated = left.divide_truncated(&right).unwrap_or(by_zero.clone());
            let expected_floored = left.divide_floored(&right).unwrap_or(by_zero);
            assert_eq!(*truncated.reference().unwrap(), expected_truncated, "{left} / {right}");
            assert_eq!(*floored.reference().unwrap(), expected_floored, "{left} / {right}");
            assert_agrees(&mut library, &truncated);
            assert_agrees(&mut library, &floored);
            let store = library.store_mut();
            let parts = [
                integers
                    .quotient_truncated()
                    .apply_to(first.clone(), store)
                    .apply_to(second.clone(), store),
                integers
                    .remainder_truncated()
                    .apply_to(first.clone(), store)
                    .apply_to(second.clone(), store),
                integers
                    .quotient_floored()
                    .apply_to(first.clone(), store)
                    .apply_to(second.clone(), store),
                integers.remainder_floored().apply_to(first, store).apply_to(second, store),
            ];
            let expected = [
                &expected_truncated.0,
                &expected_truncated.1,
                &expected_floored.0,
                &expected_floored.1,
            ];
            for (part, expected) in parts.iter().zip(expected) {
                assert_eq!(part.reference().unwrap(), expected, "{left} / {right}");
                assert_agrees(&mut library, part);
            }
        }
    }
}

#[test]
fn the_conventions_round_as_their_names_say() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let integers = components.integer.signed;
    // (dividend, divisor, truncated, floored), each a quotient and a
    // remainder.
    for (left, right, truncated, floored) in [
        (7, 2, (3, 1), (3, 1)),
        (-7, 2, (-3, -1), (-4, 1)),
        (7, -2, (-3, 1), (-4, -1)),
        (-7, -2, (3, -1), (3, -1)),
        (-8, 2, (-4, 0), (-4, 0)),
        (0, -5, (0, 0), (0, 0)),
        (-5, 0, (0, -5), (0, -5)),
    ] {
        let store = library.store_mut();
        let pair =
            |(quotient, remainder): (i64, i64)| (Integer::from(quotient), Integer::from(remainder));
        let found_truncated =
            integers.divide_truncated().apply_to(left, store).apply_to(right, store);
        let found_floored = integers.divide_floored().apply_to(left, store).apply_to(right, store);
        assert_eq!(*found_truncated.reference().unwrap(), pair(truncated), "{left} / {right}");
        assert_eq!(*found_floored.reference().unwrap(), pair(floored), "{left} / {right}");
        assert_agrees(&mut library, &found_truncated);
        assert_agrees(&mut library, &found_floored);
    }
}

#[test]
fn shifts_are_right_for_both_signs_and_round_as_their_names_say() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let integers = components.integer.signed;
    for number in edges() {
        for places in [0, 1, 2, 7, 31, 64, 70] {
            let store = library.store_mut();
            let results = [
                (integers.shift_left(), number.shift_left(places)),
                (integers.shift_right_truncated(), number.shift_right_truncated(places)),
                (integers.shift_right_floored(), number.shift_right_floored(places)),
                (integers.shift_right_rounded(), number.shift_right_rounded(places)),
            ]
            .map(|(shift, expected)| {
                (shift.apply_to(number.clone(), store).apply_to(places, store), expected)
            });
            for (result, expected) in &results {
                assert_eq!(result.reference().unwrap(), expected, "{number} by {places}");
                assert_agrees(&mut library, result);
            }
        }
    }
    // Halves: down, towards zero, and away from it.
    for (number, truncated, floored, rounded) in [
        (5, 2, 2, 3),
        (-5, -2, -3, -3),
        (7, 3, 3, 4),
        (-7, -3, -4, -4),
        (-1, 0, -1, -1),
        (6, 3, 3, 3),
    ] {
        let number = Integer::from(number);
        assert_eq!(number.shift_right_truncated(1), truncated);
        assert_eq!(number.shift_right_floored(1), floored);
        assert_eq!(number.shift_right_rounded(1), rounded);
    }
    assert_eq!(Integer::from(-5).shift_right_rounded(2), -1, "-1.25");
    assert_eq!(Integer::from(-6).shift_right_rounded(2), -2, "-1.5");
    assert_eq!(Integer::from(9).shift_right_rounded(0), 9);
}

/// What `workload` costs on every pattern and size, in beta-steps.
fn beta_steps(
    library: &mut Library,
    workload: Workload,
    sizes: std::ops::RangeInclusive<u64>,
) -> Vec<Vec<u64>> {
    let patterns = vec![
        Pattern::Ones,
        Pattern::Power,
        Pattern::Alternating,
        Pattern::Random(Seed(1)),
        Pattern::Random(Seed(2)),
    ];
    // Measured through a law that claims nothing.
    let measured = Growth {
        name: "measured".into(),
        workload,
        patterns,
        sizes,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Between { lowest: Pattern::Ones, highest: Pattern::Ones },
    };
    let series = measured.measure(library, FUEL).unwrap();
    series.iter().map(|one| one.counts(Unit::BetaSteps)).collect()
}

#[test]
fn the_sign_costs_the_same_few_beta_steps_at_every_length() {
    // Where the integers hand the magnitudes to an operation on naturals,
    // they cost what it costs and a few beta-steps more, the same few at
    // every length and on every pattern of bits: the laws of the naturals
    // are theirs.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let integers = components.integer.signed;
    let binary = components.natural.binary;
    let divide = components.natural.binary_arithmetic.divide();
    let natural_division = Workload::new(move |library, input: Input| {
        let store = library.store_mut();
        let dividend = input.pattern.natural(2 * input.size);
        divide.apply_to(dividend, store).apply_to(input.natural(), store).term().term()
    });
    let twice_as_long = |input: Input| Integer::from(input.pattern.natural(2 * input.size));
    let negative_twice_as_long = move |input: Input| -twice_as_long(input);
    let pairs = [
        (
            "add",
            applied(integers.add(), positive, positive),
            Workload::diagonal(binary.add()),
            1..=24,
        ),
        (
            "add",
            applied(integers.add(), negative, negative),
            Workload::diagonal(binary.add()),
            1..=24,
        ),
        (
            "multiply",
            applied(integers.multiply(), negative, positive),
            Workload::diagonal(binary.multiply()),
            1..=16,
        ),
        (
            "compare",
            applied(integers.compare(), negative, negative),
            Workload::diagonal(binary.compare()),
            1..=24,
        ),
        (
            "equal",
            applied(integers.equal(), negative, negative),
            Workload::diagonal(binary.equal()),
            1..=24,
        ),
        (
            "truncated division",
            applied(integers.divide_truncated(), negative_twice_as_long, positive),
            natural_division.clone(),
            1..=12,
        ),
        (
            "floored division",
            applied(integers.divide_floored(), twice_as_long, positive),
            natural_division,
            1..=12,
        ),
    ];
    for (operation, integer, natural, sizes) in pairs {
        let integer = beta_steps(&mut library, integer, sizes.clone());
        let natural = beta_steps(&mut library, natural, sizes);
        let overheads: Vec<i128> = integer
            .iter()
            .flatten()
            .zip(natural.iter().flatten())
            .map(|(&integer, &natural)| i128::from(integer) - i128::from(natural))
            .collect();
        // A division puts a sign on its remainder only where there is one:
        // two beta-steps, on a few patterns and sizes.
        let least = overheads.iter().min().unwrap();
        let most = overheads.iter().max().unwrap();
        assert!(*least >= 1 && *most <= 30 && most - least <= 2, "{operation}: {overheads:?}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn the_operations_agree_with_their_references_on_wide_integers(
        left in wide_integers(),
        right in wide_integers(),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let integers = components.integer.signed;
        let store = library.store_mut();
        let (first, second) = (left.clone(), right.clone());
        let integer_results = [
            integers.add().apply_to(first.clone(), store).apply_to(second.clone(), store),
            integers.subtract().apply_to(first.clone(), store).apply_to(second.clone(), store),
            integers.multiply().apply_to(first.clone(), store).apply_to(second.clone(), store),
            integers.minimum().apply_to(first.clone(), store).apply_to(second.clone(), store),
            integers.maximum().apply_to(first.clone(), store).apply_to(second.clone(), store),
        ];
        for result in &integer_results {
            agrees(&mut library, result)?;
        }
        let store = library.store_mut();
        let compared = integers.compare().apply_to(first.clone(), store).apply_to(second.clone(), store);
        let equal = integers.equal().apply_to(first.clone(), store).apply_to(second.clone(), store);
        let same = integers.equal().apply_to(first.clone(), store).apply_to(first.clone(), store);
        let truncated = integers.divide_truncated().apply_to(first.clone(), store).apply_to(second.clone(), store);
        let floored = integers.divide_floored().apply_to(first.clone(), store).apply_to(second.clone(), store);
        let difference = integers
            .difference()
            .apply_to(left.magnitude(), store)
            .apply_to(right.magnitude(), store);
        agrees(&mut library, &compared)?;
        agrees(&mut library, &equal)?;
        agrees(&mut library, &same)?;
        agrees(&mut library, &truncated)?;
        agrees(&mut library, &floored)?;
        agrees(&mut library, &difference)?;
    }

    #[test]
    fn shifts_agree_with_their_references_on_wide_integers(
        number in wide_integers(),
        places in 0_u64..200,
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let integers = components.integer.signed;
        for shift in [
            integers.shift_left(),
            integers.shift_right_truncated(),
            integers.shift_right_floored(),
            integers.shift_right_rounded(),
        ] {
            let shifted = shift.apply_to(number.clone(), library.store_mut()).apply_to(places, library.store_mut());
            agrees(&mut library, &shifted)?;
        }
        // Rounded down, towards zero and to the nearest, the three lie
        // within one of each other and of the exact quotient.
        let floored = number.shift_right_floored(places);
        let truncated = number.shift_right_truncated(places);
        let rounded = number.shift_right_rounded(places);
        prop_assert!(floored <= truncated && floored <= rounded);
        prop_assert!(truncated <= &floored + &Integer::from(1));
        prop_assert!(rounded <= &floored + &Integer::from(1));
    }

    #[test]
    fn a_division_puts_the_dividend_back_together(left in wide_integers(), right in wide_integers()) {
        prop_assume!(!right.is_zero());
        for (quotient, remainder) in [
            left.divide_truncated(&right).unwrap(),
            left.divide_floored(&right).unwrap(),
        ] {
            prop_assert_eq!(&quotient * &right + &remainder, left.clone());
            prop_assert!(remainder.magnitude() < right.magnitude());
        }
        let (_, truncated) = left.divide_truncated(&right).unwrap();
        let (_, floored) = left.divide_floored(&right).unwrap();
        prop_assert!(truncated.is_zero() || truncated.is_negative() == left.is_negative());
        prop_assert!(floored.is_zero() || floored.is_negative() == right.is_negative());
    }
}
