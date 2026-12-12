use std::cell::RefCell;

use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config, TestRunner};

use crate::StandardLibrary;
use crate::components::float::testing::{Binary32, Operation, evaluate, warm_cost};
use crate::number::Floating;
use crate::number::float::testing::{any_bits, close_pairs, hard, host32, special_values};

/// The host's operation on two binary32 numbers.
type HostOperation = fn(f32, f32) -> f32;

/// The three operations with the host's.
fn operations(standard: &StandardLibrary) -> [(&'static str, Operation, HostOperation); 3] {
    let arithmetic = standard.components.float.arithmetic;
    [
        ("+", arithmetic.add::<24, 8>(), |left, right| left + right),
        ("-", arithmetic.subtract::<24, 8>(), |left, right| left - right),
        ("×", arithmetic.multiply::<24, 8>(), |left, right| left * right),
    ]
}

/// Checks every operation on `left` and `right` against the host and the
/// reference.
fn agrees(
    standard: &mut StandardLibrary,
    left: Binary32,
    right: Binary32,
) -> Result<(), TestCaseError> {
    for (symbol, operation, host) in operations(standard) {
        let expected = host32(host(left.to_f32(), right.to_f32()));
        let (computed, reference, _) = evaluate(standard, &operation, left, right);
        prop_assert_eq!(reference, expected, "the reference of {:?} {} {:?}", left, symbol, right);
        prop_assert_eq!(computed, expected, "{:?} {} {:?}", left, symbol, right);
    }
    Ok(())
}

#[test]
fn every_pair_of_special_values_agrees_with_the_host() {
    let mut standard = StandardLibrary::new();
    for left in special_values::<24, 8>() {
        for right in special_values::<24, 8>() {
            agrees(&mut standard, left, right).unwrap();
        }
    }
}

/// Runs `cases` cases of `strategy` through [`agrees`], on one library.
fn agrees_on<S: Strategy<Value = (Binary32, Binary32)>>(strategy: S, cases: u32) {
    let standard = RefCell::new(StandardLibrary::new());
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(cases) });
    runner
        .run(&strategy, |(left, right)| agrees(&mut standard.borrow_mut(), left, right))
        .unwrap_or_else(|failure| panic!("{failure}"));
}

#[test]
fn random_patterns_agree_with_the_host() {
    agrees_on((any_bits::<24, 8>(), any_bits::<24, 8>()), 300);
}

#[test]
fn hard_numbers_agree_with_the_host() {
    agrees_on((hard::<24, 8>(), hard::<24, 8>()), 300);
}

#[test]
fn numbers_close_to_each_other_agree_with_the_host() {
    agrees_on(close_pairs::<24, 8>(), 300);
    agrees_on(close_pairs::<24, 8>().prop_map(|(left, right)| (right, left)), 300);
}

#[test]
fn ties_carries_and_the_edges_of_the_range_round_as_the_host_does() {
    let mut standard = StandardLibrary::new();
    let number = |value: f32| Floating::from_f32(value);
    let bits = |pattern: u32| Floating::from_f32(f32::from_bits(pattern));
    let below_one = f32::from_bits(0x3F7F_FFFF);
    let cases = [
        // A tie of the sum, to even down and to even up.
        (1.0, f32::EPSILON / 2.0),
        (1.0 + f32::EPSILON, f32::EPSILON / 2.0),
        // One unit either side of a tie.
        (1.0, f32::EPSILON / 2.0 + f32::EPSILON / 4.0),
        (1.0, f32::EPSILON / 4.0),
        // Entirely below the last place, either sign.
        (1.0, 1.0e-30),
        (1.0, -1.0e-30),
        (-1.0e30, 1.0),
        // Massive cancellation, into the subnormals.
        (1.0, -below_one),
        (f32::MIN_POSITIVE, -f32::from_bits(0x007F_FFFF)),
        (f32::from_bits(0x0080_0001), -f32::MIN_POSITIVE),
        // Carries out of the precision and past the largest number.
        (below_one, f32::EPSILON / 4.0),
        (f32::MAX, f32::MAX),
        (f32::MAX, f32::from_bits(0x7300_0000)),
        // Products in the subnormals, at a tie and next to one.
        (f32::MIN_POSITIVE, 0.5),
        (f32::from_bits(1), 0.5),
        (f32::from_bits(1), 0.75),
        (f32::from_bits(3), 0.5),
        (f32::MIN_POSITIVE, below_one),
        // A product that is exactly a tie: (1 + 2^-12)².
        (1.000_244_1, 1.000_244_1),
        (f32::MAX, 1.0 + f32::EPSILON),
        (1.0e-30, 1.0e-30),
    ];
    for (left, right) in cases {
        agrees(&mut standard, number(left), number(right)).unwrap();
        agrees(&mut standard, number(right), number(left)).unwrap();
        agrees(&mut standard, number(-left), number(right)).unwrap();
    }
    agrees(&mut standard, bits(0x3F80_0001), bits(0x3F80_0001)).unwrap();
}

#[test]
#[ignore = "prints costs while the definitions are worked on"]
fn costs() {
    let mut standard = StandardLibrary::new();
    let number = |value: f32| Floating::from_f32(value);
    for (symbol, operation, _) in operations(&standard) {
        for (left, right) in [
            (1.5, 2.25),
            (1.234_567_9, 7.654_321),
            (-1.234_567_9, 7.654_321),
            (1.0e-40, 3.0),
            (1.0e30, 1.0e-30),
        ] {
            let (_, _, steps) = evaluate(&mut standard, &operation, number(left), number(right));
            println!("{left} {symbol} {right}: {steps}");
        }
    }
    // Once the format is worked out, on random operands of every
    // magnitude and on operands of one magnitude, as a dot product has.
    let mut runner = TestRunner::deterministic();
    let random: Vec<(Binary32, Binary32)> = (0..200)
        .map(|_| {
            let strategy = (any_bits::<24, 8>(), any_bits::<24, 8>());
            strategy.new_tree(&mut runner).unwrap().current()
        })
        .collect();
    let similar: Vec<(Binary32, Binary32)> = (0..200)
        .map(|_| {
            let strategy = (0.5_f32..2.0, -2.0_f32..2.0);
            let (left, right) = strategy.new_tree(&mut runner).unwrap().current();
            (number(left), number(right))
        })
        .collect();
    for (symbol, operation, _) in operations(&standard) {
        let random = warm_cost(&mut standard, &operation, &random);
        let similar = warm_cost(&mut standard, &operation, &similar);
        println!("warm {symbol}: random {random:.0}, similar {similar:.0}");
    }
    // The parts: the operations on numerals a product and a sum use.
    let significands: Vec<(u64, u64)> = similar
        .iter()
        .filter_map(|(left, right)| match (left.parts(), right.parts()) {
            (
                crate::number::FloatParts::Finite { significand: first, .. },
                crate::number::FloatParts::Finite { significand: second, .. },
            ) => Some((first, second)),
            _ => None,
        })
        .collect();
    let binary = standard.components.natural.binary;
    let integers = standard.components.integer.signed;
    let library = &mut standard.library;
    let mut average =
        |build: &dyn Fn(&mut crate::library::Library, u64, u64) -> lambda_term::TermId| {
            let total: u64 = significands
                .iter()
                .map(|&(left, right)| {
                    let term = build(library, left, right);
                    library.normalize(term, crate::testing::FUEL).unwrap().metrics.beta_steps
                })
                .sum();
            total as f64 / significands.len() as f64
        };
    let multiply = average(&|library, left, right| {
        let store = library.store_mut();
        binary.multiply().apply_to(left, store).apply_to(right, store).term().term()
    });
    let add = average(&|library, left, right| {
        let store = library.store_mut();
        binary.add().apply_to(left, store).apply_to(right, store).term().term()
    });
    let difference = average(&|library, left, right| {
        let store = library.store_mut();
        integers.difference().apply_to(left >> 16, store).apply_to(right >> 16, store).term().term()
    });
    let compare = average(&|library, left, right| {
        let store = library.store_mut();
        binary.less().apply_to(left >> 16, store).apply_to(right >> 16, store).term().term()
    });
    println!("binary_multiply 24 bits {multiply:.0}, binary_add 24 bits {add:.0}");
    println!("integer_difference 8 bits {difference:.0}, binary_less 8 bits {compare:.0}");
}
