use std::cmp::Ordering;

use proptest::prelude::*;

use crate::encoding::{BINARY_BITS, Encoding, Found, Shape};
use crate::library::{EvaluateError, Library};
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::{Binary, Church};

/// Numbers of every length: a random number shifted right by a random
/// amount, so that short numerals are as likely as long ones.
fn numbers() -> impl Strategy<Value = u64> {
    (any::<u64>(), 0_u32..64).prop_map(|(number, shift)| number >> shift)
}

/// The numbers where the operations change the length of a numeral or run a
/// carry through all of it.
const EDGES: [u64; 16] = [
    0,
    1,
    2,
    3,
    4,
    7,
    8,
    15,
    16,
    0xFF,
    0x100,
    0xFFFF_FFFF,
    0x1_0000_0000,
    0x5555_5555_5555_5555,
    (1 << 63) - 1,
    1 << 62,
];

#[test]
fn the_constants_are_the_encoded_numerals() {
    let (mut library, components) = Library::standard();
    assert_eq!(components.binary.zero().term(), library.encode::<Binary>(&0));
    assert_eq!(components.binary.one().term(), library.encode::<Binary>(&1));
}

#[test]
fn the_operations_on_one_number_are_right_at_the_edges() {
    let (mut library, components) = Library::standard();
    let binary = components.binary;
    for number in EDGES {
        let store = library.store_mut();
        let numbers = [
            (binary.successor().apply_to(number, store), number + 1),
            (binary.predecessor().apply_to(number, store), number.saturating_sub(1)),
            (binary.double().apply_to(number, store), 2 * number),
            (binary.double_plus_one().apply_to(number, store), 2 * number + 1),
            (binary.halve().apply_to(number, store), number / 2),
        ];
        for (result, expected) in &numbers {
            assert_eq!(*result.reference(), *expected, "{number}");
            assert_agrees(&mut library, result);
        }
        let store = library.store_mut();
        let answers = [
            (binary.is_zero().apply_to(number, store), number == 0),
            (binary.is_odd().apply_to(number, store), number % 2 == 1),
        ];
        for (result, expected) in &answers {
            assert_eq!(*result.reference(), *expected, "{number}");
            assert_agrees(&mut library, result);
        }
    }
}

#[test]
fn results_are_canonical_where_a_leading_zero_bit_could_appear() {
    // The decoder rejects a numeral with a leading zero bit, so agreeing
    // with the reference means being canonical. These are the cases in
    // which a careless definition leaves one.
    let (mut library, components) = Library::standard();
    let binary = components.binary;
    let store = library.store_mut();
    let cases = [
        // 1 - 1 is the empty numeral, not a zero bit.
        binary.predecessor().apply_to(1, store),
        // 1000 - 1 = 111 has one bit less.
        binary.predecessor().apply_to(8, store),
        binary.predecessor().apply_to(1 << 40, store),
        // Twice zero is zero.
        binary.double().apply_to(0, store),
        binary.halve().apply_to(1, store),
        binary.halve().apply_to(0, store),
        binary.multiply().apply_to(0, store).apply_to(12, store),
        binary.multiply().apply_to(12, store).apply_to(0, store),
        binary.multiply().apply_to(0, store).apply_to(0, store),
        binary.add().apply_to(0, store).apply_to(0, store),
    ];
    for case in &cases {
        assert_agrees(&mut library, case);
    }
}

#[test]
fn addition_carries_through_every_bit() {
    let (mut library, components) = Library::standard();
    let binary = components.binary;
    for (left, right) in [
        (0, 0),
        (0, 9),
        (9, 0),
        (1, 1),
        (0xFFFF, 1),
        (1, 0xFFFF),
        (0xFFFF_FFFF, 0xFFFF_FFFF),
        ((1 << 63) - 1, 1 << 63),
        (u64::MAX - 1, 1),
        (0x5555_5555, 0xAAAA_AAAA),
        (1 << 50, 1),
    ] {
        let store = library.store_mut();
        let sum = binary.add().apply_to(left, store).apply_to(right, store);
        assert_eq!(*sum.reference(), left + right);
        assert_agrees(&mut library, &sum);
    }
    for (carry, left, right, expected) in
        [(true, 0, 0, 1), (true, 7, 0, 8), (true, 0, 7, 8), (true, 7, 8, 16), (false, 7, 8, 15)]
    {
        let store = library.store_mut();
        let sum = binary
            .add_with_carry()
            .apply_to(carry, store)
            .apply_to(left, store)
            .apply_to(right, store);
        assert_eq!(*sum.reference(), expected);
        assert_agrees(&mut library, &sum);
    }
}

#[test]
fn multiplication_is_right_at_the_edges() {
    let (mut library, components) = Library::standard();
    for (left, right) in [
        (1, 1),
        (1, 77),
        (77, 1),
        (2, 3),
        (255, 255),
        (0xFFFF_FFFF, 0xFFFF_FFFF),
        (1 << 31, 1 << 32),
        (3, 0x5555_5555_5555_5555),
        (0x1_0000_0001, 0xFFFF_FFFF),
    ] {
        let store = library.store_mut();
        let product = components.binary.multiply().apply_to(left, store).apply_to(right, store);
        assert_eq!(*product.reference(), left * right);
        assert_agrees(&mut library, &product);
    }
}

#[test]
fn comparison_is_decided_by_the_most_significant_difference() {
    let (mut library, components) = Library::standard();
    let binary = components.binary;
    for (left, right, expected) in [
        (0, 0, Ordering::Equal),
        (0, 1, Ordering::Less),
        (1, 0, Ordering::Greater),
        // The lower bits say greater, the top bit says less.
        (0b0111, 0b1000, Ordering::Less),
        (0b1011, 0b1101, Ordering::Less),
        (0b1101, 0b1011, Ordering::Greater),
        // A longer numeral is larger whatever its low bits.
        (0b1_0000, 0b1111, Ordering::Greater),
        (u64::MAX, u64::MAX, Ordering::Equal),
        (u64::MAX - 1, u64::MAX, Ordering::Less),
        (1 << 63, (1 << 63) - 1, Ordering::Greater),
    ] {
        let store = library.store_mut();
        let comparison = binary.compare().apply_to(left, store).apply_to(right, store);
        assert_eq!(*comparison.reference(), expected, "{left} and {right}");
        let answers = [
            (binary.equal().apply_to(left, store).apply_to(right, store), expected.is_eq()),
            (binary.less().apply_to(left, store).apply_to(right, store), expected.is_lt()),
            (binary.less_or_equal().apply_to(left, store).apply_to(right, store), expected.is_le()),
        ];
        assert_agrees(&mut library, &comparison);
        for (answer, expected) in &answers {
            assert_eq!(*answer.reference(), *expected, "{left} and {right}");
            assert_agrees(&mut library, answer);
        }
    }
    // The comparison of the lower bits is used only when all else is equal.
    for lower in [Ordering::Less, Ordering::Equal, Ordering::Greater] {
        let store = library.store_mut();
        let equal =
            binary.compare_from().apply_to(lower, store).apply_to(6, store).apply_to(6, store);
        let unequal =
            binary.compare_from().apply_to(lower, store).apply_to(6, store).apply_to(5, store);
        assert_eq!((*equal.reference(), *unequal.reference()), (lower, Ordering::Greater));
        assert_agrees(&mut library, &equal);
        assert_agrees(&mut library, &unequal);
    }
}

#[test]
fn conversion_keeps_the_number() {
    let (mut library, components) = Library::standard();
    let binary = components.binary;
    for number in [0, 1, 2, 3, 4, 7, 8, 100, 255, 256, 1_000] {
        let store = library.store_mut();
        let to_church = binary.to_church().apply_to(number, store);
        let from_church = binary.from_church().apply_to(number, store);
        let there_and_back = binary.from_church().apply(&to_church, store);
        assert_eq!(*there_and_back.reference(), number);
        assert_agrees(&mut library, &to_church);
        assert_agrees(&mut library, &from_church);
        assert_agrees(&mut library, &there_and_back);
    }
}

#[test]
fn a_result_of_more_than_64_bits_is_computed_but_not_decoded() {
    // The terms have no limit; the value type of the decoder has.
    let (mut library, components) = Library::standard();
    let largest = library.encode::<Binary>(&u64::MAX);
    let store = library.store_mut();
    let overflowing = components.binary.successor().term().apply(largest, store);
    let error = library.evaluate(overflowing, FUEL).unwrap_err();
    let EvaluateError::WrongShape { normal_form, error } = error else {
        panic!("expected a wrong shape, got {error}");
    };
    assert_eq!(error.expected, Shape::BinaryNumeral);
    assert_eq!(error.found, Found::TooManyBits { limit: BINARY_BITS });
    // And it is the right numeral: its predecessor is the largest number.
    let normal_form = crate::typed::Typed::<Binary>::assume(normal_form);
    let back = components.binary.predecessor().term().apply(normal_form, library.store_mut());
    assert_eq!(library.evaluate(back, FUEL), Ok(u64::MAX));
}

/// Doubles `start` the given number of times by adding it to itself with
/// the given addition, and returns the number reached and the beta-steps of
/// the machine.
fn double_repeatedly(library: &mut Library, add: &str, start: u64, doublings: u64) -> (u64, u64) {
    let add_to_itself = library.parse(&format!("λx. {add} x x")).expect("the addition is defined");
    let start = library.encode::<Binary>(&start).term();
    let doublings = library.encode::<Church>(&doublings).term();
    let store = library.store_mut();
    let iterated = store.app(doublings, add_to_itself);
    let term = store.app(iterated, start);
    let normalized = library.normalize(term, FUEL).unwrap();
    let reached = Binary::decode(library.store(), normalized.term).unwrap();
    (reached, normalized.metrics.beta_steps)
}

/// The rule every definition in this directory follows: a constructor is
/// *applied to* the rest of the numeral, never wrapped around the
/// computation of the rest.
#[test]
fn a_rest_computed_under_the_binders_of_a_constructor_is_computed_again_by_every_reader() {
    let (mut library, _) = Library::standard();
    // Addition as one would write it first. `λe z o. carry o z (self …)` is
    // a value at once, and the recursive call sits under its binders:
    // whoever takes the sum apart gets a fresh copy of that computation.
    library
        .define(
            "naive_add_with_carry",
            "fix (λself carry a b.
                a (carry (binary_successor b) b)
                  (λr. b (carry (binary_double_plus_one r) a)
                         (λs e z o. carry o z (self false r s))
                         (λs e z o. carry z o (self carry r s)))
                  (λr. b (carry (binary_double (binary_successor r)) a)
                         (λs e z o. carry z o (self carry r s))
                         (λs e z o. carry o z (self true r s))))",
        )
        .unwrap();
    library.define("naive_add", "naive_add_with_carry false").unwrap();

    // x + x reads x twice. If reading recomputes, every doubling doubles
    // the work of all the doublings before it.
    const START: u64 = 0xFFFF_FFFF;
    let mut shared = Vec::new();
    let mut naive = Vec::new();
    for doublings in [2, 4, 6, 8] {
        let (reached, beta_steps) = double_repeatedly(&mut library, "binary_add", START, doublings);
        assert_eq!(reached, START << doublings);
        shared.push(beta_steps);
        let (reached, beta_steps) = double_repeatedly(&mut library, "naive_add", START, doublings);
        assert_eq!(reached, START << doublings, "the naive addition is correct, only slow");
        naive.push(beta_steps);
    }
    println!("doubling 2, 4, 6, 8 times: shared {shared:?}, naive {naive:?} beta-steps");
    // Twice the doublings: about twice the work with the library's
    // addition, and the square of it without sharing.
    assert!(shared[3] < 3 * shared[1], "shared: {shared:?}");
    assert!(naive[3] > 10 * naive[1], "naive: {naive:?}");
    assert!(naive[3] > 20 * shared[3], "naive {naive:?}, shared {shared:?}");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn operations_on_one_number_agree_with_their_reference(number in numbers()) {
        let (mut library, components) = Library::standard();
        let binary = components.binary;
        let half = number / 2;
        let store = library.store_mut();
        let numbers = [
            binary.successor().apply_to(number.min(u64::MAX - 1), store),
            binary.predecessor().apply_to(number, store),
            binary.double().apply_to(half, store),
            binary.double_plus_one().apply_to(half, store),
            binary.halve().apply_to(number, store),
        ];
        let answers = [
            binary.is_zero().apply_to(number, store),
            binary.is_odd().apply_to(number, store),
        ];
        for result in &numbers {
            agrees(&mut library, result)?;
        }
        for result in &answers {
            agrees(&mut library, result)?;
        }
    }

    #[test]
    fn addition_agrees_with_its_reference(left in numbers(), right in numbers(), carry: bool) {
        let (mut library, components) = Library::standard();
        // Halved, so that the sum and a carry fit into 64 bits.
        let (left, right) = (left / 2, right / 2);
        let store = library.store_mut();
        let sum = components.binary.add().apply_to(left, store).apply_to(right, store);
        let carried = components
            .binary
            .add_with_carry()
            .apply_to(carry, store)
            .apply_to(left, store)
            .apply_to(right, store);
        prop_assert_eq!(*carried.reference(), left + right + u64::from(carry));
        agrees(&mut library, &sum)?;
        agrees(&mut library, &carried)?;
    }

    #[test]
    fn multiplication_agrees_with_its_reference(left in numbers(), right in numbers()) {
        let (mut library, components) = Library::standard();
        // The lower halves, so that the product fits into 64 bits.
        let (left, right) = (left & 0xFFFF_FFFF, right & 0xFFFF_FFFF);
        let store = library.store_mut();
        let product = components.binary.multiply().apply_to(left, store).apply_to(right, store);
        prop_assert_eq!(*product.reference(), left * right);
        agrees(&mut library, &product)?;
    }

    #[test]
    fn comparisons_agree_with_their_reference(
        left in numbers(),
        right in numbers(),
        flipped_bit in 0_u32..64,
    ) {
        let (mut library, components) = Library::standard();
        let binary = components.binary;
        // Independent numbers seldom share a prefix: also compare a number
        // with itself and with itself but for one bit.
        let neighbour = left ^ (1 << flipped_bit);
        for (left, right) in [(left, right), (left, left), (left, neighbour), (neighbour, left)] {
            let store = library.store_mut();
            let comparison = binary.compare().apply_to(left, store).apply_to(right, store);
            let answers = [
                binary.equal().apply_to(left, store).apply_to(right, store),
                binary.less().apply_to(left, store).apply_to(right, store),
                binary.less_or_equal().apply_to(left, store).apply_to(right, store),
            ];
            prop_assert_eq!(*comparison.reference(), left.cmp(&right));
            agrees(&mut library, &comparison)?;
            for answer in &answers {
                agrees(&mut library, answer)?;
            }
        }
    }

    #[test]
    fn conversions_agree_with_their_reference(number in 0_u64..600) {
        let (mut library, components) = Library::standard();
        let store = library.store_mut();
        let to_church = components.binary.to_church().apply_to(number, store);
        let from_church = components.binary.from_church().apply_to(number, store);
        agrees(&mut library, &to_church)?;
        agrees(&mut library, &from_church)?;
    }

    #[test]
    fn the_operations_compose(a in numbers(), b in numbers(), c in numbers()) {
        // (a + b) × c, compared with a × c + b × c: distributivity, computed
        // by the terms.
        let (mut library, components) = Library::standard();
        let binary = components.binary;
        let (a, b, c) = (a & 0x7FFF_FFFF, b & 0x7FFF_FFFF, c & 0x7FFF_FFFF);
        let store = library.store_mut();
        let sum = binary.add().apply_to(a, store).apply_to(b, store);
        let left = binary.multiply().apply(&sum, store).apply_to(c, store);
        let first = binary.multiply().apply_to(a, store).apply_to(c, store);
        let second = binary.multiply().apply_to(b, store).apply_to(c, store);
        let right = binary.add().apply(&first, store).apply(&second, store);
        let equal = binary.equal().apply(&left, store).apply(&right, store);
        prop_assert!(*equal.reference());
        agrees(&mut library, &left)?;
        agrees(&mut library, &equal)?;
    }
}
