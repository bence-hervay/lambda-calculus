use proptest::prelude::*;

use crate::number::Natural;
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees, naturals};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, List, Pair, Typed};
use crate::{Library, StandardLibrary};

#[test]
fn the_empty_list_is_the_encoded_empty_list() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let nil = components.data.list.nil::<Binary>();
    assert_eq!(nil.term(), library.encode::<List<Binary>>(&vec![]));
    assert!(nil.reference().unwrap().is_empty());
}

#[test]
fn a_list_is_built_and_taken_apart_again() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let lists = components.data.list;
    let store = library.store_mut();
    let one = lists.cons::<Binary>().apply_to(30, store).apply(&lists.nil(), store);
    let two = lists.cons().apply_to(20, store).apply(&one, store);
    let three = lists.cons().apply_to(10, store).apply(&two, store);
    assert_eq!(*three.reference().unwrap(), [10, 20, 30]);
    let head = lists.head().apply(&three, store);
    let tail = lists.tail().apply(&three, store);
    let second = lists.head().apply(&tail, store);
    let length = lists.length().apply(&three, store);
    let is_empty = lists.is_empty().apply(&three, store);
    assert_eq!(head.reference(), Ok(&Some(Natural::from(10))));
    assert_eq!(second.reference(), Ok(&Some(Natural::from(20))));
    assert_eq!(*tail.reference().unwrap(), [20, 30]);
    assert_eq!((*length.reference().unwrap(), *is_empty.reference().unwrap()), (3, false));
    assert_agrees(&mut library, &three);
    assert_agrees(&mut library, &head);
    assert_agrees(&mut library, &tail);
    assert_agrees(&mut library, &second);
    assert_agrees(&mut library, &length);
    assert_agrees(&mut library, &is_empty);
}

#[test]
fn the_empty_list_has_no_head_and_an_empty_tail() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let lists = components.data.list;
    let store = library.store_mut();
    let nil = lists.nil::<Boolean>();
    let head = lists.head().apply(&nil, store);
    let tail = lists.tail().apply(&nil, store);
    let length = lists.length().apply(&nil, store);
    let is_empty = lists.is_empty().apply(&nil, store);
    assert_eq!(*head.reference().unwrap(), None);
    assert!(tail.reference().unwrap().is_empty());
    assert_eq!((*length.reference().unwrap(), *is_empty.reference().unwrap()), (0, true));
    assert_agrees(&mut library, &head);
    assert_agrees(&mut library, &tail);
    assert_agrees(&mut library, &length);
    assert_agrees(&mut library, &is_empty);
}

#[test]
fn the_head_of_a_list_does_not_evaluate_the_rest() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let diverging: Typed<List<Church>> =
        Typed::assume(library.parse("(λx. x x) (λx. x x)").unwrap());
    let four = library.encode::<Church>(&4);
    let store = library.store_mut();
    let list = components.data.list.cons().term().apply(four, store).apply(diverging, store);
    let head = components.data.list.head().term().apply(list, store);
    assert_eq!(library.evaluate(head, FUEL), Ok(Some(4)));
}

#[test]
fn fold_combines_from_the_right() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let lists = components.data.list;
    let store = library.store_mut();
    // 9 - (4 - (2 - 0)) = 7 from the right; from the left it would be 0.
    let numbers = Specified::<List<Church>>::value(vec![9, 4, 2], store);
    let folded = lists
        .fold::<Church, Church>()
        .apply(&components.natural.church.subtract(), store)
        .apply_to(0, store)
        .apply(&numbers, store);
    assert_eq!(*folded.reference().unwrap(), 7);
    // Folding with cons and the empty list rebuilds the list.
    let rebuilt = lists
        .fold::<Church, List<Church>>()
        .apply(&lists.cons(), store)
        .apply(&lists.nil(), store)
        .apply(&numbers, store);
    assert_eq!(*rebuilt.reference().unwrap(), [9, 4, 2]);
    assert_agrees(&mut library, &folded);
    assert_agrees(&mut library, &rebuilt);
}

#[test]
fn map_applies_a_component_to_every_element() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let lists = components.data.list;
    let store = library.store_mut();
    let numbers =
        Specified::<List<Binary>>::value(naturals([0, 1, 7, 255, 4_000_000_000, u64::MAX]), store);
    let successors = lists
        .map::<Binary, Binary>()
        .apply(&components.natural.binary.successor(), store)
        .apply(&numbers, store);
    let parities = lists
        .map::<Binary, Boolean>()
        .apply(&components.natural.binary.is_odd(), store)
        .apply(&numbers, store);
    let converted = lists
        .map::<Church, Binary>()
        .apply(&components.natural.binary.from_church(), store)
        .apply_to(vec![3, 0, 12], store);
    assert_eq!(successors.reference().unwrap()[..5], [1, 2, 8, 256, 4_000_000_001]);
    assert_eq!(successors.reference().unwrap()[5], Natural::one() << 64);
    assert_eq!(*parities.reference().unwrap(), [false, true, true, true, false, true]);
    assert_eq!(*converted.reference().unwrap(), [3, 0, 12]);
    assert_agrees(&mut library, &successors);
    assert_agrees(&mut library, &parities);
    assert_agrees(&mut library, &converted);
}

#[test]
fn zip_with_is_as_long_as_the_shorter_list() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let lists = components.data.list;
    for (left, right, expected) in [
        (vec![1, 2, 3], vec![10, 20, 30], vec![11, 22, 33]),
        (vec![1, 2, 3], vec![10], vec![11]),
        (vec![1], vec![10, 20, 30], vec![11]),
        (vec![], vec![10, 20], vec![]),
        (vec![1, 2], vec![], vec![]),
    ] {
        let store = library.store_mut();
        let sums = lists
            .zip_with::<Binary, Binary, Binary>()
            .apply(&components.natural.binary.add(), store)
            .apply_to(left, store)
            .apply_to(right, store);
        assert_eq!(*sums.reference().unwrap(), expected);
        assert_agrees(&mut library, &sums);
    }
    // The elements may have different types: pair them up.
    let store = library.store_mut();
    let pairs = lists
        .zip_with::<Church, Boolean, Pair<Church, Boolean>>()
        .apply(&components.data.pair.pair(), store)
        .apply_to(vec![1, 2], store)
        .apply_to(vec![true, false], store);
    assert_eq!(*pairs.reference().unwrap(), [(1, true), (2, false)]);
    assert_agrees(&mut library, &pairs);
}

#[test]
fn sums_add_up_in_both_numeral_systems() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let lists = components.data.list;
    for numbers in [vec![], vec![0], vec![5], vec![1, 2, 3, 4], vec![0, 0, 7, 0]] {
        let store = library.store_mut();
        let church = lists.church_sum().apply_to(numbers.clone(), store);
        let binary = lists.binary_sum().apply_to(numbers.clone(), store);
        let expected: u64 = numbers.iter().sum();
        assert_eq!(church.reference(), Ok(&expected));
        assert_eq!(binary.reference(), Ok(&Natural::from(expected)));
        assert_agrees(&mut library, &church);
        assert_agrees(&mut library, &binary);
    }
    let store = library.store_mut();
    let large = lists.binary_sum().apply_to(vec![u64::MAX / 4; 4], store);
    assert_eq!(*large.reference().unwrap(), u64::MAX - 3);
    assert_agrees(&mut library, &large);
    // A binary sum goes on past 64 bits; a unary one has no reference there.
    let store = library.store_mut();
    let larger = lists.binary_sum().apply_to(vec![u64::MAX; 4], store);
    assert_eq!(larger.reference(), Ok(&Natural::from_u128(4 * u128::from(u64::MAX))));
    assert_agrees(&mut library, &larger);
    // Two numerals of 2⁶³, as applications that nobody reduces.
    let store = library.store_mut();
    let half = components.natural.church.power().apply_to(2, store).apply_to(63, store);
    let one = lists.cons::<Church>().apply(&half, store).apply(&lists.nil(), store);
    let two = lists.cons().apply(&half, store).apply(&one, store);
    assert_eq!(lists.church_sum().apply(&one, store).reference(), Ok(&(1 << 63)));
    assert!(lists.church_sum().apply(&two, store).reference().is_err());
}

#[test]
fn lists_of_hundreds_of_elements_are_walked() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let lists = components.data.list;
    let numbers: Vec<u64> = (0..400).collect();
    let store = library.store_mut();
    let list = Specified::<List<Binary>>::value(naturals(numbers), store);
    let length = lists.length().apply(&list, store);
    let appended = lists.append().apply(&list, store).apply(&list, store);
    let doubled_length = lists.length().apply(&appended, store);
    let sum = lists.binary_sum().apply(&list, store);
    let mapped = lists
        .map::<Binary, Binary>()
        .apply(&components.natural.binary.double(), store)
        .apply(&list, store);
    assert_eq!((*length.reference().unwrap(), *doubled_length.reference().unwrap()), (400, 800));
    assert_eq!(*sum.reference().unwrap(), 399 * 400 / 2);
    assert_agrees(&mut library, &length);
    assert_agrees(&mut library, &appended);
    assert_agrees(&mut library, &doubled_length);
    assert_agrees(&mut library, &sum);
    assert_agrees(&mut library, &mapped);
}

fn small_numbers() -> impl Strategy<Value = Vec<u64>> {
    proptest::collection::vec(0_u64..1_000_000, 0..7)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn list_operations_agree_with_their_reference(
        front in small_numbers(),
        back in small_numbers(),
        element in 0_u64..1_000_000,
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let lists = components.data.list;
        let store = library.store_mut();
        let front = Specified::<List<Binary>>::value(naturals(front), store);
        let back = Specified::<List<Binary>>::value(naturals(back), store);
        let longer = lists.cons().apply_to(element, store).apply(&front, store);
        let appended = lists.append().apply(&front, store).apply(&back, store);
        let lists_of_numbers = [
            lists.tail().apply(&front, store),
            lists.tail().apply(&longer, store),
            lists.map::<Binary, Binary>()
                .apply(&components.natural.binary.predecessor(), store)
                .apply(&appended, store),
            lists.zip_with::<Binary, Binary, Binary>()
                .apply(&components.natural.binary.multiply(), store)
                .apply(&front, store)
                .apply(&back, store),
            longer.clone(),
            appended.clone(),
        ];
        let head = lists.head().apply(&front, store);
        let new_head = lists.head().apply(&longer, store);
        let length = lists.length().apply(&appended, store);
        let is_empty = lists.is_empty().apply(&front, store);
        let sum = lists.binary_sum().apply(&appended, store);
        let comparisons = lists
            .zip_with::<Binary, Binary, Boolean>()
            .apply(&components.natural.binary.less(), store)
            .apply(&front, store)
            .apply(&back, store);
        prop_assert_eq!(new_head.reference(), Ok(&Some(Natural::from(element))));
        prop_assert_eq!(
            *length.reference().unwrap(),
            (front.reference().unwrap().len() + back.reference().unwrap().len()) as u64
        );
        for list in &lists_of_numbers {
            agrees(&mut library, list)?;
        }
        agrees(&mut library, &head)?;
        agrees(&mut library, &new_head)?;
        agrees(&mut library, &length)?;
        agrees(&mut library, &is_empty)?;
        agrees(&mut library, &sum)?;
        agrees(&mut library, &comparisons)?;
    }

    #[test]
    fn church_sums_and_lengths_agree_with_their_reference(
        numbers in proptest::collection::vec(0_u64..30, 0..8),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let lists = components.data.list;
        let store = library.store_mut();
        let list = Specified::<List<Church>>::value(numbers, store);
        let sum = lists.church_sum().apply(&list, store);
        let length = lists.length().apply(&list, store);
        let folded = lists
            .fold::<Church, Church>()
            .apply(&components.natural.church.subtract(), store)
            .apply_to(3, store)
            .apply(&list, store);
        agrees(&mut library, &sum)?;
        agrees(&mut library, &length)?;
        agrees(&mut library, &folded)?;
    }

    #[test]
    fn append_is_associative_and_keeps_every_element(
        first in proptest::collection::vec(any::<bool>(), 0..5),
        second in proptest::collection::vec(any::<bool>(), 0..5),
        third in proptest::collection::vec(any::<bool>(), 0..5),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let append = components.data.list.append::<Boolean>();
        let store = library.store_mut();
        let left = append.apply_to(first.clone(), store).apply_to(second.clone(), store);
        let left = append.apply(&left, store).apply_to(third.clone(), store);
        let right = append.apply_to(second, store).apply_to(third, store);
        let right = append.apply_to(first, store).apply(&right, store);
        prop_assert_eq!(left.reference(), right.reference());
        agrees(&mut library, &left)?;
        agrees(&mut library, &right)?;
    }
}

mod extended {
    use lambda_reduce::Fuel;

    use super::*;
    use crate::cost::{MeasureOptions, measure_with};
    use crate::encoding::Encoding;
    use crate::reference::native::binary;
    use crate::typed::{Function2, Optional};

    /// The beta-steps the machine takes to evaluate `term`.
    fn beta_steps(library: &Library, term: lambda_term::TermId) -> u64 {
        let fuel = Fuel::steps(1_000_000);
        let measured = measure_with(library.store(), term, fuel, MeasureOptions::MACHINE_ONLY);
        measured.unwrap().machine.beta_steps
    }

    #[test]
    fn reverse_turns_a_list_round() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let lists = components.data.list;
        for numbers in [vec![], vec![7], vec![1, 2], vec![3, 1, 4, 1, 5, 9, 2, 6]] {
            let store = library.store_mut();
            let reversed = lists.reverse::<Binary>().apply_to(numbers.clone(), store);
            let twice = lists.reverse().apply(&reversed, store);
            let expected: Vec<Natural> = naturals(numbers.iter().rev().copied());
            assert_eq!(*reversed.reference().unwrap(), expected);
            assert_eq!(*twice.reference().unwrap(), naturals(numbers));
            assert_agrees(&mut library, &reversed);
            assert_agrees(&mut library, &twice);
        }
    }

    #[test]
    fn fold_left_combines_from_the_left() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let lists = components.data.list;
        let store = library.store_mut();
        let numbers = Specified::<List<Church>>::value(vec![2, 4, 9], store);
        let subtract = components.natural.church.subtract();
        // ((20 - 2) - 4) - 9 = 5 from the left; from the right it would be
        // 2 - (4 - (9 - 20)) = 0.
        let from_the_left =
            lists.fold_left().apply(&subtract, store).apply_to(20, store).apply(&numbers, store);
        let from_the_right =
            lists.fold().apply(&subtract, store).apply_to(20, store).apply(&numbers, store);
        assert_eq!(from_the_left.reference(), Ok(&5));
        assert_eq!(from_the_right.reference(), Ok(&0));
        assert_agrees(&mut library, &from_the_left);
        assert_agrees(&mut library, &from_the_right);
        // Folding `cons` with its arguments exchanged from the left reverses.
        let term = library.define("push", "λr h. cons h r").unwrap();
        let push: Specified<Function2<List<Church>, Church, List<Church>>> = Specified::new(
            Typed::assume(term),
            binary(|rest: Vec<u64>, head: u64| {
                std::iter::once(head).chain(rest).collect::<Vec<_>>()
            }),
        );
        let store = library.store_mut();
        let reversed =
            lists.fold_left().apply(&push, store).apply(&lists.nil(), store).apply(&numbers, store);
        assert_eq!(*reversed.reference().unwrap(), [9, 4, 2]);
        assert_agrees(&mut library, &reversed);
        // An empty list gives the start back.
        let store = library.store_mut();
        let empty = lists.fold_left::<Church, Church>().apply(&subtract, store).apply_to(3, store);
        let empty = empty.apply(&lists.nil(), store);
        assert_eq!(empty.reference(), Ok(&3));
        assert_agrees(&mut library, &empty);
    }

    #[test]
    fn binary_length_counts_in_binary_past_what_a_church_numeral_would_hold_cheaply() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let lists = components.data.list;
        for length in [0, 1, 2, 3, 4, 7, 8, 255, 256, 300] {
            let store = library.store_mut();
            let list = Specified::<List<Boolean>>::value(vec![true; length], store);
            let binary = lists.binary_length().apply(&list, store);
            let unary = lists.length().apply(&list, store);
            assert_eq!(binary.reference(), Ok(&Natural::from(length as u64)));
            assert_eq!(unary.reference(), Ok(&(length as u64)));
            assert_agrees(&mut library, &binary);
            assert_agrees(&mut library, &unary);
        }
    }

    /// The law of `binary_length`, which no polynomial states: a successor
    /// per element costs a fixed number of steps and a fixed number more
    /// for every bit it carries through, and the carries come to fewer
    /// than one per element. So the cost lies between 12 and 18 steps per
    /// element, with one more for every bit the count gains, and doubles
    /// with the length.
    #[test]
    fn binary_length_costs_between_twelve_and_eighteen_steps_an_element() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let length = components.data.list.binary_length::<Boolean>();
        let cost = |elements: u64, library: &mut Library| {
            let list =
                <List<Boolean>>::encode(&vec![false; elements as usize], library.store_mut());
            let term = length.term().apply(list, library.store_mut()).term();
            beta_steps(library, term)
        };
        for elements in 1..=300 {
            let steps = cost(elements, &mut library);
            // One step more whenever the count gains a bit.
            let bits = u64::from(u64::BITS - elements.leading_zeros());
            assert!(
                (12 * elements..=18 * elements + bits + 8).contains(&steps),
                "{steps} beta-steps for {elements} elements"
            );
        }
        for elements in [64, 128, 256] {
            let ratio =
                cost(2 * elements, &mut library) as f64 / cost(elements, &mut library) as f64;
            assert!((1.9..=2.1).contains(&ratio), "{ratio} from {elements} elements on");
        }
    }

    #[test]
    fn index_finds_an_element_or_nothing_past_the_end() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let lists = components.data.list;
        let numbers = vec![10, 20, 30];
        for position in 0..6 {
            let store = library.store_mut();
            let found =
                lists.index::<Binary>().apply_to(numbers.clone(), store).apply_to(position, store);
            let expected = numbers.get(position as usize).map(|&number| Natural::from(number));
            assert_eq!(*found.reference().unwrap(), expected);
            assert_agrees(&mut library, &found);
        }
        // The empty list has nothing anywhere, and a position far past the
        // end is nothing too.
        for position in [0, 1, 1_000] {
            let store = library.store_mut();
            let found =
                lists.index::<Boolean>().apply(&lists.nil(), store).apply_to(position, store);
            assert_eq!(*found.reference().unwrap(), None);
            assert_agrees(&mut library, &found);
        }
        // A list of lists gives a whole row.
        let store = library.store_mut();
        let rows = Specified::<List<List<Church>>>::value(vec![vec![1, 2], vec![3]], store);
        let row: Specified<Optional<List<Church>>> =
            lists.index().apply(&rows, store).apply_to(1, store);
        assert_eq!(*row.reference().unwrap(), Some(vec![3]));
        assert_agrees(&mut library, &row);
    }

    #[test]
    fn index_does_not_evaluate_the_elements_it_passes() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let diverging: Typed<Church> = Typed::assume(library.parse("(λx. x x) (λx. x x)").unwrap());
        let four = library.encode::<Church>(&4);
        let lists = components.data.list;
        let store = library.store_mut();
        let nil = lists.nil::<Church>().term();
        let tail = lists.cons().term().apply(four, store).apply(nil, store);
        let list = lists.cons().term().apply(diverging, store).apply(tail, store);
        let one = Church::encode(&1, store);
        let found = lists.index().term().apply(list, store).apply(one, store);
        assert_eq!(library.evaluate(found, FUEL), Ok(Some(4)));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn the_extended_list_operations_agree_with_their_reference(
            numbers in small_numbers(),
            position in 0_u64..9,
        ) {
            let StandardLibrary { mut library, components } = StandardLibrary::new();
            let lists = components.data.list;
            let store = library.store_mut();
            let list = Specified::<List<Binary>>::value(naturals(numbers), store);
            let reversed = lists.reverse().apply(&list, store);
            let length = lists.binary_length().apply(&list, store);
            let found = lists.index().apply(&list, store).apply_to(position, store);
            let found_reversed = lists.index().apply(&reversed, store).apply_to(position, store);
            let sum = lists
                .fold_left::<Binary, Binary>()
                .apply(&components.natural.binary.add(), store)
                .apply_to(0, store)
                .apply(&list, store);
            let expected = lists.binary_sum().apply(&list, store);
            prop_assert_eq!(sum.reference(), expected.reference());
            agrees(&mut library, &reversed)?;
            agrees(&mut library, &length)?;
            agrees(&mut library, &found)?;
            agrees(&mut library, &found_reversed)?;
            agrees(&mut library, &sum)?;
        }
    }
}
