use proptest::prelude::*;

use crate::library::Library;
use crate::number::Natural;
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees, naturals};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, List, Pair, Typed};

#[test]
fn the_empty_list_is_the_encoded_empty_list() {
    let (mut library, components) = Library::standard();
    let nil = components.data.list.nil::<Binary>();
    assert_eq!(nil.term(), library.encode::<List<Binary>>(&vec![]));
    assert!(nil.reference().unwrap().is_empty());
}

#[test]
fn a_list_is_built_and_taken_apart_again() {
    let (mut library, components) = Library::standard();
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
    let (mut library, components) = Library::standard();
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
    let (mut library, components) = Library::standard();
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
    let (mut library, components) = Library::standard();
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
    let (mut library, components) = Library::standard();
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
    let (mut library, components) = Library::standard();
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
    let (mut library, components) = Library::standard();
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
    let (mut library, components) = Library::standard();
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
        let (mut library, components) = Library::standard();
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
        let (mut library, components) = Library::standard();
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
        let (mut library, components) = Library::standard();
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
