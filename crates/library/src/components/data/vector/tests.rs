//! Tests of the vector group.

use proptest::prelude::*;

use super::laws::{before, booleans, dearer, same};
use crate::StandardLibrary;
use crate::cost::law::{Input, Pattern};
use crate::cost::{MeasureOptions, measure_with};
use crate::encoding::Encoding;
use crate::library::{EvaluateError, Library};
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees, naturals};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, List, Signed, Typed, Vector};
use crate::{DecodeError, Found};

/// The beta-steps of a term on the machine.
pub(in crate::components::data) fn beta_steps(library: &Library, term: lambda_term::TermId) -> u64 {
    measure_with(library.store(), term, FUEL, MeasureOptions::MACHINE_ONLY)
        .unwrap_or_else(|error| panic!("{error}"))
        .machine
        .beta_steps
}

#[test]
fn a_vector_is_mapped_and_zipped_at_its_length() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let vectors = components.data.vector;
    let binary = components.natural.binary;
    let store = library.store_mut();
    let numbers = Specified::<Vector<Binary, 4>>::value([0, 1, 7, 255].map(Natural::from), store);
    let others = Specified::<Vector<Binary, 4>>::value([5, 0, 9, 1].map(Natural::from), store);
    let successors = vectors.map().apply(&binary.successor(), store).apply(&numbers, store);
    let parities =
        vectors.map::<Binary, Boolean, 4>().apply(&binary.is_odd(), store).apply(&numbers, store);
    let sums =
        vectors.zip_with().apply(&binary.add(), store).apply(&numbers, store).apply(&others, store);
    let less = vectors
        .zip_with()
        .apply(&binary.less(), store)
        .apply(&numbers, store)
        .apply(&others, store);
    assert_eq!(*successors.reference().unwrap(), [1, 2, 8, 256].map(Natural::from));
    assert_eq!(*parities.reference().unwrap(), [false, true, true, true]);
    assert_eq!(*sums.reference().unwrap(), [5, 1, 16, 256].map(Natural::from));
    assert_eq!(*less.reference().unwrap(), [true, false, true, false]);
    assert_agrees(&mut library, &successors);
    assert_agrees(&mut library, &parities);
    assert_agrees(&mut library, &sums);
    assert_agrees(&mut library, &less);
}

#[test]
fn the_vector_components_that_walk_are_the_list_components() {
    let StandardLibrary { components, .. } = StandardLibrary::new();
    let (vectors, lists) = (components.data.vector, components.data.list);
    assert_eq!(
        vectors.map::<Church, Church, 2>().term().term(),
        lists.map::<Church, Church>().term().term()
    );
    assert_eq!(
        vectors.zip_with::<Church, Church, Church, 2>().term().term(),
        lists.zip_with::<Church, Church, Church>().term().term()
    );
    assert_eq!(
        vectors.sum_with::<Church, 2>().term().term(),
        lists.fold::<Church, Church>().term().term()
    );
}

#[test]
fn the_sum_adds_from_the_right() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let vectors = components.data.vector;
    let church = components.natural.church;
    let store = library.store_mut();
    // 9 - (4 - (2 - 0)) = 7: from the right.
    let numbers = Specified::<Vector<Church, 3>>::value([9, 4, 2], store);
    let difference = vectors
        .sum_with()
        .apply(&church.subtract(), store)
        .apply_to(0, store)
        .apply(&numbers, store);
    let sum =
        vectors.sum_with().apply(&church.add(), store).apply_to(0, store).apply(&numbers, store);
    assert_eq!((*difference.reference().unwrap(), *sum.reference().unwrap()), (7, 15));
    assert_agrees(&mut library, &difference);
    assert_agrees(&mut library, &sum);
}

#[test]
fn the_dot_product_is_the_same_in_both_numeral_systems_and_as_the_composite_one() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let vectors = components.data.vector;
    let store = library.store_mut();
    let left = [3, 0, 2, 5];
    let right = [4, 7, 1, 2];
    let church = vectors
        .church_dot()
        .apply(&Specified::value(left, store), store)
        .apply(&Specified::value(right, store), store);
    let binary = vectors
        .binary_dot()
        .apply(&Specified::value(left.map(Natural::from), store), store)
        .apply(&Specified::value(right.map(Natural::from), store), store);
    assert_eq!(
        (*church.reference().unwrap(), binary.reference().unwrap()),
        (24, &Natural::from(24))
    );
    assert_agrees(&mut library, &church);
    assert_agrees(&mut library, &binary);
    // The composite dot product of lists computes the same number.
    let store = library.store_mut();
    let composite = components
        .composite
        .numeric
        .binary_dot_product()
        .apply(&Specified::value(naturals(left), store), store)
        .apply(&Specified::value(naturals(right), store), store);
    assert_eq!(library.evaluate(composite.term(), FUEL), Ok(Natural::from(24)));
}

#[test]
fn the_dot_product_multiplies_and_adds_its_operands_in_order() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let vectors = components.data.vector;
    let subtract = components.natural.church.subtract();
    let store = library.store_mut();
    // (9 - 1) - ((8 - 3) - ((5 - 2) - 0)) = 8 - (5 - 3) = 6.
    let product = vectors
        .dot_with()
        .apply(&subtract, store)
        .apply(&subtract, store)
        .apply_to(0, store)
        .apply_to([9, 8, 5], store)
        .apply_to([1, 3, 2], store);
    assert_eq!(*product.reference().unwrap(), 6);
    assert_agrees(&mut library, &product);
}

#[test]
fn the_dot_product_of_vectors_without_entries_is_the_zero_it_is_given() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let church = components.natural.church;
    let store = library.store_mut();
    let product = components
        .data
        .vector
        .dot_with::<Church, 0>()
        .apply(&church.add(), store)
        .apply(&church.multiply(), store)
        .apply_to(4, store)
        .apply_to([], store)
        .apply_to([], store);
    assert_eq!(*product.reference().unwrap(), 4);
    assert_agrees(&mut library, &product);
}

#[test]
fn argmax_finds_the_first_greatest_entry() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let vectors = components.data.vector;
    let church = components.natural.church;
    for (entries, position) in [
        ([5, 1, 2, 3, 4, 0], 0),
        ([0, 1, 2, 3, 4, 5], 5),
        ([3, 7, 2, 7, 1, 7], 1),
        ([2, 2, 2, 2, 2, 2], 0),
    ] {
        let store = library.store_mut();
        let church_argmax = vectors.church_argmax().apply_to(entries, store);
        let binary_argmax = vectors.binary_argmax().apply_to(entries.map(Natural::from), store);
        // At most instead of less: the last of equal entries.
        let last =
            vectors.argmax_with().apply(&church.less_or_equal(), store).apply_to(entries, store);
        let expected_last =
            entries.iter().rposition(|entry| entry == entries.iter().max().unwrap());
        assert_eq!(*church_argmax.reference().unwrap(), position);
        assert_eq!(*binary_argmax.reference().unwrap(), position);
        assert_eq!(*last.reference().unwrap(), expected_last.unwrap() as u64);
        assert_agrees(&mut library, &church_argmax);
        assert_agrees(&mut library, &binary_argmax);
        assert_agrees(&mut library, &last);
    }
}

#[test]
fn signed_integers_have_a_dot_product_and_an_argmax() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let vectors = components.data.vector;
    let store = library.store_mut();
    let left = [3, -2, 5].map(Integer::from);
    let right = [-4, 1, 2].map(Integer::from);
    let product = vectors.integer_dot().apply_to(left, store).apply_to(right, store);
    let position = vectors.integer_argmax().apply_to([-5, -1, -3, -1].map(Integer::from), store);
    // -12 - 2 + 10.
    assert_eq!(*product.reference().unwrap(), -4);
    assert_eq!(*position.reference().unwrap(), 1);
    assert_agrees(&mut library, &product);
    assert_agrees(&mut library, &position);
}

#[test]
fn argmax_of_no_entries_is_zero() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let argmax = components.data.vector.church_argmax::<0>().apply_to([], library.store_mut());
    assert_eq!(*argmax.reference().unwrap(), 0);
    assert_agrees(&mut library, &argmax);
}

#[test]
fn the_dot_product_applies_each_operation_once_an_entry() {
    // Three steps dearer each time it is applied: the difference counts
    // the applications of each operation.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let dot_with = components.data.vector.dot_with::<Boolean, 0>().term().term();
    for length in [0, 1, 2, 5, 16] {
        let input = Input { size: length, pattern: Pattern::Alternating };
        let vector = booleans(&mut library, input);
        let store = library.store_mut();
        let cheap = same(store).term();
        let dear = dearer(store, cheap);
        let truth = Boolean::encode(&true, store).term();
        let mut cost = |add, multiply| {
            let store = library.store_mut();
            let term =
                super::laws::applied(store, dot_with, &[add, multiply, truth, vector, vector]);
            beta_steps(&library, term)
        };
        let base = cost(cheap, cheap);
        let multiplications = (cost(cheap, dear) - base) / 3;
        let additions = (cost(dear, cheap) - base) / 3;
        assert_eq!((multiplications, additions), (length, length), "length {length}");
    }
}

#[test]
fn argmax_compares_every_entry_after_the_first_once() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let argmax_with = components.data.vector.argmax_with::<Boolean, 0>().term().term();
    for length in [0, 1, 2, 5, 16] {
        let input = Input { size: length, pattern: Pattern::Power };
        let vector = booleans(&mut library, input);
        let store = library.store_mut();
        let cheap = before(store).term();
        let dear = dearer(store, cheap);
        let mut cost = |less| {
            let term = super::laws::applied(library.store_mut(), argmax_with, &[less, vector]);
            beta_steps(&library, term)
        };
        let comparisons = (cost(dear) - cost(cheap)) / 3;
        assert_eq!(comparisons, length.saturating_sub(1), "length {length}");
    }
}

#[test]
fn a_vector_read_back_at_another_length_is_a_length_error() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let three = library.encode::<Vector<Church, 3>>(&[1, 2, 3]);
    let store = library.store_mut();
    // The term of `map` on a list of three, asserted to be a vector of four.
    let four: Typed<Vector<Church, 4>> = Typed::assume(three.term());
    let successor = components.natural.church.successor().term();
    let mapped = components.data.vector.map().term().apply(successor, store).apply(four, store);
    match library.evaluate(mapped, FUEL) {
        Err(EvaluateError::WrongShape { error: DecodeError { found, .. }, .. }) => {
            assert_eq!(found, Found::Length { expected: 4, found: 3 });
        }
        other => panic!("{other:?}"),
    }
    // As a list it is fine.
    let list: Typed<List<Church>> = mapped.representation();
    assert_eq!(library.evaluate(list, FUEL), Ok(vec![2, 3, 4]));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn products_and_positions_of_integer_vectors_agree_with_their_reference(
        left in proptest::array::uniform4(-500_i64..500),
        right in proptest::array::uniform4(-500_i64..500),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let vectors = components.data.vector;
        let store = library.store_mut();
        let left = Specified::<Vector<Signed, 4>>::value(left.map(Integer::from), store);
        let right = Specified::<Vector<Signed, 4>>::value(right.map(Integer::from), store);
        let product = vectors.integer_dot().apply(&left, store).apply(&right, store);
        let position = vectors.integer_argmax().apply(&left, store);
        agrees(&mut library, &product)?;
        agrees(&mut library, &position)?;
    }

    #[test]
    fn products_and_positions_of_binary_vectors_agree_with_their_reference(
        left in proptest::array::uniform5(0_u64..1_000),
        right in proptest::array::uniform5(0_u64..1_000),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let vectors = components.data.vector;
        let store = library.store_mut();
        let left = Specified::<Vector<Binary, 5>>::value(left.map(Natural::from), store);
        let right = Specified::<Vector<Binary, 5>>::value(right.map(Natural::from), store);
        let product = vectors.binary_dot().apply(&left, store).apply(&right, store);
        let position = vectors.binary_argmax().apply(&left, store);
        let sums = vectors
            .zip_with()
            .apply(&components.natural.binary.add(), store)
            .apply(&left, store)
            .apply(&right, store);
        agrees(&mut library, &product)?;
        agrees(&mut library, &position)?;
        agrees(&mut library, &sums)?;
    }
}
