//! Tests of the matrix group.

use lambda_reduce::MachineOptions;
use proptest::prelude::*;

use super::laws::square;
use crate::StandardLibrary;
use crate::components::data::vector::laws::{applied, booleans, dearer, same};
use crate::components::data::vector::tests::beta_steps;
use crate::cost::law::{Input, Pattern, SharingPair, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::{EvaluateError, Library};
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, List, Matrix, Signed, Typed, Vector};
use crate::{DecodeError, Found};

/// A matrix of binary numerals with the given entries.
fn binary<const M: usize, const N: usize>(entries: [[u64; N]; M]) -> [[Natural; N]; M] {
    entries.map(|row| row.map(Natural::from))
}

#[test]
fn a_matrix_is_transposed() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let matrices = components.data.matrix;
    let store = library.store_mut();
    let wide = matrices.transpose::<Church, 2, 3>().apply_to([[1, 2, 3], [4, 5, 6]], store);
    let tall = matrices.transpose::<Church, 3, 1>().apply_to([[7], [8], [9]], store);
    let single = matrices.transpose::<Church, 1, 1>().apply_to([[5]], store);
    assert_eq!(*wide.reference().unwrap(), [[1, 4], [2, 5], [3, 6]]);
    assert_eq!(*tall.reference().unwrap(), [[7, 8, 9]]);
    assert_eq!(*single.reference().unwrap(), [[5]]);
    assert_agrees(&mut library, &wide);
    assert_agrees(&mut library, &tall);
    assert_agrees(&mut library, &single);
}

#[test]
fn rows_without_entries_transpose_to_no_rows() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let transposed =
        components.data.matrix.transpose::<Church, 2, 0>().apply_to([[], []], library.store_mut());
    assert_eq!(*transposed.reference().unwrap(), [] as [[u64; 2]; 0]);
    assert_agrees(&mut library, &transposed);
}

#[test]
fn a_matrix_without_rows_transposes_to_no_rows_and_so_not_to_its_type() {
    // A matrix of no rows does not record its width: transposed, it has no
    // rows either, where its type promises three empty ones.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let transposed = components.data.matrix.transpose::<Church, 0, 3>().apply_to([], store).term();
    match library.evaluate(transposed, FUEL) {
        Err(EvaluateError::WrongShape { error: DecodeError { found, .. }, .. }) => {
            assert_eq!(found, Found::Length { expected: 3, found: 0 });
        }
        other => panic!("{other:?}"),
    }
    let rows: Typed<List<List<Church>>> = Typed::assume(transposed.term());
    assert_eq!(library.evaluate(rows, FUEL), Ok(vec![]));
}

#[test]
fn matrices_are_mapped_and_zipped_entry_by_entry() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let matrices = components.data.matrix;
    let natural = components.natural.binary;
    let store = library.store_mut();
    let left = Specified::<Matrix<Binary, 2, 3>>::value(binary([[0, 1, 2], [3, 4, 5]]), store);
    let right = Specified::<Matrix<Binary, 2, 3>>::value(binary([[6, 5, 4], [3, 2, 1]]), store);
    let successors = matrices.map().apply(&natural.successor(), store).apply(&left, store);
    let sums =
        matrices.zip_with().apply(&natural.add(), store).apply(&left, store).apply(&right, store);
    let less = matrices
        .zip_with::<Binary, Binary, Boolean, 2, 3>()
        .apply(&natural.less(), store)
        .apply(&left, store)
        .apply(&right, store);
    assert_eq!(*successors.reference().unwrap(), binary([[1, 2, 3], [4, 5, 6]]));
    assert_eq!(*sums.reference().unwrap(), binary([[6, 6, 6], [6, 6, 6]]));
    assert_eq!(*less.reference().unwrap(), [[true, true, true], [false, false, false]]);
    assert_agrees(&mut library, &successors);
    assert_agrees(&mut library, &sums);
    assert_agrees(&mut library, &less);
}

#[test]
fn a_row_is_found_by_its_position_or_is_missing() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let row = components.data.matrix.row::<Church, 3, 2>();
    for (position, expected) in [(0, Some([1, 2])), (2, Some([5, 6])), (3, None), (9, None)] {
        let store = library.store_mut();
        let found = row.apply_to([[1, 2], [3, 4], [5, 6]], store).apply_to(position, store);
        assert_eq!(*found.reference().unwrap(), expected);
        assert_agrees(&mut library, &found);
    }
}

#[test]
fn a_matrix_times_a_vector_is_a_dot_product_a_row() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let matrices = components.data.matrix;
    let rows = [[1, 2, 3], [4, 5, 6]];
    let column = [7, 0, 2];
    let store = library.store_mut();
    let church = matrices.church_apply().apply_to(rows, store).apply_to(column, store);
    let binary_rows = Specified::value(binary(rows), store);
    let binary_column = Specified::value(column.map(Natural::from), store);
    let binary = matrices.binary_apply().apply(&binary_rows, store).apply(&binary_column, store);
    assert_eq!(*church.reference().unwrap(), [13, 40]);
    assert_eq!(*binary.reference().unwrap(), [13, 40].map(Natural::from));
    assert_agrees(&mut library, &church);
    assert_agrees(&mut library, &binary);
}

#[test]
fn a_matrix_without_columns_times_a_vector_is_zero_a_row() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let applied =
        components.data.matrix.church_apply::<2, 0>().apply_to([[], []], store).apply_to([], store);
    assert_eq!(*applied.reference().unwrap(), [0, 0]);
    assert_agrees(&mut library, &applied);
}

#[test]
fn matrices_of_fitting_shapes_are_multiplied() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let matrices = components.data.matrix;
    let left = [[1, 2, 3], [4, 5, 6]];
    let right = [[7, 8, 9, 10], [0, 1, 0, 1], [2, 0, 3, 1]];
    let expected = [[13, 10, 18, 15], [40, 37, 54, 51]];
    let store = library.store_mut();
    let church = matrices.church_multiply().apply_to(left, store).apply_to(right, store);
    let binary_left = Specified::value(binary(left), store);
    let binary_right = Specified::value(binary(right), store);
    let binary = matrices.binary_multiply().apply(&binary_left, store).apply(&binary_right, store);
    assert_eq!(*church.reference().unwrap(), expected);
    assert_eq!(*binary.reference().unwrap(), self::binary(expected));
    assert_agrees(&mut library, &church);
    assert_agrees(&mut library, &binary);
}

#[test]
fn matrices_of_signed_integers_are_applied_and_multiplied() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let matrices = components.data.matrix;
    let integers = |rows: [[i64; 2]; 2]| rows.map(|row| row.map(Integer::from));
    let store = library.store_mut();
    let left = Specified::<Matrix<Signed, 2, 2>>::value(integers([[1, -2], [-3, 4]]), store);
    let right = Specified::<Matrix<Signed, 2, 2>>::value(integers([[5, 6], [7, -8]]), store);
    let column = Specified::<Vector<Signed, 2>>::value([5, -6].map(Integer::from), store);
    let product = matrices.integer_multiply().apply(&left, store).apply(&right, store);
    let applied = matrices.integer_apply().apply(&left, store).apply(&column, store);
    assert_eq!(*product.reference().unwrap(), integers([[-9, 22], [13, -50]]));
    assert_eq!(*applied.reference().unwrap(), [17, -39].map(Integer::from));
    assert_agrees(&mut library, &product);
    assert_agrees(&mut library, &applied);
}

#[test]
fn the_product_multiplies_and_adds_its_operands_in_order() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let subtract = components.natural.church.subtract();
    let store = library.store_mut();
    let product = components
        .data
        .matrix
        .multiply_with::<Church, 2, 2, 2>()
        .apply(&subtract, store)
        .apply(&subtract, store)
        .apply_to(0, store)
        .apply_to([[9, 8], [3, 5]], store)
        .apply_to([[1, 2], [4, 0]], store);
    // Entry (0, 0) is (9 - 1) - ((8 - 4) - 0) = 4, entry (1, 0) is
    // (3 - 1) - ((5 - 4) - 0) = 1.
    assert_eq!(*product.reference().unwrap(), [[4, 0], [1, 0]]);
    assert_agrees(&mut library, &product);
}

#[test]
fn a_right_operand_without_rows_gives_rows_without_entries_and_so_not_the_type() {
    // The right operand of a product with K = 0 has no rows, which do not
    // record its width: the product has rows of no entries where the type
    // promises N.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let product = components
        .data
        .matrix
        .church_multiply::<2, 0, 3>()
        .apply_to([[], []], store)
        .apply_to([], store)
        .term();
    match library.evaluate(product, FUEL) {
        Err(EvaluateError::WrongShape { error: DecodeError { found, .. }, .. }) => {
            assert_eq!(found, Found::Length { expected: 3, found: 0 });
        }
        other => panic!("{other:?}"),
    }
    let rows: Typed<List<List<Church>>> = Typed::assume(product.term());
    assert_eq!(library.evaluate(rows, FUEL), Ok(vec![vec![], vec![]]));
}

/// The applications of the multiplication and of the addition by a
/// component of `(add, multiply, zero, x, y)` on `n × n` booleans, `y` a
/// matrix or a vector.
fn operations(
    library: &mut Library,
    component: lambda_term::TermId,
    n: u64,
    vector: bool,
) -> (u64, u64) {
    let input = Input { size: n, pattern: Pattern::Random(crate::cost::law::Seed(3)) };
    let matrix = square(library, input);
    let other = if vector { booleans(library, input) } else { matrix };
    let store = library.store_mut();
    let cheap = same(store).term();
    let dear = dearer(store, cheap);
    let truth = Boolean::encode(&true, store).term();
    let cost = |add, multiply, library: &mut Library| {
        let term = applied(library.store_mut(), component, &[add, multiply, truth, matrix, other]);
        beta_steps(library, term)
    };
    let base = cost(cheap, cheap, library);
    let multiplications = (cost(cheap, dear, library) - base) / 3;
    let additions = (cost(dear, cheap, library) - base) / 3;
    (multiplications, additions)
}

#[test]
fn a_product_of_n_by_n_matrices_multiplies_and_adds_n_cubed_times() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let multiply_with = components.data.matrix.multiply_with::<Boolean, 0, 0, 0>().term().term();
    let apply_with = components.data.matrix.apply_with::<Boolean, 0, 0>().term().term();
    for n in [1, 2, 3, 5, 8] {
        let cubed = n * n * n;
        assert_eq!(operations(&mut library, multiply_with, n, false), (cubed, cubed), "n = {n}");
        let squared = n * n;
        assert_eq!(operations(&mut library, apply_with, n, true), (squared, squared), "n = {n}");
    }
}

#[test]
fn the_columns_are_transposed_once_and_not_for_every_row() {
    // The rule the product is written by: what does not depend on the row
    // is computed outside its binder. Written under it, the transposition
    // is done again for every row.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let unshared = library
        .parse(
            "λadd multiply zero a b. \
             (λdot. map (λrow. map (dot row) (matrix_transpose b)) a) \
             (vector_dot_with add multiply zero)",
        )
        .unwrap();
    let shared = library.lookup("matrix_multiply_with").unwrap();
    let product_of = |function: lambda_term::TermId| {
        Workload::new(move |library: &mut Library, input: Input| {
            let matrix = square(library, input);
            let store = library.store_mut();
            let same = same(store).term();
            let truth = Boolean::encode(&true, store).term();
            applied(store, function, &[same, same, truth, matrix, matrix])
        })
    };
    let pair = SharingPair {
        rule: "what does not depend on a binder is computed outside it".into(),
        unshared: product_of(unshared),
        shared: product_of(shared),
        input: Input { size: 8, pattern: Pattern::Alternating },
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        at_least_percent: 140,
    };
    let gap = pair.check(&mut library, FUEL).unwrap_or_else(|failure| panic!("{failure}"));
    println!("transposed for every row: {} beta-steps, once: {}", gap.unshared, gap.shared);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn products_of_binary_matrices_agree_with_their_reference(
        left in proptest::array::uniform2(proptest::array::uniform3(0_u64..300)),
        right in proptest::array::uniform3(proptest::array::uniform2(0_u64..300)),
        column in proptest::array::uniform3(0_u64..300),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let matrices = components.data.matrix;
        let store = library.store_mut();
        let left = Specified::<Matrix<Binary, 2, 3>>::value(binary(left), store);
        let right = Specified::<Matrix<Binary, 3, 2>>::value(binary(right), store);
        let column = Specified::<Vector<Binary, 3>>::value(column.map(Natural::from), store);
        let product = matrices.binary_multiply().apply(&left, store).apply(&right, store);
        let applied = matrices.binary_apply().apply(&left, store).apply(&column, store);
        let transposed = matrices.transpose().apply(&left, store);
        agrees(&mut library, &product)?;
        agrees(&mut library, &applied)?;
        agrees(&mut library, &transposed)?;
    }
}

#[test]
fn fixed_matrix_products_round_every_entry_once() {
    // At scale 2, entries of 3 units (0.75) make dot products of 4.5 units,
    // rounded to 5.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let matrices = components.data.matrix;
    let store = library.store_mut();
    let square = [[3, 3], [3, -5]].map(|row| row.map(Integer::from));
    let column = [3, 3].map(Integer::from);
    let applied = matrices.fixed_apply::<2, 2, 2>().apply_to(2, store);
    let applied = applied.apply_to(square.clone(), store).apply_to(column, store);
    let product = matrices.fixed_multiply::<2, 2, 2, 2>().apply_to(2, store);
    let product = product.apply_to(square.clone(), store).apply_to(square, store);
    // [18, -6] / 4 and [[18, -6], [-6, 34]] / 4, rounded half away from zero.
    assert_eq!(applied.reference(), Ok(&[5, -2].map(Integer::from)));
    let expected = [[5, -2], [-2, 9]].map(|row| row.map(Integer::from));
    assert_eq!(product.reference(), Ok(&expected));
    assert_agrees(&mut library, &applied);
    assert_agrees(&mut library, &product);
}

#[test]
fn a_fixed_matrix_product_costs_the_integer_one_and_a_rescale_of_every_entry() {
    // Over the integer form and the rescales of its entries on their own,
    // what is left is the walk of the map that rescales: from 6 to 16
    // beta-steps an entry here, as the rescales leave more or less of the
    // integer entries unbuilt.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let matrices = components.data.matrix;
    let rescale = components.fraction.fixed.rescale_rounded::<4>();
    let mut extras = Vec::new();
    for (scale, square) in
        [(2, [[3, 3], [3, -5]]), (4, [[24, -36], [100, 7]]), (6, [[0, 0], [0, 0]])]
    {
        let square = square.map(|row| row.map(Integer::from));
        let column = square[1].clone();
        let store = library.store_mut();
        let fixed_apply = matrices.fixed_apply::<4, 2, 2>().apply_to(scale, store);
        let fixed_apply =
            fixed_apply.apply_to(square.clone(), store).apply_to(column.clone(), store);
        let fixed_multiply = matrices.fixed_multiply::<4, 2, 2, 2>().apply_to(scale, store);
        let fixed_multiply =
            fixed_multiply.apply_to(square.clone(), store).apply_to(square.clone(), store);
        let integer_apply = matrices.integer_apply::<2, 2>().apply_to(square.clone(), store);
        let integer_apply = integer_apply.apply_to(column, store);
        let integer_multiply =
            matrices.integer_multiply::<2, 2, 2>().apply_to(square.clone(), store);
        let integer_multiply = integer_multiply.apply_to(square, store);
        assert_agrees(&mut library, &fixed_apply);
        assert_agrees(&mut library, &fixed_multiply);
        let mut rescales = |entries: Vec<Integer>| -> u64 {
            entries
                .into_iter()
                .map(|entry| {
                    let store = library.store_mut();
                    let rescaled = rescale.apply_to(scale, store).apply_to(entry, store);
                    beta_steps(&library, rescaled.term().term())
                })
                .sum()
        };
        let apply_rescales = rescales(integer_apply.reference().unwrap().to_vec());
        let multiply_rescales = rescales(integer_multiply.reference().unwrap().concat());
        let steps = |term: lambda_term::TermId| i64::try_from(beta_steps(&library, term)).unwrap();
        let apply_extra = steps(fixed_apply.term().term())
            - steps(integer_apply.term().term())
            - i64::try_from(apply_rescales).unwrap();
        let multiply_extra = steps(fixed_multiply.term().term())
            - steps(integer_multiply.term().term())
            - i64::try_from(multiply_rescales).unwrap();
        extras.push([apply_extra, multiply_extra]);
    }
    assert!(
        extras
            .iter()
            .all(|[apply, multiply]| (0..=32).contains(apply) && (0..=64).contains(multiply)),
        "{extras:?}"
    );
}
