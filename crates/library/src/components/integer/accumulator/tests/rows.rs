//! Rows written in each form, lookups and ternary blocks, and the weights a form refuses.

use super::*;

#[test]
fn a_weight_too_wide_read_from_machine_integers_is_refused_as_from_integers() {
    let weights = [4095_i32, -4095, 0, 0, -7, -4096];
    let rows: Vec<Vec<Integer>> = weights
        .chunks(3)
        .map(|row| row.iter().map(|&weight| Integer::from(i64::from(weight))).collect())
        .collect();
    let small = FormedMatrix::from_small(ProductForm::Lookup, 3, &weights);
    assert_eq!(small, FormedMatrix::new(ProductForm::Lookup, rows.clone()));
    assert!(matches!(small, Err(WeightTooWide { row: 1, column: 2, .. })));
    let wide = FormedMatrix::from_small(ProductForm::LookupWide, 3, &weights);
    assert_eq!(wide, FormedMatrix::new(ProductForm::LookupWide, rows));
    assert!(wide.is_ok());
}

#[test]
#[should_panic(expected = "rows of at least one weight")]
fn a_matrix_of_rows_of_no_weight_read_from_machine_integers_panics() {
    let _ = FormedMatrix::from_small(ProductForm::Digits, 0, &[1_i32]);
}

#[test]
fn a_weight_too_wide_for_the_lookup_form_is_told_where_it_is_and_what_the_form_holds() {
    let rows = vec![
        vec![Integer::from(4095), Integer::from(-4095)],
        vec![Integer::from(0), Integer::from(-7), Integer::from(-4096)],
    ];
    let error = FormedMatrix::new(ProductForm::Lookup, rows.clone()).unwrap_err();
    let expected = WeightTooWide {
        form: ProductForm::Lookup,
        row: 1,
        column: 2,
        weight: Integer::from(-4096),
        maximum: Natural::from(4095_u64),
    };
    assert_eq!(error, expected);
    assert_eq!(
        error.to_string(),
        "the weight -4096 in row 1, column 2 is wider than the 4095 the lookup form holds"
    );
    // The wide lookup form holds it, and every form that compiles its
    // rows.
    for form in ProductForm::ALL {
        let bounded =
            matches!(form, ProductForm::Lookup | ProductForm::LookupWide | ProductForm::Ternary);
        assert_eq!(form.maximum_weight().is_some(), bounded, "{form}");
    }
    assert_eq!(ProductForm::Ternary.maximum_weight(), Some(Natural::one()));
    assert!(FormedMatrix::new(ProductForm::Digits, rows.clone()).is_ok());
    assert!(FormedMatrix::new(ProductForm::LookupWide, rows).is_ok());
    let widest = vec![vec![Integer::from(262_143), Integer::from(-262_144)]];
    let error = FormedMatrix::new(ProductForm::LookupWide, widest).unwrap_err();
    assert_eq!((error.column, error.maximum), (1, Natural::from(262_143_u64)));
}

#[test]
fn a_row_of_lookups_writes_each_weight_once_and_a_node_for_every_other() {
    // As a row is entered for its application, its weights repeat from row
    // to row and are entered once; what is new in a row is its spine.
    let mut store = lambda_term::TermStore::new();
    let weights: Vec<Integer> = (0..576).map(|column| Integer::from(column % 7 - 3)).collect();
    let row = <LookupRow<3, 2>>::encode(&weights, &mut store).term();
    let one = <LookupRow<3, 2>>::encode(&weights[..7].to_vec(), &mut store).term();
    let size = |term| TermSize::of(&store, term).graph_nodes;
    assert_eq!(size(row), size(one) + 576 - 7);
}

#[test]
fn a_row_over_the_alphabet_of_its_weights_adds_its_spine_and_nothing_more() {
    // A store that keeps the term of every distinct weight, as an evaluator
    // does from row to row, builds every further row on top of it: in the
    // lookup form a node a weight and two more, and in the forms of lists
    // at most a cell of four nodes a weight.
    for form in [ProductForm::Lookup, ProductForm::LookupWide, ProductForm::Digits] {
        let mut store = lambda_term::TermStore::new();
        let alphabet: Vec<Typed<FormedWeight>> = (-4095_i64..=4095)
            .map(|weight| form.encode_weight(&Integer::from(weight), &mut store))
            .collect();
        let _ = form.row_of_weights(&[], &mut store);
        for row in 0..3_i64 {
            let weights: Vec<Typed<FormedWeight>> = (0..576_i64)
                .map(|column| (row * 576 + column) * 997 % 8191)
                .map(|index| alphabet[usize::try_from(index).expect("an index of the alphabet")])
                .collect();
            let before = store.len();
            let made = form.row_of_weights(&weights, &mut store);
            let added = store.len() - before;
            match form.maximum_weight() {
                Some(_) => assert_eq!(added, 576 + 2, "{form}, row {row}"),
                None => assert!(added <= 4 * 576, "{form}, row {row}: {added}"),
            }
            let expected: Vec<Integer> = (0..576_i64)
                .map(|column| Integer::from((row * 576 + column) * 997 % 8191 - 4095))
                .collect();
            assert_eq!(form.decode_row(&store, made.term()), Ok(expected), "{form}");
        }
    }
}

#[test]
fn a_ternary_row_over_its_blocks_adds_a_node_a_block_and_two_more() {
    // The ternary form writes its rows by blocks of four: a store that
    // holds the 81 blocks and the end, as an evaluator's does from row to
    // row, builds a row of 2,560 weights from the choices of its weights
    // as 640 nodes of blocks and two more, and reads it back.
    let form = ProductForm::Ternary;
    let mut store = lambda_term::TermStore::new();
    let trit = |index: i64| Integer::from(index.rem_euclid(3) - 1);
    let every_block: Vec<Integer> = (0..81_i64)
        .flat_map(|block| (0..4).map(move |place| trit(block / 3_i64.pow(place))))
        .collect();
    let _ = form.encode_row(&every_block, &mut store);
    let choices: Vec<Typed<FormedWeight>> =
        (-1_i64..=1).map(|weight| form.encode_weight(&Integer::from(weight), &mut store)).collect();
    for row in 0..3_i64 {
        let weights: Vec<i64> =
            (0..2_560_i64).map(|column| (row * 2_560 + column) * 7_919 % 3 - 1).collect();
        let encoded: Vec<Typed<FormedWeight>> = weights
            .iter()
            .map(|&weight| choices[usize::try_from(weight + 1).expect("a trit")])
            .collect();
        let before = store.len();
        let made = form.row_of_weights(&encoded, &mut store);
        assert_eq!(store.len() - before, 2_560 / 4 + 2, "row {row}");
        let expected: Vec<Integer> = weights.into_iter().map(Integer::from).collect();
        assert_eq!(form.decode_row(&store, made.term()), Ok(expected), "row {row}");
    }
}

#[test]
fn ternary_rows_of_the_edge_blocks_are_their_products() {
    // Blocks all zero, all of one sign and of both, as whole rows and
    // beside each other, and rows whose length is no multiple of four, the
    // last block padded with zeros: in blocks of four, through the form's
    // own product, every row read back as it was written. The product by
    // the tag is checked on such rows with the matrices of every form.
    let cases: [(&[&[i64]], &[i64]); 5] = [
        (
            &[
                &[0, 0, 0, 0, 0, 0, 0, 0],
                &[1, 1, 1, 1, 1, 1, 1, 1],
                &[-1, -1, -1, -1, -1, -1, -1, -1],
                &[0, 0, 0, 0, 1, 1, 1, 1],
                &[-1, -1, -1, -1, 0, 0, 0, 0],
                &[1, 1, 1, 1, -1, -1, -1, -1],
            ],
            &[3, -4, 1_000, 7, -2, 90_000, 0, -255],
        ),
        (
            &[&[0, 0, 0, 0, 0, 0, 0], &[1, 1, 1, 1, 1, 1, 1], &[-1, 0, 1, 1, -1, -1, -1]],
            &[127, -128, 5, 0, 1, -1, 64],
        ),
        (&[&[0, 0, 0, 0, 0], &[-1, -1, -1, -1, -1], &[0, 0, 0, 0, 1]], &[9, 8, 7, 6, -5]),
        (&[&[0], &[1], &[-1]], &[-77]),
        (&[&[0, 0], &[1, -1], &[1, 1]], &[100, 100]),
    ];
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let rows = components.integer.accumulator.ternary_rows::<4>();
    for (weights, vector) in cases {
        let matrix: Vec<Vec<Integer>> =
            weights.iter().map(|row| row.iter().map(|&w| Integer::from(w)).collect()).collect();
        let vector: Vec<Integer> = vector.iter().map(|&x| Integer::from(x)).collect();
        let store = library.store_mut();
        for row in &matrix {
            let written = ProductForm::Ternary.encode_row(row, store).term();
            assert_eq!(ProductForm::Ternary.decode_row(store, written).as_ref(), Ok(row));
        }
        let by_form = rows.apply_to(matrix, store).apply_to(vector.clone(), store);
        assert_agrees(&mut library, &by_form);
    }
}

#[test]
fn a_ternary_row_of_any_length_is_written_as_from_its_weights_and_read_back() {
    // Through the choices of its weights or from the weights themselves,
    // a row of every length from none to past two blocks is the same term,
    // its last block padded, and reads back as it was.
    let form = ProductForm::Ternary;
    let mut store = lambda_term::TermStore::new();
    for length in 0..=9_i64 {
        let weights: Vec<Integer> =
            (0..length).map(|column| Integer::from((column * 5 + length) % 3 - 1)).collect();
        let direct = form.encode_row(&weights, &mut store);
        let encoded: Vec<Typed<FormedWeight>> =
            weights.iter().map(|weight| form.encode_weight(weight, &mut store)).collect();
        let built = form.row_of_weights(&encoded, &mut store);
        assert_eq!(direct.term(), built.term(), "{length} weights");
        assert_eq!(form.decode_row(&store, direct.term()), Ok(weights), "{length} weights");
    }
}

#[test]
#[should_panic(expected = "a weight of a ternary row is the choice of −1, 0 or 1")]
fn a_weight_of_another_form_in_a_ternary_row_panics() {
    let mut store = lambda_term::TermStore::new();
    let weight = ProductForm::Lookup.encode_weight(&Integer::from(1), &mut store);
    let _ = ProductForm::Ternary.row_of_weights(&[weight], &mut store);
}

#[test]
fn a_weight_past_one_is_too_wide_for_the_ternary_form() {
    let rows =
        vec![vec![Integer::from(1), Integer::from(0)], vec![Integer::from(-1), Integer::from(2)]];
    let error = FormedMatrix::new(ProductForm::Ternary, rows).unwrap_err();
    assert_eq!((error.row, error.column, &error.maximum), (1, 1, &Natural::one()));
    assert_eq!(
        error.to_string(),
        "the weight 2 in row 1, column 1 is wider than the 1 the ternary form holds"
    );
}
