//! The weights: matrices, the forms they are held in, and models read from machine integers.

use super::*;

#[test]
fn matrices_with_ragged_rows_or_missing_multipliers_are_refused() {
    assert_eq!(WeightMatrix::new(Vec::new(), Vec::new()), Err(MatrixError::NoRows));
    let ragged = WeightMatrix::new(
        vec![integers(&[1, 2]), integers(&[3])],
        vec![multiplier(1, 0), multiplier(1, 0)],
    );
    assert_eq!(ragged, Err(MatrixError::Ragged { row: 1, length: 1, columns: 2 }));
    let missing = WeightMatrix::new(vec![integers(&[1])], Vec::new());
    assert_eq!(missing, Err(MatrixError::Multipliers { rows: 1, multipliers: 0 }));
}

#[test]
fn a_matrix_is_held_in_the_narrowest_lookup_form_its_weights_fit() {
    let held = |weights: &[i64]| {
        WeightMatrix::new(vec![integers(weights)], vec![multiplier(1, 0)]).unwrap().form()
    };
    assert_eq!(held(&[4_095, -4_095, 0]), crate::ProductForm::Lookup);
    assert_eq!(held(&[4_096, -8_191, 1]), crate::ProductForm::LookupWide);
    assert_eq!(held(&[262_143, -262_143]), crate::ProductForm::LookupWide);
    assert_eq!(held(&[262_144, 1]), crate::ProductForm::Digits);
}

#[test]
fn weights_that_do_not_fit_the_shape_are_refused_with_the_matrix_named() {
    let shape = small(1);
    let fitting = model(shape, 1);
    let layers: Vec<LayerWeights> = fitting.layers().iter().map(unheld).collect();
    let embedding: Vec<Vec<Integer>> =
        (0..5).map(|token| fitting.embedding(TokenId::new(token))).collect();
    let classifier = fitting.classifier().value().clone();
    let make = |embedding: Vec<Vec<Integer>>, layers: Vec<LayerWeights>, classifier| {
        let (embedding, epsilon) = (EmbeddingTable::new(&embedding), Natural::zero());
        ModelWeights::new(shape, Widths::DEFAULT, embedding, layers, classifier, epsilon, 10_000.0)
    };
    let fewer = make(embedding.clone(), layers[..1].to_vec(), classifier.clone());
    assert_eq!(fewer, Err(WeightsError::Layers { layers: 1, expected: 2 }));
    let tokens = make(embedding[..4].to_vec(), layers.clone(), classifier.clone());
    assert_eq!(tokens, Err(WeightsError::Tokens { rows: 4, vocabulary: 5 }));
    let mut narrow = embedding.clone();
    narrow[3].pop();
    let narrow = make(narrow, layers.clone(), classifier.clone());
    assert_eq!(narrow, Err(WeightsError::EmbeddingRow { token: 3, length: 3, width: 4 }));
    let mut wrong = layers.clone();
    wrong[1].key = layers[1].query.clone();
    let error = make(embedding.clone(), wrong, classifier.clone()).expect_err("a key too tall");
    let size = WeightsError::Size {
        role: MatrixRole::Key,
        layer: Some(1),
        size: (4, 4),
        expected: (2, 4),
    };
    assert_eq!(error, size);
    assert!(error.to_string().contains("key matrix of block 1"), "{error}");
    let classifier = layers[0].gate.clone();
    let error = make(embedding, layers, classifier).expect_err("a classifier of the wrong size");
    assert!(matches!(error, WeightsError::Size { role: MatrixRole::Classifier, layer: None, .. }));
}

/// Machine integers drawn evenly from `−bound` to `bound` by a xorshift
/// generator.
struct MachineDraws(Xorshift);

impl MachineDraws {
    fn take(&mut self, count: usize, bound: u32) -> Vec<i32> {
        let span = 2 * u64::from(bound) + 1;
        (0..count)
            .map(|_| {
                i32::try_from(self.0.next_u64() % span).expect("within the span") - bound as i32
            })
            .collect()
    }
}

/// A model of `sizes` read from machine integers, as a released model's
/// file is: weights of fourteen bits and an embedding within sixteen. With
/// it, the number of its weights and entries of the embedding, and of its
/// rows.
fn read_model(sizes: Sizes) -> (ModelWeights, usize, usize) {
    let shape = Shape::new(sizes).expect("a shape");
    let mut draws = MachineDraws(Xorshift::new(0x9e37_79b9_7f4a_7c15));
    let (mut weights, mut rows) = (0, 0);
    let mut matrix = |draws: &mut MachineDraws, height: usize, width: usize| {
        (weights, rows) = (weights + height * width, rows + height);
        let multipliers = vec![Multiplier { multiplier: Natural::from(181_u64), shift: 7 }; height];
        WeightMatrix::from_small(width, &draws.take(height * width, 8191), multipliers)
            .expect("a matrix")
    };
    let (width, hidden, key_value) = (shape.width(), shape.hidden(), shape.key_value_width());
    let layers = (0..shape.layers())
        .map(|_| LayerWeights {
            query: matrix(&mut draws, width, width),
            key: matrix(&mut draws, key_value, width),
            value: matrix(&mut draws, key_value, width),
            output: matrix(&mut draws, width, width),
            gate: matrix(&mut draws, hidden, width),
            up: matrix(&mut draws, hidden, width),
            down: matrix(&mut draws, width, hidden),
        })
        .collect();
    let classifier = matrix(&mut draws, shape.vocabulary(), width);
    let entries = draws.take(shape.vocabulary() * width, 32_767);
    let embedding = EmbeddingTable::from_small(width, &entries);
    let epsilon = Natural::from(10_u64);
    let model =
        ModelWeights::new(shape, Widths::DEFAULT, embedding, layers, classifier, epsilon, 1e4)
            .expect("weights that fit");
    (model, weights + entries.len(), rows + shape.vocabulary())
}

#[test]
fn a_model_keeps_two_bytes_a_weight_and_a_few_words_a_row() {
    // Two models of one head width, so of the same tables, the second with
    // thirty times the weights: what it keeps more is two bytes a weight
    // and entry of the embedding, which all fit sixteen bits, and a few
    // words a row, not an integer and its digits each.
    let sizes = |width, hidden, layers, heads, vocabulary| Sizes {
        width,
        hidden,
        layers,
        heads,
        key_value_heads: heads / 2,
        vocabulary,
        context: 4,
    };
    let (small, small_weights, small_rows) = read_model(sizes(64, 128, 1, 2, 64));
    let (large, large_weights, large_rows) = read_model(sizes(256, 512, 2, 8, 512));
    let (weights, rows) = (large_weights - small_weights, large_rows - small_rows);
    assert!(weights > 30 * small_weights, "{weights} weights more");
    let grown = large.heap_bytes() - small.heap_bytes();
    assert!(grown >= 2 * weights, "{grown} bytes for {weights} weights");
    assert!(grown <= 2 * weights + 96 * rows, "{grown} bytes for {weights} weights in {rows} rows");
    // So the larger keeps at most two bytes a weight, 96 a row, and what
    // the smaller keeps in all, the tables of both among it.
    let bound = 2 * large_weights + 96 * large_rows + small.heap_bytes();
    assert!(large.heap_bytes() <= bound, "{} bytes", large.heap_bytes());
}

#[test]
fn matrices_and_embeddings_read_from_machine_integers_are_those_read_from_integers() {
    // Rows of weights that fit sixteen bits, thirty-two and neither, in the
    // form each suits: the lookup form, the wide one and digits.
    let integers = |values: &[i64]| -> Vec<Vec<Integer>> {
        values
            .chunks(3)
            .map(|row| row.iter().map(|&value| Integer::from(value)).collect())
            .collect()
    };
    let one = |rows: usize| vec![Multiplier { multiplier: Natural::one(), shift: 0 }; rows];
    for weights in [
        vec![4095_i64, -7, 0, 1, 2, -4095],
        vec![8191, -7, 0, 1, 262_143, -3],
        vec![4095, -7, 0, 1, 40_000, -3, 5_000_000_000, 2, 9, -32_768, 32_767, 6],
    ] {
        let rows = weights.len() / 3;
        let small = WeightMatrix::from_small(3, &weights, one(rows)).expect("a matrix");
        let read = WeightMatrix::new(integers(&weights), one(rows)).expect("a matrix");
        assert_eq!((small.form(), &small), (read.form(), &read));
        let table = EmbeddingTable::from_small(3, &weights);
        assert_eq!(table, EmbeddingTable::new(&integers(&weights)));
        assert_eq!((0..rows).map(|row| table.row(row)).collect::<Vec<_>>(), integers(&weights));
    }
    // Two bytes a weight of sixteen bits, four of thirty-two, and an
    // integer with its digits past that.
    let weights = [4095_i64, -7, 0, 1, 40_000, -3, 5_000_000_000, 2, 9];
    let matrix = WeightMatrix::from_small(3, &weights, one(3)).expect("a matrix");
    let bytes: Vec<usize> = (0..3).map(|row| matrix.row(row).heap_bytes()).collect();
    assert_eq!(bytes[..2], [6, 12]);
    assert!(bytes[2] >= 3 * size_of::<Integer>() + 3 * size_of::<u64>(), "{bytes:?}");
    // Weights that do not make whole rows, or rows without a multiplier
    // each, are refused as from integers.
    let ragged = WeightMatrix::from_small(3, &weights[..8], one(3));
    assert_eq!(ragged, Err(MatrixError::Ragged { row: 2, length: 2, columns: 3 }));
    let fewer = WeightMatrix::from_small(3, &weights, one(2));
    assert_eq!(fewer, Err(MatrixError::Multipliers { rows: 3, multipliers: 2 }));
    assert_eq!(WeightMatrix::from_small::<i64>(3, &[], one(0)), Err(MatrixError::NoRows));
}
