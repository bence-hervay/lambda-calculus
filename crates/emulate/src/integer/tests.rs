//! The integer operations against the library's native integers, the
//! tables against their formulas, and the integer pass against the float
//! pass it approximates.

use lambda_library::Integer;

use super::product::{Product, Rows};
use super::*;
use crate::model::{Classifier, FloatMatrix, FloatModel, TokenId};
use crate::sampling::SplitMix64;
use crate::testing::random_model;

#[test]
fn the_rounding_shift_is_the_librarys() {
    let mut generator = SplitMix64::new(7);
    let mut values: Vec<i128> = (-40..=40).collect();
    values.extend((0..200).map(|_| i128::from(generator.next_u64() as i64 >> 3)));
    for value in values {
        for shift in 0..12 {
            let library = Integer::from(value as i64).shift_right_rounded(u64::from(shift));
            assert_eq!(
                Integer::from(round_shift(value, shift) as i64),
                library,
                "{value} >> {shift}"
            );
        }
    }
}

#[test]
fn the_reciprocal_is_the_librarys_rounded_quotient() {
    for divisor in (1..300).chain([1 << 15, (1 << 20) + 3, 999_999]) {
        for bits in [0, 1, 8, 16, 30] {
            let library =
                Integer::from(1_i64 << bits).divide_rounded(&Integer::from(divisor as i64));
            assert_eq!(Some(Integer::from(reciprocal(divisor, bits) as i64)), library);
        }
    }
    assert_eq!(reciprocal(0, 16), 0);
}

#[test]
fn the_square_root_is_the_floor_of_the_root() {
    for value in (0..2_000_u128).chain([u128::MAX, u128::MAX - 1, 1 << 100, (1 << 100) - 1]) {
        let root = square_root(value);
        assert!(root * root <= value, "{value}");
        assert!((root + 1).checked_mul(root + 1).is_none_or(|square| square > value), "{value}");
    }
    let mut generator = SplitMix64::new(3);
    for _ in 0..1_000 {
        let value = u128::from(generator.next_u64()) << (generator.next_u64() % 60);
        let root = square_root(value);
        assert!(root * root <= value && (root + 1) * (root + 1) > value, "{value}");
    }
}

#[test]
fn a_multiplier_has_exactly_its_bits_and_is_the_nearest() {
    for factor in [1e-9, 0.001, 0.37, 0.5, 1.0, 1.5, 3.999_999, 234.5] {
        for bits in [8, 12, 16] {
            let multiplier = Multiplier::of(factor, bits);
            assert_eq!(64 - multiplier.multiplier.leading_zeros(), bits, "{factor} at {bits}");
            let error = (multiplier.factor() - factor).abs() / factor;
            assert!(error <= 2_f64.powi(-(bits as i32)), "{factor} at {bits}: {error}");
        }
    }
    assert_eq!(Multiplier::of(0.0, 16), Multiplier { multiplier: 0, shift: 0 });
    // A factor too large for sixteen bits at shift zero keeps all of them.
    assert_eq!(Multiplier::of(70_000.4, 16), Multiplier { multiplier: 70_000, shift: 0 });
    assert_eq!(rescale(10, Multiplier { multiplier: 3, shift: 2 }), 8, "30 / 4 = 7.5 → 8");
}

#[test]
fn a_row_is_quantised_by_its_own_step() {
    let matrix = FloatMatrix::new(3, 3, vec![0.5, -1.0, 0.25, 0.0, 0.0, 0.0, 3.0, 0.1, -1.4])
        .expect("3 × 3");
    let ternary = IntegerMatrix::quantise(
        &matrix,
        matrix::Quantisation { columns: None, bits: 2, factor: 1.0, multiplier_bits: 16 },
    );
    assert_eq!(ternary.row(0), [1, -1, 0], "0.5 is half a step, rounded away from zero");
    assert_eq!(ternary.row(1), [0, 0, 0]);
    assert_eq!(ternary.multiplier(1), Multiplier::default());
    assert_eq!(ternary.row(2), [1, 0, 0]);
    let wide = IntegerMatrix::quantise(
        &matrix,
        matrix::Quantisation {
            columns: Some(&[1.0, 2.0, 1.0]),
            bits: 8,
            factor: 1.0,
            multiplier_bits: 16,
        },
    );
    assert_eq!(wide.row(0), [32, -127, 16]);
    assert!((wide.multiplier(0).factor() - 2.0 / 127.0).abs() < 1e-6);
    let mut output = [0; 3];
    wide.apply(&[127, 0, 0], &mut output, Quantity::Query).expect("small");
    assert_eq!(output[0], 64, "row 0 · (127, 0, 0) = 32 · 127 at a step of 2/127");
}

#[test]
fn the_power_table_halves_every_two_to_the_exponent() {
    let table = PowerTable::new(Fraction(4), Fraction(10));
    assert_eq!(table.get(0), 1 << 10);
    assert_eq!(table.get(16), 1 << 9);
    assert_eq!(table.get(32), 1 << 8);
    assert_eq!(table.get(8), (1024.0 * 0.5_f64.sqrt()).round() as i64);
    assert_eq!(table.len(), 11 * 16 + 2);
    assert_eq!(table.get(11 * 16), 1, "2^(10 − 11) is a half, rounded away from zero");
    assert_eq!(table.get(11 * 16 + 1), 0);
    assert_eq!(table.get(u64::MAX), 0);
    assert!((1..table.len()).all(|d| table.get(d as u64) <= table.get(d as u64 - 1)));
}

#[test]
fn the_gate_table_is_silu_inside_and_its_limits_outside() {
    let table = GateTable::new(Fraction(8));
    let silu = |g: i64| {
        let x = g as f64 / 256.0;
        (256.0 * x / (1.0 + (-x).exp())).round() as i64
    };
    for g in [-4096, -4095, -300, -1, 0, 1, 77, 256, 4095] {
        assert_eq!(table.get(g), silu(g), "{g}");
    }
    assert_eq!((table.get(-4097), table.get(-1 << 40)), (0, 0));
    assert_eq!((table.get(4096), table.get(1 << 40)), (4096, 1 << 40));
    // The formula agrees at the edges, so the limits change nothing.
    assert_eq!((silu(-4097), silu(4096)), (0, 4096));
}

#[test]
fn a_rotary_row_is_the_rounded_cosine_and_sine() {
    assert_eq!(rotary_row(0, 2, 10_000.0, Fraction(14)), [(1 << 14, 0), (1 << 14, 0)]);
    let row = rotary_row(3, 2, 10_000.0, Fraction(14));
    let one = 16_384.0_f64;
    assert_eq!(row[0], ((one * 3_f64.cos()).round() as i64, (one * 3_f64.sin()).round() as i64));
    let angle = 3.0 / 100.0;
    assert_eq!(
        row[1],
        ((one * f64::cos(angle)).round() as i64, (one * f64::sin(angle)).round() as i64)
    );
}

#[test]
fn the_integer_pass_follows_the_float_pass_closely_at_wide_widths() {
    let model = random_model(11);
    let wide = QuantiseOptions {
        weight_bits: 16,
        classifier_bits: 16,
        multiplier_bits: 24,
        residual: Fraction(20),
        normalised: Fraction(20),
        norm_reciprocal_bits: 50,
        query: Fraction(16),
        key: Fraction(16),
        value: Fraction(20),
        rotary: Fraction(24),
        exponent: Fraction(16),
        power: Fraction(24),
        attention_reciprocal_bits: 24,
        attended: Fraction(20),
        gate: Fraction(16),
        up: Fraction(20),
        hidden: Fraction(20),
        logits: Fraction(20),
    };
    let integer = IntegerModel::quantise(&model, wide).expect("fits");
    let mut float_forward = crate::FloatForward::new(&model);
    let mut integer_forward = IntegerForward::new(&integer);
    for token in [1, 5, 19, 0, 7, 7, 3, 12, 2, 9, 4, 18] {
        let expected = float_forward.step(TokenId::new(token)).expect("in range").to_vec();
        let found = integer_forward.step(TokenId::new(token)).expect("in range");
        for (e, f) in expected.iter().zip(found) {
            let f = *f as f64 / 2_f64.powi(20);
            assert!(
                (f64::from(*e) - f).abs() < 2e-3 * (1.0 + f64::from(e.abs())),
                "{e} against {f}"
            );
        }
    }
    assert_eq!(
        integer_forward.step(TokenId::new(0)).map(<[i64]>::to_vec),
        Err(IntegerError::ContextFull { context: 12 })
    );
}

#[test]
fn a_step_past_the_vocabulary_changes_nothing_and_a_reset_starts_again() {
    let model = random_model(5);
    let integer = IntegerModel::quantise(&model, QuantiseOptions::DEFAULT).expect("fits");
    let mut forward = IntegerForward::new(&integer);
    assert_eq!(
        forward.step(TokenId::new(20)).map(<[i64]>::to_vec),
        Err(IntegerError::TokenOutOfRange { token: TokenId::new(20), vocabulary: 20 })
    );
    let first = forward.step(TokenId::new(3)).expect("in range").to_vec();
    forward.step(TokenId::new(4)).expect("in range");
    forward.reset();
    assert_eq!(forward.step(TokenId::new(3)).expect("in range"), first);
    assert!(forward.magnitudes().bits(Quantity::Residual) > 0);
}

#[test]
fn a_quantity_too_large_for_the_native_pass_is_refused_by_name() {
    let model = random_model(5);
    let huge = QuantiseOptions { residual: Fraction(64), ..QuantiseOptions::DEFAULT };
    assert_eq!(
        IntegerModel::quantise(&model, huge),
        Err(IntegerError::TooLarge { quantity: Quantity::Residual })
    );
    // Values that outgrow an i64 as the pass makes them.
    let wide = QuantiseOptions { value: Fraction(62), ..QuantiseOptions::DEFAULT };
    let integer = IntegerModel::quantise(&model, wide).expect("an embedding within an i64");
    assert_eq!(
        IntegerForward::new(&integer).step(TokenId::new(1)).map(<[i64]>::to_vec),
        Err(IntegerError::TooLarge { quantity: Quantity::Value })
    );
}

/// `Σ_j rows[i][j] · input[j]`, summed in 128 bits entry by entry.
fn defined_product(product: &Product<'_>) -> Vec<i128> {
    (0..product.row_count())
        .map(|row| {
            (0..product.columns)
                .map(|column| {
                    i128::from(product.rows.get(row * product.columns + column))
                        * i128::from(product.input[column])
                })
                .sum()
        })
        .collect()
}

#[test]
fn a_product_is_exact_whatever_its_sums_are_kept_in() {
    let mut generator = SplitMix64::new(23);
    let mut draw = |bits: u32| {
        let value = generator.next_u64() >> (64 - bits);
        (value as i64) - (1_i64 << (bits - 1))
    };
    for (columns, weight_bits, input_bits) in
        [(7, 9, 12), (300, 16, 20), (1000, 31, 31), (64, 32, 32), (50, 32, 33), (40, 12, 60)]
    {
        let weights: Vec<i32> =
            (0..3 * columns).map(|_| i32::try_from(draw(weight_bits)).expect("32 bits")).collect();
        let input: Vec<i64> = (0..columns).map(|_| draw(input_bits)).collect();
        let rows = Rows::Weights(MatrixWeights::Wide(&weights));
        let product = Product { rows, columns, input: &input };
        assert_eq!(product.native(), defined_product(&product), "{columns} × {input_bits}");
        // The same weights kept in sixteen bits, where they fit.
        let narrow: Option<Vec<i16>> = weights.iter().map(|&w| i16::try_from(w).ok()).collect();
        if let Some(narrow) = narrow {
            let rows = Rows::Weights(MatrixWeights::Narrow(&narrow));
            let narrowed = Product { rows, columns, input: &input };
            assert_eq!(narrowed.native(), product.native(), "{columns} × {input_bits}");
        }
    }
    // The extremes: every weight and every entry the least of 32 bits, and
    // of 16 bits for the weights.
    let weights = vec![i32::MIN; 4 * 1024];
    let input = vec![i64::from(i32::MIN); 1024];
    let rows = Rows::Weights(MatrixWeights::Wide(&weights));
    let product = Product { rows, columns: 1024, input: &input };
    assert_eq!(product.native(), vec![1024 * (1_i128 << 62); 4]);
    let weights = vec![i16::MIN; 4 * 1024];
    let rows = Rows::Weights(MatrixWeights::Narrow(&weights));
    let product = Product { rows, columns: 1024, input: &input };
    assert_eq!(product.native(), vec![1024 * (1_i128 << 46); 4]);
    // Activations, and an empty matrix.
    let activations: Vec<i64> = (0..60).map(|_| draw(50)).collect();
    let input: Vec<i64> = (0..20).map(|_| draw(40)).collect();
    let product = Product { rows: Rows::Activations(&activations), columns: 20, input: &input };
    assert_eq!(product.native(), defined_product(&product));
    let product = Product { rows: Rows::Activations(&[]), columns: 20, input: &input };
    assert!(product.native().is_empty());
}

#[test]
fn the_librarys_llama_computes_what_the_integer_pass_computes() {
    use lambda_library::components::model::llama::ModelForward;
    let model = random_model(5);
    let narrow = QuantiseOptions {
        weight_bits: 4,
        classifier_bits: 5,
        residual: Fraction(6),
        normalised: Fraction(7),
        norm_reciprocal_bits: 40,
        query: Fraction(5),
        exponent: Fraction(6),
        power: Fraction(14),
        gate: Fraction(5),
        ..QuantiseOptions::DEFAULT
    };
    // Weights of twenty bits are kept in thirty-two, the others in sixteen.
    let wide = QuantiseOptions::DEFAULT.with_widths(20, Fraction(12));
    for options in [QuantiseOptions::DEFAULT, narrow, wide] {
        let integer = IntegerModel::quantise(&model, options).expect("fits");
        let weights = integer.model_weights().expect("the library takes the model");
        let mut ours = IntegerForward::new(&integer);
        let mut theirs = ModelForward::new(&weights);
        // As many tokens as the context holds.
        for token in [3, 0, 19, 7, 7, 12, 1, 5, 9, 2, 18, 4] {
            let token = TokenId::new(token);
            let expected: Vec<Integer> =
                ours.step(token).expect("fits").iter().map(|&x| Integer::from(x)).collect();
            assert_eq!(theirs.step(token).expect("fits"), expected, "{options:?} at {token}");
        }
    }
}

/// The largest distance between the float pass's scores and the integer
/// pass's, read at `fraction`, over a few tokens.
fn largest_score_gap(model: &FloatModel, options: QuantiseOptions) -> (f64, u32) {
    let integer = IntegerModel::quantise(model, options).expect("fits");
    let mut float_forward = crate::FloatForward::new(model);
    let mut integer_forward = IntegerForward::new(&integer);
    let unit = 2_f64.powi(options.logits.0 as i32);
    let mut largest = 0.0_f64;
    for token in [1, 5, 19, 0, 7, 3].map(TokenId::new) {
        let expected = float_forward.step(token).expect("in range").to_vec();
        let found = integer_forward.step(token).expect("in range");
        for (e, &f) in expected.iter().zip(found) {
            largest = largest.max((f64::from(*e) - f as f64 / unit).abs());
        }
    }
    (largest, integer_forward.magnitudes().bits(Quantity::Root))
}

#[test]
fn a_stream_near_two_to_the_fifteen_needs_a_reciprocal_more_than_twenty_bits_finer() {
    // As in SmolLM2, one dimension of the stream far larger than the rest:
    // every token starts with 30,000 there, near 2^15, and its own
    // classifier.
    let small = random_model(7);
    let mut weights = small.weights().clone();
    weights.classifier = Classifier::Separate(weights.embedding.clone());
    let width = small.shape().width();
    let entries: Vec<f32> = weights
        .embedding
        .entries()
        .iter()
        .enumerate()
        .map(|(index, &entry)| if index % width == 0 { 30_000.0 } else { entry })
        .collect();
    weights.embedding = FloatMatrix::new(small.shape().vocabulary(), width, entries).expect("fits");
    let model = FloatModel::new(*small.shape(), small.constants(), weights).expect("fits");
    let widths = |reciprocal_past_residual: u32| QuantiseOptions {
        weight_bits: 16,
        classifier_bits: 16,
        residual: Fraction(18),
        normalised: Fraction(18),
        norm_reciprocal_bits: 18 + reciprocal_past_residual,
        query: Fraction(16),
        key: Fraction(16),
        value: Fraction(16),
        exponent: Fraction(8),
        power: Fraction(20),
        attended: Fraction(16),
        gate: Fraction(16),
        up: Fraction(16),
        hidden: Fraction(16),
        logits: Fraction(16),
        ..QuantiseOptions::DEFAULT
    };
    // The root reaches the residual's fraction and fifteen bits more, so a
    // reciprocal twenty bits finer than the residual keeps five bits of
    // it, and thirty-two keep seventeen.
    let (coarse, root) = largest_score_gap(&model, widths(20));
    let (fine, _) = largest_score_gap(&model, widths(32));
    assert_eq!(root, 18 + 15);
    assert!(coarse > 20.0 * fine, "{coarse} against {fine}");
    // Without the one large dimension the twelve bits more change nothing.
    let (small_coarse, small_root) = largest_score_gap(&small, widths(20));
    let (small_fine, _) = largest_score_gap(&small, widths(32));
    assert!(small_root <= 18 + 4);
    assert!(
        (small_coarse - small_fine).abs() < 0.1 * small_fine,
        "{small_coarse} against {small_fine}"
    );
}

#[test]
fn weights_of_sixteen_bits_or_fewer_take_two_bytes_each_and_wider_ones_four() {
    let model = random_model(5);
    for (bits, bytes) in [(2, 2), (12, 2), (16, 2), (17, 4), (31, 4)] {
        let options = QuantiseOptions::DEFAULT.with_widths(bits, Fraction(12));
        let integer = IntegerModel::quantise(&model, options).expect("fits");
        let matrices: Vec<&IntegerMatrix> = integer
            .layers()
            .iter()
            .flat_map(|layer| {
                [&layer.query, &layer.key, &layer.value, &layer.output].into_iter().chain([
                    &layer.gate,
                    &layer.up,
                    &layer.down,
                ])
            })
            .chain([integer.classifier()])
            .collect();
        let (mut weights, mut rows) = (0, 0);
        for matrix in matrices {
            let count = matrix.rows() * matrix.columns();
            assert_eq!(matrix.weights().bytes(), bytes * count, "{bits} bits");
            assert_eq!(matches!(matrix.weights(), MatrixWeights::Narrow(_)), bytes == 2);
            let read: Vec<i32> = (0..count).map(|index| matrix.weights().get(index)).collect();
            let rows_read: Vec<i32> = (0..matrix.rows()).flat_map(|row| matrix.row(row)).collect();
            assert_eq!(read, rows_read);
            (weights, rows) = (weights + count, rows + matrix.rows());
        }
        // The model keeps its weights at their width, a multiplier a row,
        // the matrices of its blocks, and its embedding.
        let multipliers = size_of::<Multiplier>() * rows;
        let blocks = size_of::<IntegerMatrix>() * 7 * model.shape().layers();
        let embedding = integer.embedding.bytes();
        assert_eq!(integer.heap_bytes(), bytes * weights + multipliers + blocks + embedding);
    }
}

#[test]
fn an_embedding_is_kept_in_the_narrowest_width_that_holds_every_entry() {
    let cases: [(Vec<i64>, usize); 3] = [
        (vec![1, -32_768, 32_767, 0], 2),
        (vec![1, -32_769, 0, 2_147_483_647], 4),
        (vec![1, 0, -(1 << 40), 5], 8),
    ];
    for (entries, width) in cases {
        let embedding = model::Embedding::new(entries.clone());
        let kind = match &embedding {
            model::Embedding::Narrow(_) => 2,
            model::Embedding::Wide(_) => 4,
            model::Embedding::Full(_) => 8,
        };
        assert_eq!(kind, width, "{entries:?}");
        let mut row = [0; 2];
        embedding.copy_row(2, &mut row);
        assert_eq!(row[..], entries[2..]);
    }
}
