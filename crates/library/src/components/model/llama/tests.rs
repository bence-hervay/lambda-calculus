use lambda_term::NodeLimit;

use super::components::{
    Apply, Attend, Choose, Embed, Gated, HeldSamplingTable, Normalise, Reciprocal, Rescale,
    Residual, Rotate, Sample, Shift, Slice, SquaredGated,
};
use super::{
    EmbeddingTable, ForwardError, Fraction, GateTable, HeldLayer, LayerWeights, MatrixError,
    MatrixRole, ModelForward, ModelWeights, Multiplier, Places, PowerTable, RotaryTable, Shape,
    ShapeError, Size, Sizes, StepError, WeightMatrix, WeightsError, Widths,
};
use crate::components::control::sample::{LengthLimit, SamplingTable, TableOptions, TableTooLarge};
use crate::components::model::draws::Draws;
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::cost::law::{Pattern, Seed};
use crate::encoding::Encoding;
use crate::evaluation::{
    Application, Component, ComponentIdentity, Evaluator, Held, HeldName, Kept, Observer, Output,
    Passed, SharedValue, Stage, Staged, StagedError, TermCell, native,
};
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::testing::FUEL;
use crate::{StandardLibrary, TokenId};

/// `value` held under a name of no meaning.
fn held<T>(value: T) -> Held<T> {
    Held::new(HeldName::new("test"), value)
}

/// `rows` kept under a name of no meaning.
fn kept(rows: &[&[Integer]]) -> Kept<Vec<Integer>> {
    Kept::with_entries(HeldName::new("test"), rows.iter().map(|row| row.to_vec()).collect())
}

fn shift_rounded(x: &Integer, places: Places) -> Integer {
    native::<Shift>((x, &places))
}

fn rescale(x: &Integer, multiplier: &Multiplier) -> Integer {
    native::<Rescale>((x, multiplier))
}

fn reciprocal(divisor: &Natural, fraction: Fraction) -> Natural {
    native::<Reciprocal>((&fraction, divisor))
}

fn normalise(
    stream: &[Integer],
    epsilon: &Natural,
    fraction: Fraction,
    places: Places,
) -> Vec<Integer> {
    native::<Normalise>((epsilon, &fraction, &places, &stream.to_vec()))
}

fn rotate(vector: &[Integer], row: &[(Integer, Integer)], fraction: Fraction) -> Vec<Integer> {
    native::<Rotate>((&fraction, &held(row.to_vec()), &vector.to_vec()))
}

fn apply(matrix: &WeightMatrix, x: &[Integer]) -> Vec<Integer> {
    native::<Apply>((&held(matrix.clone()), &x.to_vec()))
}

fn gated(gate: &[Integer], up: &[Integer], gates: &GateTable, places: Places) -> Vec<Integer> {
    native::<Gated>((&held(gates.clone()), &places, &gate.to_vec(), &up.to_vec()))
}

fn squared_gated(gate: &[Integer], up: &[Integer], places: Places) -> Vec<Integer> {
    native::<SquaredGated>((&places, &gate.to_vec(), &up.to_vec()))
}

fn residual(stream: &[Integer], added: &[Integer]) -> Vec<Integer> {
    native::<Residual>((&stream.to_vec(), &added.to_vec()))
}

fn choose(logits: &[Integer]) -> TokenId {
    native::<Choose>((&logits.to_vec(),))
}

/// The matrices of a block, out of their holders.
fn unheld(layer: &HeldLayer) -> LayerWeights {
    LayerWeights {
        query: layer.query.value().clone(),
        key: layer.key.value().clone(),
        value: layer.value.value().clone(),
        output: layer.output.value().clone(),
        gate: layer.gate.value().clone(),
        up: layer.up.value().clone(),
        down: layer.down.value().clone(),
    }
}

fn integers(values: &[i64]) -> Vec<Integer> {
    values.iter().map(|&value| Integer::from(value)).collect()
}

fn multiplier(multiplier: u64, shift: u64) -> Multiplier {
    Multiplier { multiplier: Natural::from(multiplier), shift }
}

/// `stream` normalised with no ε at the default widths.
fn normalised_by_default(stream: &[Integer]) -> Vec<Integer> {
    let widths = Widths::DEFAULT;
    normalise(stream, &Natural::zero(), widths.norm_reciprocal, widths.normalisation_places())
}

/// What `query` receives at `widths`.
fn attended(
    query: &[Integer],
    keys: &[&[Integer]],
    values: &[&[Integer]],
    powers: &PowerTable,
    widths: &Widths,
) -> Vec<Integer> {
    let (exponent, attended) = (widths.exponent_places(), widths.attended_places());
    let fraction = widths.attention_reciprocal_fraction();
    let (powers, keys, values) = (held(powers.clone()), kept(keys), kept(values));
    native::<Attend>((&exponent, &powers, &fraction, &attended, &query.to_vec(), &keys, &values))
}

const STORIES: Sizes = Sizes {
    width: 64,
    hidden: 172,
    layers: 5,
    heads: 8,
    key_value_heads: 4,
    vocabulary: 512,
    context: 512,
};

#[test]
fn stories260k_has_heads_of_eight_in_groups_of_two() {
    let shape = Shape::new(STORIES).expect("a shape");
    assert_eq!((shape.head_width(), shape.pairs(), shape.key_value_width()), (8, 4, 32));
    assert_eq!(shape.group(), 2);
}

#[test]
fn every_size_of_zero_is_named_in_its_error() {
    for size in Size::ALL {
        let mut sizes = STORIES;
        match size {
            Size::Width => sizes.width = 0,
            Size::Hidden => sizes.hidden = 0,
            Size::Layers => sizes.layers = 0,
            Size::Heads => sizes.heads = 0,
            Size::KeyValueHeads => sizes.key_value_heads = 0,
            Size::Vocabulary => sizes.vocabulary = 0,
            Size::Context => sizes.context = 0,
        }
        let error = Shape::new(sizes).expect_err("a size of zero");
        assert_eq!(error, ShapeError::Zero { size });
        assert!(error.to_string().contains(size.name()), "{error}");
    }
}

#[test]
fn sizes_that_do_not_divide_each_other_are_refused() {
    let heads = Shape::new(Sizes { heads: 6, ..STORIES });
    assert_eq!(heads, Err(ShapeError::HeadsDoNotDivideWidth { width: 64, heads: 6 }));
    let groups = Shape::new(Sizes { key_value_heads: 3, ..STORIES });
    assert_eq!(
        groups,
        Err(ShapeError::KeyValueHeadsDoNotDivideHeads { heads: 8, key_value_heads: 3 })
    );
    let odd = Shape::new(Sizes { width: 24, ..STORIES });
    assert_eq!(odd, Err(ShapeError::OddHeadWidth { head_width: 3 }));
}

#[test]
fn a_rescaled_half_goes_away_from_zero() {
    let rescaled = |x: i64, m: u64, s: u64| rescale(&Integer::from(x), &multiplier(m, s));
    assert_eq!(vec![rescaled(5, 1, 1), rescaled(-5, 1, 1)], integers(&[3, -3]));
    assert_eq!(vec![rescaled(7, 3, 2), rescaled(-7, 3, 2)], integers(&[5, -5]));
    assert_eq!(rescaled(-7, 0, 0), Integer::zero());
}

#[test]
fn a_shift_by_negative_places_multiplies() {
    assert_eq!(shift_rounded(&Integer::from(-3), Places(-2)), Integer::from(-12));
    assert_eq!(shift_rounded(&Integer::from(-6), Places(2)), Integer::from(-2));
}

#[test]
fn the_reciprocal_is_the_power_and_half_the_divisor_over_the_divisor() {
    // The numbers engineer's form, `(2^k + ⌊d/2⌋) / d` rounded down.
    for fraction in 0..12 {
        for divisor in 1..200_u64 {
            let power = 1_u64 << fraction;
            let expected = (power + divisor / 2) / divisor;
            let found = reciprocal(&Natural::from(divisor), Fraction(fraction));
            assert_eq!(found, Natural::from(expected), "2^{fraction} / {divisor}");
        }
    }
    assert_eq!(reciprocal(&Natural::zero(), Fraction(10)), Natural::zero());
}

#[test]
fn a_normalised_vector_is_the_vector_over_its_root() {
    // 3 and 4 at the residual's ten bits: the root is 5 · 2^10, and the
    // entries 0.6 and 0.8 at ten bits are 614.4 and 819.2.
    let stream = integers(&[3 << 10, -(4 << 10)]);
    let normalised = normalised_by_default(&stream);
    assert_eq!(normalised, integers(&[614, -819]));
    // A stream of zeros has a root of zero, and a reciprocal of zero.
    assert_eq!(normalised_by_default(&integers(&[0, 0])), integers(&[0, 0]));
}

#[test]
fn epsilon_is_added_under_the_root() {
    // 3² + 4² + 11 = 36: the root is 6, and its reciprocal at ten bits is
    // round(1024 / 6) = 171. At no bits after the point, 3 · 171 / 1024
    // and 4 · 171 / 1024 both round to one; at ten, the entries are
    // 3 · 171 and 4 · 171.
    let widths =
        Widths { norm_reciprocal: Fraction(10), normalised: Fraction(0), ..Widths::DEFAULT };
    let normalised = normalise(
        &integers(&[3, 4]),
        &Natural::from(11_u64),
        widths.norm_reciprocal,
        widths.normalisation_places(),
    );
    assert_eq!(normalised, integers(&[1, 1]));
    let widths =
        Widths { norm_reciprocal: Fraction(10), normalised: Fraction(10), ..Widths::DEFAULT };
    let normalised = normalise(
        &integers(&[3, 4]),
        &Natural::from(11_u64),
        widths.norm_reciprocal,
        widths.normalisation_places(),
    );
    assert_eq!(normalised, integers(&[513, 684]));
}

#[test]
fn the_rotary_table_holds_the_cosine_and_sine_of_every_pair() {
    let table = RotaryTable::new(3, 2, 10_000.0, Fraction(14));
    assert_eq!(table.positions(), 3);
    let row = |position| -> Vec<(i64, i64)> {
        table
            .row(position)
            .iter()
            .map(|(c, s)| (i64::try_from(c).unwrap(), i64::try_from(s).unwrap()))
            .collect()
    };
    assert_eq!(row(0), [(16_384, 0), (16_384, 0)]);
    // An angle of one radian, and of a hundredth: 10 000^(−2/4) = 0.01.
    assert_eq!(row(1), [(8_852, 13_787), (16_383, 164)]);
}

#[test]
fn the_first_position_turns_nothing_and_a_quarter_turn_swaps_a_pair() {
    let vector = integers(&[3, -5, 7, 11]);
    let still = [(Integer::from(1 << 14), Integer::zero())];
    assert_eq!(rotate(&vector, &still, Fraction(14)), vector);
    let quarter = [(Integer::zero(), Integer::from(1 << 14))];
    assert_eq!(rotate(&vector, &quarter, Fraction(14)), integers(&[5, 3, -11, 7]));
}

#[test]
fn the_power_table_halves_every_sixteen_distances_and_ends_in_zero() {
    let table = PowerTable::new(Fraction(4), Fraction(10));
    let get = |distance: u64| table.get(&Natural::from(distance));
    assert_eq!(table.entries().len(), 178);
    assert_eq!([get(0), get(16), get(32)], [1024, 512, 256].map(Natural::from));
    // 2^(10 − 176/16) is a half, which rounds up to one; after it zero.
    assert_eq!([get(176), get(177), get(178)], [1, 0, 0].map(Natural::from));
    assert_eq!(table.get(&(Natural::one() << 100)), Natural::zero());
}

#[test]
fn the_gate_function_is_zero_below_the_table_and_the_identity_above() {
    let table = GateTable::new(Fraction(8));
    assert_eq!(table.limit(), 4_096);
    let get = |g: i64| table.get(&Integer::from(g));
    // silu(1) = 0.731, silu(−1) = −0.269, at eight bits.
    assert_eq!(vec![get(0), get(256), get(-256)], integers(&[0, 187, -69]));
    assert_eq!(vec![get(-4_097), get(4_096), get(5_000)], integers(&[0, 4_096, 5_000]));
    let huge = Integer::from(1).shift_left(70);
    assert_eq!(table.get(&huge), huge);
    assert_eq!(table.get(&-huge.clone()), Integer::zero());
}

#[test]
fn every_row_is_rescaled_by_its_own_multiplier() {
    let rows = vec![integers(&[1, 2]), integers(&[3, -4])];
    let matrix = WeightMatrix::new(rows, vec![multiplier(1, 0), multiplier(3, 1)]).unwrap();
    // 17, and −9 · 3 / 2 = −13.5.
    assert_eq!(apply(&matrix, &integers(&[5, 6])), integers(&[17, -14]));
}

#[test]
fn one_position_receives_its_value_and_equal_scores_their_mean() {
    let widths = Widths::DEFAULT;
    let powers = PowerTable::new(widths.exponent, widths.power);
    let query = integers(&[3, 1]);
    let key = integers(&[1, 2]);
    let value = integers(&[100]);
    let one = attended(&query, &[&key], &[&value], &powers, &widths);
    assert_eq!(one, value);
    let other = integers(&[201]);
    let two = attended(&query, &[&key, &key], &[&value, &other], &powers, &widths);
    assert_eq!(two, integers(&[151]), "150.5, a half away from zero");
}

#[test]
fn a_score_past_the_table_receives_nothing() {
    let widths = Widths::DEFAULT;
    let powers = PowerTable::new(widths.exponent, widths.power);
    let query = integers(&[1 << 20]);
    let (near, far) = (integers(&[1 << 20]), integers(&[0]));
    let (kept, lost) = (integers(&[-37, 5]), integers(&[1_000, 1_000]));
    let received = attended(&query, &[&near, &far], &[&kept, &lost], &powers, &widths);
    assert_eq!(received, kept);
}

#[test]
fn the_gated_unit_is_the_gate_function_times_the_up_projection() {
    let widths = Widths::DEFAULT;
    let gates = GateTable::new(widths.gate);
    // silu(1) · 2 at eight bits: 187 · 512 / 256.
    let hidden =
        gated(&integers(&[256, -5_000]), &integers(&[512, 7]), &gates, widths.hidden_places());
    assert_eq!(hidden, integers(&[374, 0]));
}

#[test]
fn the_first_greatest_logit_is_chosen() {
    assert_eq!(choose(&integers(&[1, 5, 5, 2])), TokenId::new(1));
    assert_eq!(residual(&integers(&[1, 2]), &integers(&[-3, 4])), integers(&[-2, 6]));
}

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

/// A small shape: width 4, two heads of width 2.
fn small(key_value_heads: usize) -> Shape {
    Shape::new(Sizes {
        width: 4,
        hidden: 6,
        layers: 2,
        heads: 2,
        key_value_heads,
        vocabulary: 5,
        context: 4,
    })
    .expect("a shape")
}

/// A matrix of `rows × columns` weights of four bits, each row rescaled
/// by a multiplier of eight bits and a shift of ten.
fn drawn(draws: &mut Draws, rows: usize, columns: usize) -> WeightMatrix {
    let weights = draws.matrix(rows as u64, columns as u64);
    let multipliers = draws
        .vector(rows as u64)
        .into_iter()
        .map(|factor| Multiplier { multiplier: factor.magnitude(), shift: 10 })
        .collect();
    WeightMatrix::new(weights, multipliers).expect("a matrix")
}

/// The matrices of a block of `shape`, drawn.
fn block(draws: &mut Draws, shape: &Shape) -> LayerWeights {
    let (width, hidden, key_value) = (shape.width(), shape.hidden(), shape.key_value_width());
    LayerWeights {
        query: drawn(draws, width, width),
        key: drawn(draws, key_value, width),
        value: drawn(draws, key_value, width),
        output: drawn(draws, width, width),
        gate: drawn(draws, hidden, width),
        up: drawn(draws, hidden, width),
        down: drawn(draws, width, hidden),
    }
}

/// A model of `shape` with weights drawn from `seed`.
fn model(shape: Shape, seed: u64) -> ModelWeights {
    let mut draws = Draws::new(Pattern::Random(Seed(seed)), 1_000, 4);
    let layers = (0..shape.layers()).map(|_| block(&mut draws, &shape)).collect();
    let classifier = drawn(&mut draws, shape.vocabulary(), shape.width());
    let mut embedding = Draws::new(Pattern::Random(Seed(seed + 1)), 100, 12);
    let embedding = embedding.matrix(shape.vocabulary() as u64, shape.width() as u64);
    let embedding = EmbeddingTable::new(&embedding);
    let epsilon = Natural::from(10_u64);
    ModelWeights::new(shape, Widths::DEFAULT, embedding, layers, classifier, epsilon, 10_000.0)
        .expect("weights that fit")
}

fn run(weights: &ModelWeights, tokens: &[u32]) -> Vec<Vec<Integer>> {
    let mut forward = ModelForward::new(weights);
    tokens.iter().map(|&token| forward.step(TokenId::new(token)).expect("a step")).collect()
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

#[test]
fn a_token_past_the_vocabulary_or_past_the_context_changes_nothing() {
    let weights = model(small(1), 3);
    let mut forward = ModelForward::new(&weights);
    let first = forward.step(TokenId::new(2)).expect("a step");
    let past = forward.step(TokenId::new(5));
    assert_eq!(past, Err(ForwardError::TokenOutOfRange { token: TokenId::new(5), vocabulary: 5 }));
    assert_eq!(forward.position(), 1);
    for token in [0, 1, 4] {
        forward.step(TokenId::new(token)).expect("a step");
    }
    assert_eq!(forward.step(TokenId::new(0)), Err(ForwardError::ContextFull { context: 4 }));
    forward.reset();
    assert_eq!(forward.step(TokenId::new(2)), Ok(first));
}

#[test]
fn a_later_position_reads_the_earlier_ones() {
    let weights = model(small(1), 5);
    let [_, after_zero] = <[_; 2]>::try_from(run(&weights, &[0, 3])).unwrap();
    let [_, after_one] = <[_; 2]>::try_from(run(&weights, &[1, 3])).unwrap();
    assert_ne!(after_zero, after_one);
}

#[test]
fn a_key_value_head_shared_by_a_group_is_a_copy_of_it_for_every_head() {
    // The same model with one key-value head for both query heads, and
    // with a copy of its key and value rows for each.
    for seed in [7, 8, 9] {
        let shared = model(small(1), seed);
        let copies = |matrix: &WeightMatrix| {
            let (rows, multipliers): (Vec<_>, Vec<_>) = matrix
                .rows_with_multipliers()
                .map(|(row, multiplier)| (row.integers(), multiplier.clone()))
                .unzip();
            WeightMatrix::new(twice(rows), twice(multipliers)).expect("a matrix")
        };
        let layers = shared
            .layers()
            .iter()
            .map(|layer| LayerWeights {
                key: copies(layer.key.value()),
                value: copies(layer.value.value()),
                ..unheld(layer)
            })
            .collect();
        let embedding: Vec<Vec<Integer>> =
            (0..5).map(|token| shared.embedding(TokenId::new(token))).collect();
        let embedding = EmbeddingTable::new(&embedding);
        let apart = ModelWeights::new(
            small(2),
            Widths::DEFAULT,
            embedding,
            layers,
            shared.classifier().value().clone(),
            shared.epsilon().clone(),
            10_000.0,
        )
        .expect("weights that fit");
        let tokens = [4, 0, 2, 2];
        assert_eq!(run(&shared, &tokens), run(&apart, &tokens), "seed {seed}");
    }
}

/// `items` followed by a copy of them.
fn twice<T: Clone>(items: Vec<T>) -> Vec<T> {
    [items.clone(), items].concat()
}

/// The value `specified` reduces to, checked against its reference.
fn reduced<T: Encoding>(library: &mut Library, specified: &Specified<T>) -> T::Value
where
    T::Value: PartialEq + std::fmt::Debug,
{
    let value = library.evaluate(specified.term(), FUEL).expect("a normal form that decodes");
    assert_eq!(Ok(&value), specified.reference(), "the term and its reference");
    value
}

/// The keys or the values of the positions kept, a row a position.
type Rows = Vec<Vec<Integer>>;

#[test]
fn the_components_applied_one_at_a_time_compute_the_model() {
    // Every quantity of three positions of a drawn model with grouped
    // heads, each computed by one application of a component's term to
    // the values the ones before computed, as the emulator runs them.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let llama = components.model.llama;
    let weights = model(small(1), 11);
    let (shape, widths) = (*weights.shape(), *weights.widths());
    let head_width = shape.head_width();
    let mut forward = ModelForward::new(&weights);
    let mut kept: Vec<(Rows, Rows)> = vec![(Vec::new(), Vec::new()); shape.layers()];
    for (position, token) in [4, 0, 2].into_iter().enumerate() {
        let store = library.store_mut();
        let normalise = llama
            .normalise()
            .apply_to(weights.epsilon().clone(), store)
            .apply_to(widths.norm_reciprocal, store)
            .apply_to(widths.normalisation_places(), store);
        let attend = llama
            .attend()
            .apply_to(widths.exponent_places(), store)
            .apply_to(weights.powers().value().clone(), store)
            .apply_to(widths.attention_reciprocal_fraction(), store)
            .apply_to(widths.attended_places(), store);
        let rotate = llama
            .rotate()
            .apply_to(widths.rotary, store)
            .apply_to(weights.rotary_row(position).value().clone(), store);
        let gated = llama
            .gated()
            .apply_to(weights.gates().value().clone(), store)
            .apply_to(widths.hidden_places(), store);
        let mut stream = weights.embedding(TokenId::new(token));
        let run = |library: &mut Library,
                   function: &Specified<_>,
                   argument: Vec<Integer>|
         -> Vec<Integer> {
            let applied = function.apply_to(argument, library.store_mut());
            reduced(library, &applied)
        };
        for (layer, (keys, values)) in weights.layers().iter().zip(&mut kept) {
            let normalised = run(&mut library, &normalise, stream.clone());
            let product = |library: &mut Library, matrix: &WeightMatrix, x: &[Integer]| {
                let applied = llama
                    .apply()
                    .apply_to(matrix.clone(), library.store_mut())
                    .apply_to(x.to_vec(), library.store_mut());
                reduced(library, &applied)
            };
            let query = product(&mut library, layer.query.value(), &normalised);
            let query = run(&mut library, &rotate, query);
            let key = product(&mut library, layer.key.value(), &normalised);
            keys.push(run(&mut library, &rotate, key));
            values.push(product(&mut library, layer.value.value(), &normalised));
            let mut received = Vec::new();
            for head in 0..shape.heads() {
                let offset = (head / shape.group()) * head_width;
                let part = |rows: &[Vec<Integer>]| -> Vec<Vec<Integer>> {
                    rows.iter().map(|row| row[offset..][..head_width].to_vec()).collect()
                };
                let store = library.store_mut();
                let applied = attend
                    .apply_to(query[head * head_width..][..head_width].to_vec(), store)
                    .apply_to(part(keys), store)
                    .apply_to(part(values), store);
                received.extend(reduced(&mut library, &applied));
            }
            let added = product(&mut library, layer.output.value(), &received);
            let residual = |library: &mut Library, stream: Vec<Integer>, added: Vec<Integer>| {
                let store = library.store_mut();
                let applied = llama.residual().apply_to(stream, store).apply_to(added, store);
                reduced(library, &applied)
            };
            stream = residual(&mut library, stream, added);
            let normalised = run(&mut library, &normalise, stream.clone());
            let gate = product(&mut library, layer.gate.value(), &normalised);
            let up = product(&mut library, layer.up.value(), &normalised);
            let store = library.store_mut();
            let hidden = gated.apply_to(gate, store).apply_to(up, store);
            let hidden = reduced(&mut library, &hidden);
            let added = product(&mut library, layer.down.value(), &hidden);
            stream = residual(&mut library, stream, added);
        }
        let normalised = run(&mut library, &normalise, stream);
        let store = library.store_mut();
        let classifier = weights.classifier().value().clone();
        let logits = llama.apply().apply_to(classifier, store).apply_to(normalised, store);
        let logits = reduced(&mut library, &logits);
        assert_eq!(Ok(logits.clone()), forward.step(TokenId::new(token)), "position {position}");
        let choice = llama.choose().apply_to(logits.clone(), library.store_mut());
        assert_eq!(reduced(&mut library, &choice), choose(&logits));
    }
}

#[test]
fn the_squared_rectifier_squares_what_is_above_zero_and_drops_the_rest() {
    let gate = [3, -1, 0, 3].map(Integer::from);
    let up = [-5, 7, 9, 7].map(Integer::from);
    let unit = squared_gated(&gate, &up, Places(0));
    assert_eq!(unit, [-45, 0, 0, 63].map(Integer::from));
    // 63 / 4 is 15.75, and -45 / 4 is -11.25.
    assert_eq!(squared_gated(&gate, &up, Places(2)), [-11, 0, 0, 16].map(Integer::from));
}

/// The components a step applies directly, then the rows they are made of;
/// every other component of a step is a scalar operation.
const VECTORS: [&str; 9] = [
    "model_llama_embed",
    "model_llama_apply",
    "model_llama_normalise",
    "model_llama_rotate",
    "model_llama_slice",
    "model_llama_attend",
    "append",
    "model_llama_gated",
    "model_llama_residual",
];
/// A row of a product in its form has no parts: descended into, it is
/// computed natively.
const ROWS: [&str; 3] = ["accumulator_dot", "model_llama_mix", "integer_matrix_row_apply"];
const SCALARS: [&str; 9] = [
    "model_llama_multiply_add",
    "model_llama_rescale",
    "model_llama_scale",
    "model_llama_reciprocal",
    "binary_square_root",
    "model_llama_power",
    "model_llama_turn",
    "model_llama_gate_unit",
    "integer_add",
];

/// The level of a component: vectors, rows, scalars.
fn level(name: &str) -> usize {
    if VECTORS.contains(&name) {
        0
    } else if ROWS.contains(&name) {
        1
    } else {
        2
    }
}

/// The components that were compared, and how many applications of each.
#[derive(Default)]
struct Compared(std::collections::BTreeMap<&'static str, usize>);

impl Observer for Compared {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        if application.stage == Stage::Compare {
            *self.0.entry(application.component.name).or_default() += 1;
        }
    }
}

#[test]
fn at_every_level_a_step_agrees_with_the_terms_and_with_the_level_below() {
    // Three positions of a drawn model with grouped heads: every vector
    // component reduced and compared; then every one computed by its
    // parts, each part reduced and compared; then the rows computed by
    // theirs, every scalar operation reduced and compared. Each run gives
    // the logits of the native step.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = model(small(1), 13);
    let tokens = [4, 0, 2];
    let expected = run(&weights, &tokens);
    for compared in 0..3 {
        let policy = move |component: &ComponentIdentity| {
            if level(component.name) < compared { Stage::Descend } else { Stage::Compare }
        };
        let mut staged = Staged::with_observer(&mut library, policy, Compared::default(), FUEL);
        let mut forward = ModelForward::new(&weights);
        for (position, (&token, expected)) in tokens.iter().zip(&expected).enumerate() {
            let logits = forward.step_with(&mut staged, TokenId::new(token));
            assert_eq!(
                logits.as_ref(),
                Ok(expected),
                "compared at {compared}, position {position}"
            );
        }
        let names: Vec<&str> = staged.into_observer().0.into_keys().collect();
        let mut level_names: Vec<&str> = match compared {
            0 => VECTORS.to_vec(),
            1 => [&ROWS[..], &SCALARS[..]].concat(),
            _ => SCALARS.to_vec(),
        };
        if compared == 1 {
            level_names.retain(|name| name != &"model_llama_multiply_add");
        }
        level_names.sort_unstable();
        assert_eq!(names, level_names, "the components compared at {compared}");
    }
}

/// A small shape whose three query heads read one cache, as `SmolLM2`'s do.
fn three_heads_on_one_cache() -> Shape {
    Shape::new(Sizes {
        width: 6,
        hidden: 8,
        layers: 2,
        heads: 3,
        key_value_heads: 1,
        vocabulary: 5,
        context: 6,
    })
    .expect("a shape")
}

#[test]
fn every_component_agrees_at_every_position_with_three_heads_reading_one_cache() {
    // Five positions, every component compared at every level: the keys
    // and the values a head reads at the second position and after are
    // the ones the cache kept, read by the term, not only written.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let shape = three_heads_on_one_cache();
    let (layers, heads) = (shape.layers(), shape.heads());
    let weights = model(shape, 17);
    let tokens = [1, 4, 4, 0, 2];
    let expected = run(&weights, &tokens);
    for compared in 0..3 {
        let policy = move |component: &ComponentIdentity| {
            if level(component.name) < compared { Stage::Descend } else { Stage::Compare }
        };
        let mut staged = Staged::with_observer(&mut library, policy, Compared::default(), FUEL);
        let mut forward = ModelForward::new(&weights);
        for (position, (&token, expected)) in tokens.iter().zip(&expected).enumerate() {
            let logits = forward.step_with(&mut staged, TokenId::new(token));
            assert_eq!(
                logits.as_ref(),
                Ok(expected),
                "compared at {compared}, position {position}"
            );
        }
        let counts = staged.into_observer().0;
        if compared == 0 {
            let attended = counts.get("model_llama_attend").copied();
            assert_eq!(
                attended,
                Some(layers * heads * tokens.len()),
                "every head at every position"
            );
        } else {
            assert!(counts.contains_key("model_llama_power"), "the scores' powers compared");
        }
    }
}

/// `C` on `arguments` natively, reduced, and by its parts reduced, all
/// three the same.
fn agrees<'a, C: Component>(library: &mut Library, arguments: Passed<'a, C>) -> Output<C>
where
    Passed<'a, C>: Copy,
    Output<C>: PartialEq + std::fmt::Debug,
{
    let expected = native::<C>(arguments);
    let mut compared = Staged::new(library, |_: &ComponentIdentity| Stage::Compare, FUEL);
    assert_eq!(compared.apply::<C>(arguments).as_ref(), Ok(&expected), "{} reduced", C::NAME);
    let by_parts = |component: &ComponentIdentity| {
        if component.name == C::NAME { Stage::Descend } else { Stage::Compare }
    };
    let mut descended = Staged::new(library, by_parts, FUEL);
    assert_eq!(descended.apply::<C>(arguments).as_ref(), Ok(&expected), "{} by parts", C::NAME);
    expected
}

/// `n` activations of twelve bits drawn from `seed`.
fn activations(seed: u64, n: usize) -> Vec<Integer> {
    Draws::new(Pattern::Random(Seed(seed)), n as u64, 12).vector(n as u64)
}

/// `count` rows of `width` activations drawn from `seed`.
fn kept_rows(seed: u64, count: usize, width: usize) -> Kept<Vec<Integer>> {
    let rows = (0..count).map(|row| activations(seed + row as u64, width)).collect();
    Kept::with_entries(HeldName::new("rows"), rows)
}

#[test]
fn at_the_sizes_of_stories260k_every_component_of_a_block_agrees_with_its_term_and_its_parts() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let shape = Shape::new(STORIES).expect("a shape");
    let widths = Widths::DEFAULT;
    let weights = (shape.width() * (shape.width() + 1)) as u64;
    let mut draws = Draws::new(Pattern::Random(Seed(21)), weights, 4);
    let query = held(drawn(&mut draws, shape.width(), shape.width()));
    let stream = activations(22, shape.width());
    let product = agrees::<Apply>(&mut library, (&query, &stream));
    assert_eq!(product.len(), shape.width());
    let (epsilon, fraction) = (Natural::from(10_u64), widths.norm_reciprocal);
    let places = widths.normalisation_places();
    agrees::<Normalise>(&mut library, (&epsilon, &fraction, &places, &stream));
    let rotary = RotaryTable::new(shape.context(), shape.pairs(), 10_000.0, widths.rotary);
    let row = held(rotary.row(5).to_vec());
    agrees::<Rotate>(&mut library, (&widths.rotary, &row, &product));
    let powers = held(PowerTable::new(widths.exponent, widths.power));
    let (exponent, attended) = (widths.exponent_places(), widths.attended_places());
    let reciprocal = widths.attention_reciprocal_fraction();
    let head = activations(23, shape.head_width());
    let (keys, values) =
        (kept_rows(100, 16, shape.head_width()), kept_rows(200, 16, shape.head_width()));
    let arguments = (&exponent, &powers, &reciprocal, &attended, &head, &keys, &values);
    agrees::<Attend>(&mut library, arguments);
    let gates = held(GateTable::new(widths.gate));
    let (gate, up) = (activations(24, shape.hidden()), activations(25, shape.hidden()));
    agrees::<Gated>(&mut library, (&gates, &widths.hidden_places(), &gate, &up));
    agrees::<Residual>(&mut library, (&stream, &product));
    let logits = activations(26, shape.vocabulary());
    agrees::<Choose>(&mut library, (&logits,));
}

#[test]
fn at_the_sizes_of_smollm2_a_head_and_its_normalisation_agree_with_their_terms_and_parts() {
    // SmolLM2-135M: a width of 576, nine heads of 64.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let widths = Widths::DEFAULT;
    let (width, head_width) = (576, 64);
    let stream = activations(31, width);
    let (epsilon, fraction) = (Natural::from(10_u64), widths.norm_reciprocal);
    let places = widths.normalisation_places();
    agrees::<Normalise>(&mut library, (&epsilon, &fraction, &places, &stream));
    let rotary = RotaryTable::new(16, head_width / 2, 100_000.0, widths.rotary);
    let row = held(rotary.row(15).to_vec());
    agrees::<Rotate>(&mut library, (&widths.rotary, &row, &stream));
    let powers = held(PowerTable::new(widths.exponent, widths.power));
    let (exponent, attended) = (widths.exponent_places(), widths.attended_places());
    let reciprocal = widths.attention_reciprocal_fraction();
    let head = activations(32, head_width);
    let (keys, values) = (kept_rows(300, 16, head_width), kept_rows(400, 16, head_width));
    let arguments = (&exponent, &powers, &reciprocal, &attended, &head, &keys, &values);
    agrees::<Attend>(&mut library, arguments);
}

#[test]
fn a_step_whose_evaluator_fails_changes_nothing() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = model(small(1), 17);
    let expected = run(&weights, &[3, 1]);
    let mut forward = ModelForward::new(&weights);
    assert_eq!(forward.step(TokenId::new(3)).as_ref(), Ok(&expected[0]));
    // Attention is reduced on too little fuel, after the keys and values
    // of the first block are kept.
    let starved = |component: &ComponentIdentity| {
        if component.name == "model_llama_attend" { Stage::Reduce } else { Stage::Native }
    };
    let mut staged = Staged::new(&mut library, starved, lambda_reduce::Fuel::steps(10));
    let failed = forward.step_with(&mut staged, TokenId::new(1));
    assert!(
        matches!(&failed, Err(StepError::Evaluation(StagedError::Reduction { component, .. })) if component.name == "model_llama_attend"),
        "{failed:?}"
    );
    assert_eq!(forward.position(), 1);
    assert_eq!(forward.cache(0, 0).keys.len(), 1);
    assert_eq!(forward.step(TokenId::new(1)).as_ref(), Ok(&expected[1]));
}

/// The sampler's table at `temperature`, held with its term built in
/// `library`.
fn sampling_table(library: &mut Library, temperature: f64) -> HeldSamplingTable {
    let options = TableOptions { temperature, ..TableOptions::DEFAULT };
    let table = SamplingTable::exponential(options, LengthLimit::DEFAULT).expect("a table");
    let name = HeldName::new("sampling table");
    Sample::hold(name, table, library.store_mut(), DEFAULT_NODE_LIMIT).expect("a small table")
}

/// `count` tokens after `first`, every step's token drawn from its logits
/// by the sampler, through `evaluator`, the generator's state carried
/// from draw to draw.
fn generated<E: Evaluator>(
    evaluator: &mut E,
    weights: &ModelWeights,
    table: &HeldSamplingTable,
    first: u32,
    count: usize,
) -> Result<Vec<u32>, StepError<E::Error>> {
    let mut forward = ModelForward::new(weights);
    let (mut token, mut state) = (first, Natural::from(2_026_u64));
    let mut tokens = Vec::with_capacity(count);
    for _ in 0..count {
        let logits = forward.step_with(evaluator, TokenId::new(token))?;
        let (drawn, after) =
            evaluator.apply::<Sample>((table, &logits, &state)).map_err(StepError::Evaluation)?;
        token = u32::try_from(&drawn).expect("a token of the vocabulary");
        state = after;
        tokens.push(token);
    }
    Ok(tokens)
}

#[test]
fn a_generation_drawn_by_the_sampler_agrees_with_the_terms_at_every_position() {
    // Every component the step applies, and every draw, reduced and
    // compared, the cache read at every position after the first.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = model(small(1), 21);
    let table = sampling_table(&mut library, 4.0);
    let natively = generated(&mut crate::evaluation::Native, &weights, &table, 3, 4);
    let natively = natively.expect("a native generation");
    let compare = |_: &ComponentIdentity| Stage::Compare;
    let mut staged = Staged::with_observer(&mut library, compare, Compared::default(), FUEL);
    let compared = generated(&mut staged, &weights, &table, 3, 4);
    assert_eq!(compared.as_ref(), Ok(&natively));
    let draws = staged.into_observer().0.get("sample_logits").copied();
    assert_eq!(draws, Some(4), "every draw compared");
}

#[test]
fn a_token_is_drawn_from_logits_of_the_size_of_stories260k_as_the_sampler_draws_it() {
    // 512 logits spread over sixteen nats, at eight bits after the point,
    // drawn at two temperatures from two states.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let mut draws = Draws::new(Pattern::Random(Seed(260)), 1_000, 13);
    let logits = draws.vector(512);
    for temperature in [0.5, 1.0] {
        let table = sampling_table(&mut library, temperature);
        for state in [Natural::from(1_u64), Natural::from(987_654_321_u64)] {
            let expected = native::<Sample>((&table, &logits, &state));
            let mut compared =
                Staged::new(&mut library, |_: &ComponentIdentity| Stage::Compare, FUEL);
            let drawn = compared.apply::<Sample>((&table, &logits, &state));
            assert_eq!(drawn, Ok(expected), "at the temperature {temperature}");
        }
    }
}

#[test]
fn a_sampling_table_too_large_for_its_limit_builds_nothing() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let table = SamplingTable::exponential(TableOptions::DEFAULT, LengthLimit::DEFAULT).unwrap();
    let nodes = library.store().len();
    let name = HeldName::new("sampling table");
    let refused = Sample::hold(name, table, library.store_mut(), NodeLimit::nodes(10));
    assert!(matches!(refused, Err(TableTooLarge { .. })));
    assert_eq!(library.store().len(), nodes, "nothing built");
}

/// Every reduced application, in order: its component and what it cost.
#[derive(Default)]
struct Reductions(Vec<(&'static str, lambda_reduce::MachineMetrics)>);

impl Observer for Reductions {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        if let Some(metrics) = application.reduction {
            self.0.push((application.component.name, metrics));
        }
    }
}

/// Every application reduced as its term.
fn reduce_everything(_: &ComponentIdentity) -> Stage {
    Stage::Reduce
}

#[test]
fn recomputing_a_position_makes_the_applications_of_the_cached_steps_less_the_scores_before_it() {
    // The identity the table of the cache against recomputing is built on,
    // exact in every count of every application: recomputing position p
    // from the whole text is the cached steps at 1 to p, less the final
    // normalisation and the classifier before p. Each position is reduced
    // in a session of its own, as each step of the table is.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = model(three_heads_on_one_cache(), 29);
    let tokens = [3_u32, 1, 4, 1];
    let mut forward = ModelForward::new(&weights);
    let (mut expected, mut cached) = (Vec::new(), Vec::new());
    for (position, &token) in tokens.iter().enumerate() {
        let mut staged =
            Staged::with_observer(&mut library, reduce_everything, Reductions::default(), FUEL);
        cached = forward.step_with(&mut staged, TokenId::new(token)).expect("a cached step");
        let mut step = staged.into_observer().0;
        if position + 1 < tokens.len() {
            let scores: Vec<_> =
                step.split_off(step.len() - 2).iter().map(|(name, _)| *name).collect();
            assert_eq!(scores, [Normalise::NAME, Apply::NAME]);
        }
        expected.extend(step);
    }
    let mut again = ModelForward::new(&weights);
    let (last, text) = tokens.split_last().expect("a text");
    let mut recomputing = Vec::new();
    for &token in text {
        let mut staged =
            Staged::with_observer(&mut library, reduce_everything, Reductions::default(), FUEL);
        again.advance_with(&mut staged, TokenId::new(token)).expect("a position");
        recomputing.extend(staged.into_observer().0);
    }
    let mut staged =
        Staged::with_observer(&mut library, reduce_everything, Reductions::default(), FUEL);
    let recomputed = again.step_with(&mut staged, TokenId::new(*last)).expect("the last position");
    recomputing.extend(staged.into_observer().0);
    assert_eq!(recomputed, cached);
    assert_eq!(recomputing, expected);
}

#[test]
fn the_table_of_the_cache_counts_the_applications_a_step_makes() {
    let shape = three_heads_on_one_cache();
    let weights = model(shape, 31);
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let mut forward = ModelForward::new(&weights);
    let mut staged =
        Staged::with_observer(&mut library, reduce_everything, Reductions::default(), FUEL);
    forward.step_with(&mut staged, TokenId::new(2)).expect("a step");
    let mut counted = std::collections::BTreeMap::new();
    for (name, _) in staged.into_observer().0 {
        *counted.entry(name).or_default() += 1;
    }
    assert_eq!(counted, super::recompute::applications(&shape));
}

#[test]
fn a_slice_past_the_end_of_a_vector_is_shorter() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let (x, cell) = (integers(&[4, -5, 6, -7, 8]), TermCell::new());
    let x = SharedValue::new(&x, &cell);
    assert_eq!(agrees::<Slice>(&mut library, (&1, &2, x)), integers(&[-5, 6]));
    assert_eq!(agrees::<Slice>(&mut library, (&3, &4, x)), integers(&[-7, 8]));
    assert_eq!(agrees::<Slice>(&mut library, (&6, &1, x)), integers(&[]));
}

#[test]
fn a_token_past_the_embedding_looks_up_the_empty_row() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let table = held(EmbeddingTable::new(&[integers(&[1, 2]), integers(&[-3, 4])]));
    assert_eq!(agrees::<Embed>(&mut library, (&table, &1)), integers(&[-3, 4]));
    assert_eq!(agrees::<Embed>(&mut library, (&table, &2)), integers(&[]));
}

#[test]
fn a_session_after_a_step_holds_no_more_for_a_larger_vocabulary() {
    // One step of a model of a small and of a large vocabulary, every
    // application reduced and compared, in a session that compacts at
    // every run: once a last sum has run, the session holds what is live,
    // and the embedding and the classifier, held for one application, are
    // not.
    let mut live = Vec::new();
    for vocabulary in [16, 512] {
        let shape = Shape::new(Sizes {
            width: 16,
            hidden: 24,
            layers: 2,
            heads: 2,
            key_value_heads: 1,
            vocabulary,
            context: 2,
        })
        .expect("a shape");
        let mut draws = Draws::new(Pattern::Random(Seed(29)), 1 << 15, 4);
        let blocks = (0..shape.layers()).map(|_| block(&mut draws, &shape)).collect();
        let classifier = drawn(&mut draws, vocabulary, shape.width());
        let embedding = EmbeddingTable::new(&draws.matrix(vocabulary as u64, shape.width() as u64));
        let epsilon = Natural::from(10_u64);
        let weights =
            ModelWeights::new(shape, Widths::DEFAULT, embedding, blocks, classifier, epsilon, 1e4)
                .expect("weights that fit");
        let expected = run(&weights, &[3]);
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let compare = |_: &ComponentIdentity| Stage::Compare;
        let mut staged = Staged::new(&mut library, compare, FUEL)
            .compacting(lambda_reduce::CompactionPolicy::STRESS);
        let mut forward = ModelForward::new(&weights);
        assert_eq!(forward.step_with(&mut staged, TokenId::new(3)).as_ref(), Ok(&expected[0]));
        let x = vec![Integer::from(1); 2];
        let _ = staged.apply::<Residual>((&x, &x)).expect("a sum");
        live.push(staged.session_size().nodes);
    }
    // The large vocabulary's table alone is more than eight thousand
    // entries.
    assert!(live[1] < live[0] + 2_000, "{live:?}");
}

/// Machine integers drawn evenly from `−bound` to `bound` by a xorshift
/// generator.
struct MachineDraws(u64);

impl MachineDraws {
    fn take(&mut self, count: usize, bound: u32) -> Vec<i32> {
        let span = 2 * u64::from(bound) + 1;
        (0..count)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                i32::try_from(self.0 % span).expect("within the span") - bound as i32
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
    let mut draws = MachineDraws(0x9e37_79b9_7f4a_7c15);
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
