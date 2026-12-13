//! The group's terms against their native definitions, reduced and by
//! parts, and the native definitions against the float family's
//! references.

use std::fmt::Debug;

use lambda_reduce::Fuel;

use super::classifier::{Classifier, ClassifierError, ClassifyOptions, RowBound, ScoreBounds};
use super::components::{
    ACTIVATION_BITS, Classify, Embed, FeedForward, Linear, RotateHalves, TernaryApply,
};
use super::{
    BfloatRows, ClassifierWeights, Embedding, FeedForwardParts, FeedForwardWeights,
    ScaledTernaryRows, ScoreBoundsTerm, SignedTrit, SignedTrits, TernaryMatrix, TernaryMatrixError,
    TernaryRow, Trit,
};
use super::{bfloat, held, small_classifier, small_embedding, small_streams};
use crate::ProductForm;
use crate::StandardLibrary;
use crate::components::ComponentGroup;
use crate::encoding::{DecodeError, DecodeStep, Encoding, Found};
use crate::evaluation::{
    Application, Component, ComponentIdentity, Evaluator, Held, HeldName, Lifetime, Observer,
    Output, Passed, PreparedValue, Rows, SharedValue, Stage, Staged, TermCell, native,
};
use crate::library::Library;
use crate::number::float::network;
use crate::number::{Floating, Integer};
use crate::reference::Specified;
use crate::testing::{FUEL, assert_agrees};
use crate::typed::{List, Pair, Signed, TermType};

type Double = Floating<53, 11>;
type Single = Floating<24, 8>;

/// Enough for the largest application here.
const STAGED_FUEL: Fuel = Fuel::steps(1_000_000_000);

/// The beta-steps of every application reduced.
#[derive(Default)]
struct Reduced(u64);

impl Observer for Reduced {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        self.0 += application.reduction.map_or(0, |metrics| metrics.beta_steps);
    }
}

/// `C` on `arguments` natively, reduced and compared, and by its parts,
/// each part reduced and compared: all three the same, and the whole
/// reduced. A component with no parts to apply reduces nothing by parts.
fn agrees<'a, C: Component>(library: &mut Library, arguments: Passed<'a, C>) -> Output<C>
where
    Passed<'a, C>: Copy,
    Output<C>: PartialEq + Debug,
{
    let expected = native::<C>(arguments);
    let whole = |_: &ComponentIdentity| Stage::Compare;
    let mut compared = Staged::with_observer(library, whole, Reduced::default(), STAGED_FUEL);
    assert_eq!(compared.apply::<C>(arguments).as_ref(), Ok(&expected), "{} reduced", C::NAME);
    assert!(compared.into_observer().0 > 0, "{} reduced", C::NAME);
    let by_parts = |component: &ComponentIdentity| {
        if component.name == C::NAME { Stage::Descend } else { Stage::Compare }
    };
    let mut descended = Staged::new(library, by_parts, STAGED_FUEL);
    assert_eq!(descended.apply::<C>(arguments).as_ref(), Ok(&expected), "{} by parts", C::NAME);
    expected
}

/// The vector of `numbers`, as `P` and `W`'s numbers.
fn numbers<const P: usize, const W: usize>(numbers: &[f64]) -> Vec<Floating<P, W>> {
    numbers
        .iter()
        .map(|&x| crate::number::float::specification::convert::<53, 11, P, W>(Double::from_f64(x)))
        .collect()
}

/// A rotary table of `(c, s)` pairs, held.
fn table<const P: usize, const W: usize>(
    turns: &[(f64, f64)],
) -> Held<Vec<(Floating<P, W>, Floating<P, W>)>> {
    let cosines = numbers::<P, W>(&turns.iter().map(|turn| turn.0).collect::<Vec<_>>());
    let sines = numbers::<P, W>(&turns.iter().map(|turn| turn.1).collect::<Vec<_>>());
    Held::new(HeldName::new("rotary table"), cosines.into_iter().zip(sines).collect())
}

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    assert!(components.model.bitnet.check(&mut library, FUEL).is_ok());
}

/// Two heads of four turned by a table of two, and a last entry that
/// stays: entry `i` of each head with entry `i + 2`, by the float
/// family's turn.
fn turns_by_halves<const P: usize, const W: usize>(library: &mut Library) {
    let turns = table::<P, W>(&[(0.6, 0.8), (-0.28, 0.96)]);
    let x = numbers::<P, W>(&[1.0, 2.0, 3.0, 4.0, -5.0, 6.5, 7.0, -8.0, 9.0]);
    let turned = agrees::<RotateHalves<P, W>>(library, (&(), &turns, &x));
    let turn = |pair: usize, a: usize, b: usize| network::turn(turns.value()[pair], x[a], x[b]);
    let ((a0, b0), (a1, b1)) = (turn(0, 0, 2), turn(1, 1, 3));
    let ((a2, b2), (a3, b3)) = (turn(0, 4, 6), turn(1, 5, 7));
    assert_eq!(turned, [a0, a1, b0, b1, a2, a3, b2, b3, x[8]]);
    // A vector shorter than a head, and an empty table, leave it.
    let short = numbers::<P, W>(&[1.0, 2.0, 3.0]);
    assert_eq!(agrees::<RotateHalves<P, W>>(library, (&(), &turns, &short)), short);
    let none = table::<P, W>(&[]);
    assert_eq!(agrees::<RotateHalves<P, W>>(library, (&(), &none, &x)), x);
}

#[test]
fn a_rotation_by_halves_turns_entry_i_with_entry_i_plus_half_a_head() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    turns_by_halves::<53, 11>(&mut library);
    turns_by_halves::<24, 8>(&mut library);
}

#[test]
fn the_term_of_a_rotation_by_halves_leaves_what_has_no_turn() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let number = Single::from_f32;
    let store = library.store_mut();
    let format = Specified::value((), store);
    let short = components.model.bitnet.rotate_halves::<24, 8, 2, 3>();
    let applied = short
        .apply(&format, store)
        .apply_to([(number(0.6), number(0.8)), (number(1.0), number(0.0))], store)
        .apply_to([1.0, 2.0, 3.0].map(number), store);
    assert_eq!(applied.reference(), Ok(&[1.0, 2.0, 3.0].map(number)));
    assert_agrees(&mut library, &applied);
    let empty = components.model.bitnet.rotate_halves::<24, 8, 0, 3>();
    let store = library.store_mut();
    let format = Specified::value((), store);
    let applied = empty
        .apply(&format, store)
        .apply_to([], store)
        .apply_to([1.0, 2.0, 3.0].map(number), store);
    assert_eq!(applied.reference(), Ok(&[1.0, 2.0, 3.0].map(number)));
    assert_agrees(&mut library, &applied);
}

/// The row of the weights `weights`.
fn row(weights: &[i8]) -> TernaryRow {
    weights.iter().map(|&weight| Trit::from_value(i64::from(weight)).expect("a trit")).collect()
}

#[test]
fn a_row_packs_four_weights_a_byte_and_gives_them_back_in_order() {
    for length in [0, 1, 3, 4, 5, 8, 9, 31] {
        let weights: Vec<i8> =
            (0..length).map(|column| [1, -1, 0, -1, 1, 1, 0][column % 7]).collect();
        let packed = row(&weights);
        assert_eq!(packed.len(), length);
        assert_eq!(packed.is_empty(), length == 0);
        assert_eq!(packed.values(), weights);
        for (column, &weight) in weights.iter().enumerate() {
            assert_eq!(packed.get(column).value(), weight);
        }
    }
    assert_eq!(Trit::ALL.map(Trit::value), [-1, 0, 1]);
    assert_eq!(Trit::from_value(2), None);
    assert_eq!(format!("{:?}", row(&[1, 0, -1])), "[1, 0, -1]");
}

#[test]
#[should_panic(expected = "column 4 of a row of 4")]
fn a_weight_past_the_end_of_a_row_is_a_broken_contract() {
    let _ = row(&[1, 1, 1, 1]).get(4);
}

#[test]
fn a_matrix_needs_a_row_and_rows_of_one_length() {
    let scale = Single::ONE;
    assert_eq!(TernaryMatrix::new(Vec::new(), scale), Err(TernaryMatrixError::NoRows));
    let ragged = TernaryMatrix::new(vec![row(&[1, 0]), row(&[1]), row(&[])], scale);
    assert_eq!(ragged, Err(TernaryMatrixError::Ragged { row: 1, length: 1, columns: 2 }));
    assert_eq!(
        TernaryMatrixError::Ragged { row: 1, length: 1, columns: 2 }.to_string(),
        "row 1 of a ternary matrix has 1 weights where the first has 2"
    );
    assert_eq!(TernaryMatrixError::NoRows.to_string(), "a ternary matrix has no rows");
    let matrix = TernaryMatrix::new(vec![row(&[1, 0]), row(&[-1, 1])], scale).expect("a matrix");
    assert_eq!((matrix.columns(), matrix.count(), *matrix.scale()), (2, 2, scale));
}

#[test]
fn rows_and_matrices_go_through_their_terms_and_back() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let store = library.store_mut();
    let weights = row(&[1, -1, 0, 0, 1]);
    let term = SignedTrits::encode(&weights, store).term();
    assert_eq!(SignedTrits::decode(store, term), Ok(weights.clone()));
    // A row is the list of the integers of its weights.
    let integers: Vec<Integer> =
        weights.values().into_iter().map(|w| Integer::from(i64::from(w))).collect();
    assert_eq!(term, List::<Signed>::encode(&integers, store).term());
    let matrix = TernaryMatrix::new(vec![weights, row(&[0, 0, 0, 0, -1])], Single::from_f32(0.75))
        .expect("a matrix");
    let term = ScaledTernaryRows::<24, 8>::encode(&matrix, store).term();
    assert_eq!(ScaledTernaryRows::<24, 8>::decode(store, term), Ok(matrix));
}

#[test]
fn a_weight_other_than_minus_one_zero_or_one_is_no_trit() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let store = library.store_mut();
    let two = Signed::encode(&Integer::from(2), store).term();
    let integers = [1, 2, 0].map(Integer::from).to_vec();
    let term = List::<Signed>::encode(&integers, store).term();
    assert_eq!(
        SignedTrits::decode(store, term),
        Err(DecodeError::new(SignedTrit::signature(), Found::Body, two)
            .within(DecodeStep::Element(1)))
    );
    // Not a list at all names the row.
    let error = SignedTrits::decode(store, two).expect_err("an integer is no row");
    assert_eq!((error.expected, error.path), (SignedTrits::signature(), Vec::new()));
}

#[test]
fn a_matrix_term_without_rows_or_with_rows_of_two_lengths_is_no_matrix() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let store = library.store_mut();
    let scale = Single::ONE;
    let empty =
        Pair::<crate::typed::Float<24, 8>, List<SignedTrits>>::encode(&(scale, Vec::new()), store)
            .term();
    assert_eq!(
        ScaledTernaryRows::<24, 8>::decode(store, empty),
        Err(DecodeError::new(
            ScaledTernaryRows::<24, 8>::signature(),
            Found::Length { expected: 1, found: 0 },
            empty
        ))
    );
    let rows = vec![row(&[1, 0, 1]), row(&[1])];
    let ragged =
        Pair::<crate::typed::Float<24, 8>, List<SignedTrits>>::encode(&(scale, rows), store).term();
    let error = ScaledTernaryRows::<24, 8>::decode(store, ragged).expect_err("rows of two lengths");
    assert_eq!(error.found, Found::Length { expected: 3, found: 1 });
}

/// A matrix of five rows of seven weights with the scale `0.8125`, and an
/// input that is not all small.
fn small_linear_map<const P: usize, const W: usize>()
-> (Held<TernaryMatrix<P, W>>, Vec<Floating<P, W>>) {
    let weights: [[i8; 7]; 5] = [
        [1, -1, 0, 1, 1, 0, -1],
        [0, 0, 0, 0, 0, 0, 0],
        [-1, -1, -1, 1, 1, 1, 0],
        [1, 0, 0, 0, 0, 0, 0],
        [0, 1, -1, 0, -1, 1, 1],
    ];
    let rows = weights.iter().map(|weights| row(weights)).collect();
    let scale = numbers::<P, W>(&[0.8125])[0];
    let matrix = TernaryMatrix::new(rows, scale).expect("a matrix");
    let x = numbers::<P, W>(&[0.3, -1.7, 2.25, 0.001, -0.5, 1.0, 3.1]);
    (Held::new(HeldName::new("layer 0 query"), matrix), x)
}

/// The linear map as the float family's references and integer sums give
/// it, in the order the pass computes it.
fn linear_by_hand<const P: usize, const W: usize>(
    floor: Floating<P, W>,
    matrix: &TernaryMatrix<P, W>,
    x: &[Floating<P, W>],
) -> Vec<Floating<P, W>> {
    let (scale, integers) = network::quantize::<P, W>(ACTIVATION_BITS, floor, x);
    let factor = *matrix.scale() / scale;
    (0..matrix.count())
        .map(|row| matrix.row(row))
        .map(|row| {
            let sum: Integer = row
                .values()
                .into_iter()
                .zip(&integers)
                .map(|(weight, integer)| Integer::from(i64::from(weight)) * integer)
                .sum();
            Floating::from_integer(&sum) * factor
        })
        .collect()
}

fn linear_maps_agree<const P: usize, const W: usize>(library: &mut Library) {
    let floor = numbers::<P, W>(&[1e-5])[0];
    let (matrix, x) = small_linear_map::<P, W>();
    let applied = agrees::<Linear<P, W>>(library, (&(), &floor, &matrix, &x));
    assert_eq!(applied, linear_by_hand(floor, matrix.value(), &x));
    // Below the floor, and zeros.
    let small = numbers::<P, W>(&[1e-7, -2e-7, 0.0, 3e-8, 0.0, 0.0, -1e-9]);
    let applied = agrees::<Linear<P, W>>(library, (&(), &floor, &matrix, &small));
    assert_eq!(applied, linear_by_hand(floor, matrix.value(), &small));
}

#[test]
fn a_linear_map_is_its_quantisation_its_integer_rows_and_their_scaling_back() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    linear_maps_agree::<53, 11>(&mut library);
    linear_maps_agree::<24, 8>(&mut library);
}

/// Three matrices applied to one quantised vector, as the query, the key
/// and the value are, each through the staged evaluator by its parts.
fn three_matrices_read_one_preparation<const P: usize, const W: usize>(library: &mut Library) {
    let floor = numbers::<P, W>(&[1e-5])[0];
    let (query, x) = small_linear_map::<P, W>();
    let rows = |weights: &[[i8; 7]]| weights.iter().map(|weights| row(weights)).collect();
    let key = TernaryMatrix::new(rows(&[[1, 1, 1, 1, 1, 1, 1], [0, -1, 0, -1, 0, -1, 0]]), floor)
        .expect("a matrix");
    let value = TernaryMatrix::new(rows(&[[-1, 0, 1, 0, -1, 0, 1]]), numbers::<P, W>(&[3.5])[0])
        .expect("a matrix");
    // Held for each application, as a released model's matrices are.
    let key = Held::with_lifetime(HeldName::new("layer 0 key"), key, Lifetime::Application);
    let value = Held::with_lifetime(HeldName::new("layer 0 value"), value, Lifetime::Application);
    let (scale, integers) = network::quantize::<P, W>(ACTIVATION_BITS, floor, &x);
    let cells = (TermCell::new(), TermCell::new());
    let prepared = PreparedValue::new(SharedValue::new(&integers, &cells.0), &cells.1);
    let by_parts = |component: &ComponentIdentity| {
        if component.name == TernaryApply::<P, W>::NAME { Stage::Descend } else { Stage::Compare }
    };
    let mut staged = Staged::new(library, by_parts, STAGED_FUEL);
    for matrix in [&query, &key, &value] {
        let expected = native::<TernaryApply<P, W>>((&(), matrix, &scale, prepared));
        assert_eq!(
            staged.apply::<TernaryApply<P, W>>((&(), matrix, &scale, prepared)),
            Ok(expected)
        );
    }
    // The integers and their preparation, one root each for the step.
    assert_eq!(staged.roots_held_for_the_step(), 2);
    // The query as the linear map gives it from the vector.
    let mut staged = Staged::new(library, by_parts, STAGED_FUEL);
    let expected = native::<TernaryApply<P, W>>((&(), &query, &scale, prepared));
    assert_eq!(staged.apply::<Linear<P, W>>((&(), &floor, &query, &x)), Ok(expected));
}

#[test]
fn the_query_the_key_and_the_value_read_one_prepared_vector() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    three_matrices_read_one_preparation::<53, 11>(&mut library);
    three_matrices_read_one_preparation::<24, 8>(&mut library);
}

/// A feed-forward part eight wide with a hidden layer of twelve, its
/// weights drawn from `seed`, its matrices held for `lifetime`.
fn feed_forward_weights<const P: usize, const W: usize>(
    seed: u64,
    lifetime: Lifetime,
) -> FeedForwardWeights<P, W> {
    let mut state = seed;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut matrix = |rows: usize, columns: usize, scale: f64| {
        let rows = (0..rows)
            .map(|_| (0..columns).map(|_| Trit::ALL[(next() % 3) as usize]).collect())
            .collect();
        TernaryMatrix::new(rows, numbers::<P, W>(&[scale])[0]).expect("a matrix")
    };
    let gate = matrix(12, 8, 1.5);
    let up = matrix(12, 8, 0.8125);
    let down = matrix(8, 12, 2.75);
    let gains = numbers::<P, W>(&[1.0, 0.5, -2.0, 1.25, 0.75, 3.0, 1.0, -0.25]);
    let hidden_gains =
        numbers::<P, W>(&[0.5, 1.0, 1.5, 2.0, -1.0, 1.0, 0.25, 4.0, 1.0, 1.0, 0.5, 2.5]);
    FeedForwardWeights::new(2, gains, [gate, up, down], hidden_gains, lifetime)
}

/// The feed-forward part by the float family's references, in the order
/// of the pass.
fn feed_forward_by_hand<const P: usize, const W: usize>(
    epsilon: Floating<P, W>,
    floor: Floating<P, W>,
    parts: &FeedForwardWeights<P, W>,
    x: &[Floating<P, W>],
) -> Vec<Floating<P, W>> {
    let normalised = network::rms_norm(epsilon, parts.gains.value(), x);
    let (scale, integers) = network::quantize::<P, W>(ACTIVATION_BITS, floor, &normalised);
    let apply = |matrix: &TernaryMatrix<P, W>| {
        let factor = *matrix.scale() / scale;
        (0..matrix.count())
            .map(|row| matrix.row(row))
            .map(|row| {
                let sum: Integer = row
                    .values()
                    .into_iter()
                    .zip(&integers)
                    .map(|(weight, integer)| Integer::from(i64::from(weight)) * integer)
                    .sum();
                Floating::from_integer(&sum) * factor
            })
            .collect::<Vec<_>>()
    };
    let hidden = network::squared_gated_unit(&apply(parts.gate.value()), &apply(parts.up.value()));
    let hidden = network::rms_norm(epsilon, parts.hidden_gains.value(), &hidden);
    let added = linear_by_hand(floor, parts.down.value(), &hidden);
    network::vector_add(x, &added)
}

fn feed_forward_parts_agree<const P: usize, const W: usize>(library: &mut Library) {
    let [epsilon, floor] = <[_; 2]>::try_from(numbers::<P, W>(&[1e-5, 1e-5])).expect("two");
    let x = numbers::<P, W>(&[0.3, -1.7, 2.25, 0.001, -0.5, 1.0, 3.1, -0.02]);
    for lifetime in Lifetime::ALL {
        let parts = feed_forward_weights::<P, W>(0x2545_F491_4F6C_DD1D, lifetime);
        let held = held(parts.clone());
        let added = agrees::<FeedForward<P, W>>(library, (&(), &epsilon, &floor, &held, &x));
        assert_eq!(added, feed_forward_by_hand(epsilon, floor, &parts, &x));
    }
}

#[test]
fn a_feed_forward_part_is_its_norms_its_three_matrices_and_the_residual() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    feed_forward_parts_agree::<53, 11>(&mut library);
    feed_forward_parts_agree::<24, 8>(&mut library);
}

#[test]
fn the_parts_of_a_feed_forward_part_go_through_their_term_and_back_under_the_names_of_their_roles()
{
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let store = library.store_mut();
    let parts = feed_forward_weights::<24, 8>(7, Lifetime::Application);
    let term = FeedForwardParts::<24, 8>::encode(&parts, store).term();
    let decoded = FeedForwardParts::<24, 8>::decode(store, term).expect("the parts");
    assert_eq!(decoded.gate.name().as_str(), "gate");
    assert_eq!(parts.gate.name().as_str(), "layer 2 gate");
    let values = |parts: &FeedForwardWeights<24, 8>| {
        (
            parts.gains.value().clone(),
            parts.gate.value().clone(),
            parts.up.value().clone(),
            parts.hidden_gains.value().clone(),
            parts.down.value().clone(),
        )
    };
    assert_eq!(values(&decoded), values(&parts));
    // A part that is no matrix is named by its place.
    let gains = List::<crate::typed::Float<24, 8>>::encode(parts.gains.value(), store).term();
    let wrong = crate::encoding::scott::Constructors::new(&[5]).construct(0, &[gains; 5], store);
    let error = FeedForwardParts::<24, 8>::decode(store, wrong).expect_err("gains are no matrix");
    assert_eq!(error.path[0], DecodeStep::Field { constructor: "feed-forward part", position: 1 });
}

#[test]
fn the_classifier_is_its_two_passes_whole_and_by_parts() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let ClassifierWeights { factor, first_pass, bounds, embedding } = small_classifier::<11, 8>();
    let classifier = Classifier::<11, 8>::new(embedding.value(), ClassifyOptions::DEFAULT)
        .expect("a classifier");
    for stream in small_streams::<11, 8>() {
        let token = agrees::<Classify<11, 8>>(
            &mut library,
            (&(), &factor, &first_pass, &bounds, &embedding, &stream),
        );
        let expected = classifier.classify(embedding.value(), &stream).token;
        assert_eq!(usize::try_from(token).ok(), Some(expected));
    }
    for token in [0, 3, 4] {
        let row = agrees::<Embed<11, 8>>(&mut library, (&(), &embedding, &token));
        assert_eq!(row.len(), if token < 4 { 2 } else { 0 });
    }
}

/// Rows of `columns` drawn at scales from `2^−2` to `2^−7`, and a stream
/// from −4 to 4.
fn drawn_classifier(seed: u64, tokens: usize, columns: usize) -> (Embedding, Vec<f64>) {
    let mut state = seed;
    let mut draw = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        #[allow(clippy::cast_precision_loss)]
        let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
        2.0 * unit - 1.0
    };
    let rows: Vec<Vec<_>> = (0..tokens)
        .map(|token| {
            let scale = f64::from(1 << (2 + token % 6)).recip();
            (0..columns).map(|_| bfloat(draw() * scale)).collect()
        })
        .collect();
    let stream = (0..columns).map(|_| 4.0 * draw()).collect();
    (Embedding::new(rows).expect("rows of one length"), stream)
}

fn classify_is_the_classifier<const P: usize, const W: usize>(seed: u64) {
    let (embedding, stream) = drawn_classifier(seed, 300, 64);
    let stream = numbers::<P, W>(&stream);
    let classifier = Classifier::<P, W>::new(&embedding, ClassifyOptions::DEFAULT).unwrap();
    let expected = classifier.classify(&embedding, &stream);
    for form in [ProductForm::Plain, ProductForm::Tabled, ProductForm::Lookup] {
        let ClassifierWeights { factor, first_pass, bounds, embedding } =
            ClassifierWeights::<P, W>::new(
                embedding.clone(),
                ClassifyOptions::DEFAULT,
                form,
                Lifetime::Application,
            )
            .unwrap();
        let token =
            native::<Classify<P, W>>((&(), &factor, &first_pass, &bounds, &embedding, &stream));
        assert_eq!(usize::try_from(token).ok(), Some(expected.token), "{form:?}");
    }
}

#[test]
fn the_classify_component_finds_what_the_classifier_finds_in_either_format() {
    for seed in 1..=4 {
        classify_is_the_classifier::<53, 11>(seed);
        classify_is_the_classifier::<24, 8>(seed);
    }
}

#[test]
fn an_embedding_and_the_bounds_go_through_their_terms_and_back() {
    let mut store = lambda_term::TermStore::new();
    let table = small_embedding();
    let term = BfloatRows::encode(&table, &mut store).term();
    assert_eq!(BfloatRows::decode(&store, term), Ok(table));
    let bounds = small_classifier::<24, 8>().bounds.value().clone();
    let term = ScoreBoundsTerm::encode(&bounds, &mut store).term();
    assert_eq!(ScoreBoundsTerm::decode(&store, term), Ok(bounds));
    // A table without rows, and one of two lengths, is no embedding.
    let empty = List::<List<crate::typed::Float<8, 8>>>::encode(&Vec::new(), &mut store).term();
    let error = BfloatRows::decode(&store, empty).unwrap_err();
    assert_eq!(error.found, Found::Length { expected: 1, found: 0 });
    let ragged = vec![vec![bfloat(1.0)], vec![bfloat(1.0), bfloat(2.0)]];
    let ragged = List::<List<crate::typed::Float<8, 8>>>::encode(&ragged, &mut store).term();
    let error = BfloatRows::decode(&store, ragged).unwrap_err();
    assert_eq!(error.found, Found::Length { expected: 1, found: 2 });
    // A magnitude below zero is no bound.
    let negative = ScoreBounds {
        rows: vec![RowBound { shift: 0, magnitude: 1 }],
        ..small_classifier::<24, 8>().bounds.value().clone()
    };
    let mut term = ScoreBoundsTerm::encode(&negative, &mut store).term();
    let shape = <Pair<
        Pair<Pair<Signed, Signed>, Pair<crate::typed::Church, Signed>>,
        List<Pair<crate::typed::Church, Signed>>,
    >>::decode(&store, term)
    .unwrap();
    let wrong = (shape.0, vec![(0, Integer::from(-1))]);
    term = <Pair<
        Pair<Pair<Signed, Signed>, Pair<crate::typed::Church, Signed>>,
        List<Pair<crate::typed::Church, Signed>>,
    >>::encode(&wrong, &mut store)
    .term();
    assert_eq!(ScoreBoundsTerm::decode(&store, term).unwrap_err().found, Found::Body);
}

#[test]
fn a_form_that_holds_no_weight_of_the_width_is_refused() {
    let with = |weight_width| ClassifyOptions { weight_width, ..ClassifyOptions::DEFAULT };
    let made = |form, width| {
        ClassifierWeights::<24, 8>::new(small_embedding(), with(width), form, Lifetime::Session)
    };
    assert!(made(ProductForm::Lookup, 8).is_ok());
    assert!(made(ProductForm::Tabled, 15).is_ok());
    let error = made(ProductForm::Lookup, 15).unwrap_err();
    assert_eq!(error, ClassifierError::Form { form: ProductForm::Lookup, weight_width: 15 });
    assert_eq!(error.to_string(), "the lookup form holds no weight of 15 bits");
}
