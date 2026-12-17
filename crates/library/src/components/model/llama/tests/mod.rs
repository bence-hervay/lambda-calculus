use lambda_term::NodeLimit;
use lambda_term::random::Xorshift;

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
use crate::number::integers;
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::testing::FUEL;
use crate::{StandardLibrary, TokenId};

mod arithmetic;
mod cache;
mod components;
mod forward;
mod sampling;
mod shape;
mod staged;
mod tables;
mod weights;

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
