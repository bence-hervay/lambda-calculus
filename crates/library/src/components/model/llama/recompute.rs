//! What a step costs with the cache of keys and values, against the same
//! position recomputed from the whole text, at the sizes of stories260K
//! and of `SmolLM2`-135M: the tables the documentation of the group
//! includes.
//!
//! A step is a straight line of applications. Recomputing position `p`
//! from the whole text makes the applications of the steps with the cache
//! at positions 1 to `p`, less the final normalisation and the classifier
//! at every position before `p`, whose scores nobody reads; a test holds
//! that identity exactly on a small model. The tables add up its parts:
//! every part reduced once at its size, on inputs drawn as a released
//! model's are, and counted as often as a step makes it.

#[cfg(test)]
use std::collections::BTreeMap;
use std::fmt;

use lambda_reduce::{CollectionPolicy, Fuel, MachineMetrics, MachineOptions};
use lambda_term::TermId;

use super::components::{Append, Apply, Attend, Embed, Gated, Normalise, Residual, Rotate, Slice};
use super::shape::{Shape, Sizes};
use super::tables::{GateTable, PowerTable, RotaryTable};
use super::weights::{Multiplier, WeightMatrix};
use super::widths::Widths;
use crate::StandardLibrary;
use crate::components::model::draws::{Draws, normalised, quantised};
use crate::cost::CostError;
use crate::cost::law::{Pattern, Seed};
use crate::encoding::Encoding;
use crate::encoding::list::{CELL, CONSTRUCTORS, EMPTY};
use crate::evaluation::{
    Arguments, Component, Held, HeldName, Kept, Lifetime, Passed, SharedValue, TermCell,
};
use crate::library::{Library, NormalizeError};
use crate::number::{Integer, Natural};
use crate::typed::{Church, List, Signed};

/// The positions the tables give.
pub const POSITIONS: [usize; 4] = [1, 16, 64, 256];

/// The machine every part is reduced on: closed subterms shared, and a
/// collection whenever the heap has doubled from 64 objects, so that the
/// memory a part keeps is seen.
pub const COLLECTING: MachineOptions = MachineOptions {
    collection: CollectionPolicy {
        minimum_objects: 64,
        growth_factor: 2,
        young_objects: usize::MAX,
    },
    ..MachineOptions::DEFAULT
};

/// The most weights of a product reduced whole. A larger product is
/// reduced on as many of its first rows as hold this many weights and on
/// half as many, and its work taken on in a straight line through the two
/// to all its rows.
const MEASURED_WEIGHTS: usize = 1 << 15;

/// The bits of a weight and of a row's multiplier, as the emulation
/// quantises a released model, and the shift of every row.
const WEIGHT_BITS: u64 = 9;
const MULTIPLIER_BITS: u64 = 16;
const SHIFT: u64 = 28;

/// The places of the activations a part receives: ten after a
/// normalisation, eight for every other.
const NORMALISED_PLACES: u32 = 10;
const ACTIVATION_PLACES: u32 = 8;

/// The fuel of one part, far more than the largest needs.
const FUEL: Fuel = Fuel::steps(1 << 32);

/// A released model whose sizes the tables are drawn at.
struct Released {
    name: &'static str,
    sizes: Sizes,
    rotary_base: f64,
}

/// stories260K, as its llama2.c file states it.
const STORIES260K: Released = Released {
    name: "stories260K",
    sizes: Sizes {
        width: 64,
        hidden: 172,
        layers: 5,
        heads: 8,
        key_value_heads: 4,
        vocabulary: 512,
        context: 512,
    },
    rotary_base: 10_000.0,
};

/// `SmolLM2`-135M, as its configuration states it.
const SMOLLM2_135M: Released = Released {
    name: "SmolLM2-135M",
    sizes: Sizes {
        width: 576,
        hidden: 1536,
        layers: 30,
        heads: 9,
        key_value_heads: 3,
        vocabulary: 49_152,
        context: 8_192,
    },
    rotary_base: 100_000.0,
};

/// What reducing something cost.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Cost {
    /// Its beta-steps.
    pub beta_steps: u64,
    /// The machine's instructions.
    pub instructions: u64,
    /// The most objects that survived one collection, on [`COLLECTING`].
    pub peak_survivors: usize,
}

impl Cost {
    fn of(metrics: &MachineMetrics) -> Self {
        Self {
            beta_steps: metrics.beta_steps,
            instructions: metrics.instructions,
            peak_survivors: metrics.peak_survivors,
        }
    }

    /// `count` such reductions one after another, each by a machine of its
    /// own: their work adds up, their memory does not.
    const fn times(self, count: u64) -> Self {
        Self {
            beta_steps: self.beta_steps.saturating_mul(count),
            instructions: self.instructions.saturating_mul(count),
            peak_survivors: self.peak_survivors,
        }
    }

    /// This reduction and then `other`, by machines of their own.
    fn then(self, other: Self) -> Self {
        Self {
            beta_steps: self.beta_steps.saturating_add(other.beta_steps),
            instructions: self.instructions.saturating_add(other.instructions),
            peak_survivors: self.peak_survivors.max(other.peak_survivors),
        }
    }
}

/// When a step makes a part's applications.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum When {
    /// At every position.
    EveryPosition,
    /// Once, for the position whose scores are read.
    Read,
}

/// The rows of a product that were reduced, when it was not reduced
/// whole.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Scaled {
    /// The first rows reduced.
    pub rows: usize,
    /// The rows of the product.
    pub of: usize,
    /// What reducing those rows cost.
    pub measured: Cost,
}

/// One application of a part whose cost is the same at every position.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PartCost {
    /// The part at its size: `query 64 × 64`.
    pub part: String,
    /// How many times a step makes it.
    pub applications: u64,
    /// When.
    pub when: When,
    /// One application. If only some of its rows were reduced, its work
    /// is taken on in a straight line from them and half as many to all
    /// its rows, and its memory is theirs.
    pub cost: Cost,
    /// The rows reduced, if not all.
    pub scaled: Option<Scaled>,
}

/// One application of a part whose cost changes with the position: the
/// rotation by the position's angles, and a head's attention over the
/// positions kept.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PositionalCost {
    /// The part at its size: `attend, a head of 8`.
    pub part: String,
    /// How many times a step makes it.
    pub applications: u64,
    /// One application at each of the [`POSITIONS`], in order.
    pub costs: Vec<Cost>,
}

impl PositionalCost {
    /// One application at `position`: measured at the [`POSITIONS`], and
    /// between two of them in proportion to the distance from each, its
    /// memory that of the earlier.
    fn at(&self, position: usize) -> Cost {
        assert!(position > 0, "positions are counted from one");
        let measured = POSITIONS.iter().zip(&self.costs);
        let mut before = (POSITIONS[0], self.costs[0]);
        for (&next, &cost) in measured {
            if next == position {
                return cost;
            }
            if next > position {
                let (start, from) = before;
                let between = |a: u64, b: u64| {
                    let (span, along) = ((next - start) as u128, (position - start) as u128);
                    let a = a as u128;
                    let b = b as u128;
                    ((a * (span - along) + b * along + span / 2) / span) as u64
                };
                return Cost {
                    beta_steps: between(from.beta_steps, cost.beta_steps),
                    instructions: between(from.instructions, cost.instructions),
                    peak_survivors: from.peak_survivors,
                };
            }
            before = (next, cost);
        }
        panic!("position {position} is past the positions measured")
    }
}

/// What a step and its recomputation cost at the sizes of one model.
#[derive(Clone, PartialEq, Debug)]
pub struct ModelCosts {
    /// The model whose sizes these are.
    pub name: &'static str,
    /// Its sizes.
    pub sizes: Sizes,
    /// The parts that cost the same at every position, in the order of a
    /// step.
    pub parts: Vec<PartCost>,
    /// The parts whose cost changes with the position.
    pub positional: Vec<PositionalCost>,
}

impl ModelCosts {
    /// A step at `position`, one of the [`POSITIONS`], with the keys and
    /// values of the positions before it kept.
    ///
    /// # Panics
    ///
    /// Panics if `position` is not one of the [`POSITIONS`].
    #[must_use]
    pub fn cached(&self, position: usize) -> Cost {
        let index = POSITIONS.iter().position(|&p| p == position).expect("a position measured");
        let parts = self.parts.iter().map(|part| part.cost.times(part.applications));
        let positional =
            self.positional.iter().map(|part| part.costs[index].times(part.applications));
        parts.chain(positional).fold(Cost::default(), Cost::then)
    }

    /// Position `position` recomputed from the whole text: every part of
    /// every position up to it, and the scores of the last alone. The
    /// positional parts between the [`POSITIONS`] are estimated as
    /// [`PositionalCost`] says, so the result is exact only at the first.
    ///
    /// # Panics
    ///
    /// Panics if `position` is zero or past the last of the
    /// [`POSITIONS`].
    #[must_use]
    pub fn recomputed(&self, position: usize) -> Cost {
        let count = position as u64;
        let parts = self.parts.iter().map(|part| match part.when {
            When::EveryPosition => part.cost.times(part.applications * count),
            When::Read => part.cost.times(part.applications),
        });
        let positional = self
            .positional
            .iter()
            .flat_map(|part| (1..=position).map(move |at| part.at(at).times(part.applications)));
        parts.chain(positional).fold(Cost::default(), Cost::then)
    }

    /// Whether a part of the step was scaled from some of its rows.
    fn scaled(&self) -> bool {
        self.parts.iter().any(|part| part.scaled.is_some())
    }
}

/// What a step with the cache costs against the same position recomputed
/// from the whole text, at the sizes of stories260K and of `SmolLM2`-135M.
/// The documentation of the group includes them as tables, and a test
/// holds the tables to what the library measures.
#[derive(Clone, PartialEq, Debug)]
pub struct RecomputeCosts {
    /// One table a model.
    pub models: Vec<ModelCosts>,
}

impl RecomputeCosts {
    /// Measures every part at the sizes of both models.
    ///
    /// # Errors
    ///
    /// Fails if a part does not reduce within its fuel or does not fit the
    /// machine.
    pub fn standard() -> Result<Self, CostError> {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let models = [STORIES260K, SMOLLM2_135M]
            .iter()
            .map(|released| measure(&mut library, released))
            .collect::<Result<_, _>>()?;
        Ok(Self { models })
    }
}

/// What a part receives, at its size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Input {
    /// A matrix of `rows × columns` weights and a vector at `places`.
    Product { rows: usize, columns: usize, places: u32 },
    /// A vector of `width` entries to normalise.
    Normalise { width: usize },
    /// A vector of `width` entries to turn by the angles of a position.
    Rotate { width: usize },
    /// A head's query of `width` entries and the keys and values of the
    /// positions up to its own.
    Attend { width: usize },
    /// Two vectors of `width` entries to add.
    Residual { width: usize },
    /// `width` gates and as many up projections.
    Gated { width: usize },
    /// A token's row of an embedding of `rows` rows of `width` entries:
    /// the last row, which the lookup walks furthest for.
    Embed { rows: usize, width: usize },
    /// A vector cut into `pieces` heads of `width` entries, a slice a
    /// head.
    Cut { width: usize, pieces: usize },
    /// The vectors of `pieces` heads of `width` entries joined, from the
    /// last back, an append a head but the last.
    Join { width: usize, pieces: usize },
}

#[cfg(test)]
impl Input {
    /// The component applied.
    const fn component(self) -> &'static str {
        match self {
            Self::Product { .. } => Apply::NAME,
            Self::Normalise { .. } => Normalise::NAME,
            Self::Rotate { .. } => Rotate::NAME,
            Self::Attend { .. } => Attend::NAME,
            Self::Residual { .. } => Residual::NAME,
            Self::Gated { .. } => Gated::NAME,
            Self::Embed { .. } => Embed::NAME,
            Self::Cut { .. } => Slice::NAME,
            Self::Join { .. } => Append::NAME,
        }
    }

    /// The applications of the component that one of the part makes.
    const fn applications(self) -> usize {
        match self {
            Self::Cut { pieces, .. } => pieces,
            Self::Join { pieces, .. } => pieces - 1,
            Self::Product { .. }
            | Self::Normalise { .. }
            | Self::Rotate { .. }
            | Self::Attend { .. }
            | Self::Residual { .. }
            | Self::Gated { .. }
            | Self::Embed { .. } => 1,
        }
    }
}

/// How often a step makes a part, and when.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Count {
    /// This many times at every position, at the same cost.
    EveryPosition(usize),
    /// This many times at every position, at a cost that changes with it.
    ByPosition(usize),
    /// This many times, for the position whose scores are read.
    Read(usize),
}

/// The parts of a step of `shape`, in its order: what each is, what it
/// receives, how often a step makes it, and the number its inputs are
/// drawn from, its own, so that a part added does not change the inputs
/// of the others.
fn parts(shape: &Shape) -> Vec<(String, Input, Count, u64)> {
    let (width, hidden, layers) = (shape.width(), shape.hidden(), shape.layers());
    let (key_value, vocabulary) = (shape.key_value_width(), shape.vocabulary());
    let product = |rows, columns, places| Input::Product { rows, columns, places };
    let (normalised, activation) = (NORMALISED_PLACES, ACTIVATION_PLACES);
    let (every, by_position, read) = (Count::EveryPosition, Count::ByPosition, Count::Read);
    let (heads, key_value_heads, head) =
        (shape.heads(), shape.key_value_heads(), shape.head_width());
    vec![
        (
            format!("embed, a row of {width} of {vocabulary}"),
            Input::Embed { rows: vocabulary, width },
            every(1),
            13,
        ),
        (format!("normalise {width}"), Input::Normalise { width }, every(2 * layers), 0),
        (format!("query {width} × {width}"), product(width, width, normalised), every(layers), 1),
        (
            format!("key, value {key_value} × {width}"),
            product(key_value, width, normalised),
            every(2 * layers),
            2,
        ),
        (format!("rotate query {width}"), Input::Rotate { width }, by_position(layers), 3),
        (
            format!("rotate key {key_value}"),
            Input::Rotate { width: key_value },
            by_position(layers),
            4,
        ),
        (
            format!("key, value cut into {key_value_heads} heads"),
            Input::Cut { width: head, pieces: key_value_heads },
            every(2 * layers),
            14,
        ),
        (
            format!("query cut into {heads} heads"),
            Input::Cut { width: head, pieces: heads },
            every(layers),
            15,
        ),
        (
            format!("attend, a head of {}", shape.head_width()),
            Input::Attend { width: shape.head_width() },
            by_position(layers * shape.heads()),
            5,
        ),
        (
            format!("heads joined, {heads} of {head}"),
            Input::Join { width: head, pieces: heads },
            every(layers),
            16,
        ),
        (format!("output {width} × {width}"), product(width, width, activation), every(layers), 6),
        (format!("residual {width}"), Input::Residual { width }, every(2 * layers), 7),
        (
            format!("gate, up {hidden} × {width}"),
            product(hidden, width, normalised),
            every(2 * layers),
            8,
        ),
        (format!("gated {hidden}"), Input::Gated { width: hidden }, every(layers), 9),
        (format!("down {width} × {hidden}"), product(width, hidden, activation), every(layers), 10),
        (format!("final normalise {width}"), Input::Normalise { width }, read(1), 11),
        (
            format!("classifier {vocabulary} × {width}"),
            product(vocabulary, width, normalised),
            read(1),
            12,
        ),
    ]
}

/// The applications of every component a step of `shape` makes.
#[cfg(test)]
pub(super) fn applications(shape: &Shape) -> BTreeMap<&'static str, usize> {
    let mut counts = BTreeMap::new();
    for (_, input, count, _) in parts(shape) {
        let (Count::EveryPosition(times) | Count::ByPosition(times) | Count::Read(times)) = count;
        *counts.entry(input.component()).or_default() += times * input.applications();
    }
    counts
}

/// The tables and the constants every part of a model is drawn with.
struct Constants {
    widths: Widths,
    epsilon: Natural,
    powers: Held<PowerTable>,
    gates: Held<GateTable>,
    rotary: RotaryTable,
}

/// Every part of a step at the sizes of `released`, reduced.
fn measure(library: &mut Library, released: &Released) -> Result<ModelCosts, CostError> {
    let shape = Shape::new(released.sizes).expect("the sizes of a released model");
    let widths = Widths::DEFAULT;
    let last = POSITIONS[POSITIONS.len() - 1];
    let constants = Constants {
        widths,
        epsilon: Natural::from(10_u64),
        powers: Held::new(HeldName::new("powers"), PowerTable::new(widths.exponent, widths.power)),
        gates: Held::new(HeldName::new("gates"), GateTable::new(widths.gate)),
        rotary: RotaryTable::new(last, shape.pairs(), released.rotary_base, widths.rotary),
    };
    let (mut fixed, mut positional) = (Vec::new(), Vec::new());
    for (part, input, count, draws) in parts(&shape) {
        let seed = 1_000 * draws;
        match count {
            Count::EveryPosition(times) | Count::Read(times) => {
                let (cost, scaled) = reduce_part(library, &constants, input, 1, seed)?;
                let when =
                    if matches!(count, Count::Read(_)) { When::Read } else { When::EveryPosition };
                fixed.push(PartCost { part, applications: times as u64, when, cost, scaled });
            }
            Count::ByPosition(times) => {
                let costs = POSITIONS
                    .iter()
                    .map(|&position| {
                        let (cost, _) = reduce_part(library, &constants, input, position, seed)?;
                        Ok(cost)
                    })
                    .collect::<Result<_, CostError>>()?;
                positional.push(PositionalCost { part, applications: times as u64, costs });
            }
        }
    }
    Ok(ModelCosts { name: released.name, sizes: released.sizes, parts: fixed, positional })
}

/// One application of the part that receives `input` at `position`, on
/// inputs drawn from `seed`: what it cost, taken on to all its rows if only
/// some were reduced.
fn reduce_part(
    library: &mut Library,
    constants: &Constants,
    input: Input,
    position: usize,
    seed: u64,
) -> Result<(Cost, Option<Scaled>), CostError> {
    let Constants { widths, epsilon, powers, gates, rotary } = constants;
    let vector = |offset: u64, length: usize, places: u32| {
        normalised(Seed(seed + offset), length as u64, places)
    };
    let cost = match input {
        Input::Product { rows, columns, places } => {
            let x = vector(2, columns, places);
            let mut measure = |reduced: usize| {
                let weights = quantised(Seed(seed), reduced as u64, columns as u64, WEIGHT_BITS);
                let mut multipliers =
                    Draws::new(Pattern::Random(Seed(seed + 1)), reduced as u64, MULTIPLIER_BITS);
                let multipliers = multipliers
                    .vector(reduced as u64)
                    .into_iter()
                    .map(|factor| Multiplier { multiplier: factor.magnitude(), shift: SHIFT })
                    .collect();
                let matrix = WeightMatrix::new(weights, multipliers).expect("a matrix");
                let matrix =
                    Held::with_lifetime(HeldName::new("matrix"), matrix, Lifetime::Application);
                reduce::<Apply>(library, (&matrix, &x))
            };
            let reduced = rows.min((MEASURED_WEIGHTS / columns).max(1));
            let measured = measure(reduced)?;
            if reduced == rows {
                return Ok((measured, None));
            }
            // What the vector's preparation costs is paid once, whatever
            // the rows: the work goes on in a straight line through the
            // first rows and half as many.
            let half = reduced / 2;
            let fewer = if half == 0 { None } else { Some(measure(half)?) };
            let scale = |count: u64, fewer: Option<u64>| {
                let (count, rows, reduced) = (u128::from(count), rows as u128, reduced as u128);
                let scaled = match fewer {
                    Some(fewer) => {
                        let row = count.saturating_sub(u128::from(fewer));
                        count + row * (rows - reduced) / (reduced - half as u128)
                    }
                    None => count * rows / reduced,
                };
                u64::try_from(scaled).unwrap_or(u64::MAX)
            };
            let cost = Cost {
                beta_steps: scale(measured.beta_steps, fewer.map(|cost| cost.beta_steps)),
                instructions: scale(measured.instructions, fewer.map(|cost| cost.instructions)),
                peak_survivors: measured.peak_survivors,
            };
            return Ok((cost, Some(Scaled { rows: reduced, of: rows, measured })));
        }
        Input::Normalise { width } => {
            let stream = vector(0, width, ACTIVATION_PLACES);
            let reciprocal = widths.norm_reciprocal;
            let places = widths.normalisation_places();
            reduce::<Normalise>(library, (epsilon, &reciprocal, &places, &stream))?
        }
        Input::Rotate { width } => {
            let row = Held::new(HeldName::new("angles"), rotary.row(position - 1).to_vec());
            let x = vector(0, width, ACTIVATION_PLACES);
            reduce::<Rotate>(library, (&widths.rotary, &row, &x))?
        }
        Input::Attend { width } => {
            let query = vector(0, width, ACTIVATION_PLACES);
            let rows = |offset: u64| {
                let entries = vector(offset, position * width, ACTIVATION_PLACES);
                let rows = entries.chunks_exact(width).map(<[Integer]>::to_vec).collect();
                Kept::with_entries(HeldName::new("kept"), rows)
            };
            let (keys, values) = (rows(1), rows(2));
            let exponent = widths.exponent_places();
            let fraction = widths.attention_reciprocal_fraction();
            let attended = widths.attended_places();
            let arguments = (&exponent, powers, &fraction, &attended, &query, &keys, &values);
            reduce::<Attend>(library, arguments)?
        }
        Input::Residual { width } => {
            let (stream, added) =
                (vector(0, width, ACTIVATION_PLACES), vector(1, width, ACTIVATION_PLACES));
            reduce::<Residual>(library, (&stream, &added))?
        }
        Input::Gated { width } => {
            let (gate, up) =
                (vector(0, width, ACTIVATION_PLACES), vector(1, width, ACTIVATION_PLACES));
            reduce::<Gated>(library, (gates, &widths.hidden_places(), &gate, &up))?
        }
        Input::Embed { rows, width } => {
            // The lookup walks the rows before the one it finds without
            // reading them, so they are all one row, and the table is
            // built from its term without encoding that row again.
            let store = library.store_mut();
            let row = <List<Signed>>::encode(&vector(0, width, ACTIVATION_PLACES), store).term();
            let mut table = CONSTRUCTORS.construct(EMPTY, &[], store);
            for _ in 0..rows {
                table = CONSTRUCTORS.construct(CELL, &[row, table], store);
            }
            let token = Church::encode(&(rows as u64 - 1), store).term();
            reduce_applied(library, Embed::NAME, &[table, token])?
        }
        Input::Cut { width, pieces } => {
            let x = vector(0, width * pieces, ACTIVATION_PLACES);
            let cell = TermCell::new();
            let x = SharedValue::new(&x, &cell);
            let count = width as u64;
            let mut cost = Cost::default();
            for head in 0..pieces {
                let start = (head * width) as u64;
                cost = cost.then(reduce::<Slice>(library, (&start, &count, x))?);
            }
            cost
        }
        Input::Join { width, pieces } => {
            let mut joined = vector(0, width, ACTIVATION_PLACES);
            let mut cost = Cost::default();
            for head in 1..pieces {
                let front = vector(head as u64, width, ACTIVATION_PLACES);
                cost = cost.then(reduce::<Append>(library, (&front, &joined))?);
                joined = front.into_iter().chain(joined).collect();
            }
            cost
        }
    };
    Ok((cost, None))
}

/// `C` applied to `arguments`, reduced on [`COLLECTING`] as a staged
/// evaluator reduces it.
fn reduce<C: Component>(
    library: &mut Library,
    arguments: Passed<'_, C>,
) -> Result<Cost, CostError> {
    let terms = C::Arguments::encode(&arguments, library);
    reduce_applied(library, C::NAME, &terms)
}

/// The definition `name` applied to `arguments`, reduced on
/// [`COLLECTING`].
fn reduce_applied(
    library: &mut Library,
    name: &str,
    arguments: &[TermId],
) -> Result<Cost, CostError> {
    let function = library.lookup(name).expect("the model family is loaded");
    let applied = library.store_mut().app_many(function, arguments.iter().copied());
    let normal = library.normalize_with(applied, FUEL, COLLECTING).map_err(cost_error)?;
    Ok(Cost::of(&normal.metrics))
}

fn cost_error(error: NormalizeError) -> CostError {
    match error {
        NormalizeError::OutOfFuel(out_of_fuel) => CostError::OutOfFuel { fuel: out_of_fuel.fuel },
        NormalizeError::Machine(error) => CostError::Reduce(error.into()),
    }
}

/// A part's applications, as the table gives them.
fn applications_text(applications: u64, when: When) -> String {
    match when {
        When::EveryPosition => format!("{applications} a position"),
        When::Read => format!("{applications} for the scores read"),
    }
}

/// The tables in Markdown: for each model, one application of every part,
/// then the step with the cache against the same position recomputed.
impl fmt::Display for RecomputeCosts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, model) in self.models.iter().enumerate() {
            if index > 0 {
                writeln!(formatter)?;
            }
            write_model(formatter, model)?;
        }
        Ok(())
    }
}

fn write_model(formatter: &mut fmt::Formatter<'_>, model: &ModelCosts) -> fmt::Result {
    let sizes = &model.sizes;
    writeln!(
        formatter,
        "At the sizes of {} (width {}, hidden {}, {} blocks of {} heads on {} key-value heads, \
         {} tokens), one application of each part, on weights of nine bits drawn as the \
         model's are and activations as its normalisations leave them, on a machine that \
         collects whenever its heap has doubled from 64 objects:\n",
        model.name,
        sizes.width,
        sizes.hidden,
        sizes.layers,
        sizes.heads,
        sizes.key_value_heads,
        sizes.vocabulary,
    )?;
    writeln!(formatter, "| part | applications | beta-steps | instructions | peak survivors |")?;
    writeln!(formatter, "|------|-------------:|-----------:|-------------:|---------------:|")?;
    for part in &model.parts {
        let applications = applications_text(part.applications, part.when);
        let Cost { beta_steps, instructions, peak_survivors } = part.cost;
        match part.scaled {
            None => writeln!(
                formatter,
                "| {} | {applications} | {beta_steps} | {instructions} | {peak_survivors} |",
                part.part
            )?,
            Some(Scaled { rows, of, measured }) => writeln!(
                formatter,
                "| {} | {applications} | {beta_steps}, scaled from {} on {rows} of its {of} rows \
                 | {instructions}, scaled from {} | at least {peak_survivors}, on {rows} rows |",
                part.part, measured.beta_steps, measured.instructions
            )?,
        }
    }
    for part in &model.positional {
        for (position, cost) in POSITIONS.iter().zip(&part.costs) {
            let applications = applications_text(part.applications, When::EveryPosition);
            let Cost { beta_steps, instructions, peak_survivors } = *cost;
            writeln!(
                formatter,
                "| {}, at position {position} | {applications} | {beta_steps} | {instructions} \
                 | {peak_survivors} |",
                part.part
            )?;
        }
    }
    let scaled = model.scaled();
    writeln!(
        formatter,
        "\nA step with the cache, and the same position recomputed from the whole text{}:\n",
        if scaled { " (every figure includes the scaled parts above)" } else { "" }
    )?;
    writeln!(
        formatter,
        "| position | beta-steps, cached | instructions, cached | peak survivors, cached \
         | beta-steps, recomputed | instructions, recomputed | peak survivors, recomputed \
         | recomputed over cached |"
    )?;
    writeln!(formatter, "|---------:|------:|------:|------:|------:|------:|------:|------:|")?;
    for position in POSITIONS {
        let (cached, recomputed) = (model.cached(position), model.recomputed(position));
        let estimated = if position == POSITIONS[0] { "" } else { "≈ " };
        let least = if scaled { "at least " } else { "" };
        let ratio = recomputed.beta_steps as f64 / cached.beta_steps as f64;
        writeln!(
            formatter,
            "| {position} | {} | {} | {least}{} | {estimated}{} | {estimated}{} | {least}{} \
             | {estimated}{ratio:.1} |",
            cached.beta_steps,
            cached.instructions,
            cached.peak_survivors,
            recomputed.beta_steps,
            recomputed.instructions,
            recomputed.peak_survivors,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_costs_of_the_cache_and_of_recomputing_are_those_in_the_documentation() {
        assert_eq!(
            RecomputeCosts::standard().unwrap().to_string(),
            include_str!("recompute.md"),
            "regenerate with `cargo run -p lambda-library --example cost_table llama-cache > \
             crates/library/src/components/model/llama/recompute.md` and say why the numbers \
             moved"
        );
    }

    #[test]
    fn a_position_between_two_measured_is_estimated_in_proportion() {
        let cost =
            |beta_steps, peak_survivors| Cost { beta_steps, instructions: 0, peak_survivors };
        let part = PositionalCost {
            part: "part".into(),
            applications: 1,
            costs: vec![cost(10, 1), cost(160, 2), cost(640, 3), cost(2560, 4)],
        };
        assert_eq!(part.at(1), cost(10, 1));
        assert_eq!(part.at(16), cost(160, 2));
        assert_eq!(part.at(6), cost(60, 1));
        assert_eq!(part.at(40), cost(400, 2));
    }

    #[test]
    #[should_panic(expected = "position 257 is past the positions measured")]
    fn a_position_past_those_measured_is_refused() {
        let part = PositionalCost {
            part: "part".into(),
            applications: 1,
            costs: vec![Cost::default(); POSITIONS.len()],
        };
        let _ = part.at(257);
    }
}
