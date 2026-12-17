//! Every part reduced once at its size, on inputs drawn as a released
//! model's are, at the sizes of stories260K and of `SmolLM2`-135M.

use lambda_reduce::Fuel;
use lambda_term::TermId;

use super::super::components::{
    Append, Apply, Attend, Embed, Gated, Normalise, Residual, Rotate, Slice,
};
use super::super::shape::{Shape, Sizes};
use super::super::tables::{GateTable, PowerTable, RotaryTable};
use super::super::weights::{Multiplier, WeightMatrix};
use super::super::widths::Widths;
use super::COLLECTING;
use super::POSITIONS;
use super::cost::{Cost, ModelCosts, PartCost, PositionalCost, Scaled, When};
use super::parts::{ACTIVATION_PLACES, Count, Input, parts};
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

/// The fuel of one part, far more than the largest needs.
const FUEL: Fuel = Fuel::steps(1 << 32);

/// A released model whose sizes the tables are drawn at.
pub(super) struct Released {
    name: &'static str,
    sizes: Sizes,
    rotary_base: f64,
}

/// stories260K, as its llama2.c file states it.
pub(super) const STORIES260K: Released = Released {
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
pub(super) const SMOLLM2_135M: Released = Released {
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

/// The tables and the constants every part of a model is drawn with.
struct Constants {
    widths: Widths,
    epsilon: Natural,
    powers: Held<PowerTable>,
    gates: Held<GateTable>,
    rotary: RotaryTable,
}

/// Every part of a step at the sizes of `released`, reduced.
pub(super) fn measure(library: &mut Library, released: &Released) -> Result<ModelCosts, CostError> {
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
