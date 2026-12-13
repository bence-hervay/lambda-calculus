//! How the cost of the Llama components grows: the rescaled product in
//! the width, a head's attention in the positions kept, the
//! normalisation, the rotation and the gated units in the entries.

use lambda_reduce::MachineOptions;
use lambda_term::TermId;

use super::Llama;
use super::recompute::COLLECTING;
use super::tables::{GateTable, PowerTable, RotaryTable};
use super::types::{FractionNumeral, Gates, PlacesNumeral, Powers, RescaledRows};
use super::weights::{Multiplier, WeightMatrix};
use super::widths::{Fraction, Places, Widths};
use crate::components::model::draws::{Draws, normalised, quantised};
use crate::cost::law::{Growth, Input, Law, Pattern, Seed, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{List, Pair, Signed};

/// The patterns every law is measured on.
const PATTERNS: [Pattern; 2] = [Pattern::Random(Seed(1)), Pattern::Random(Seed(2))];

/// The bits of a drawn weight.
const WEIGHT_BITS: u64 = 4;

/// The bits of a drawn activation.
const ACTIVATION_BITS: u64 = 8;

/// `name` applied to `arguments`.
fn applied(library: &mut Library, name: &str, arguments: &[TermId]) -> TermId {
    let function = library.lookup(name).expect("the model family is loaded");
    library.store_mut().app_many(function, arguments.iter().copied())
}

/// `model_llama_apply w x` for an `n × n` matrix of weights of four bits,
/// each row rescaled by a multiplier of four bits and a shift of four,
/// and `x` of eight bits.
fn square_product(library: &mut Library, input: Input) -> TermId {
    let n = input.size;
    let mut weights = Draws::new(input.pattern, n * n + n, WEIGHT_BITS);
    let rows = weights.matrix(n, n);
    let multipliers = weights
        .vector(n)
        .into_iter()
        .map(|factor| Multiplier { multiplier: factor.magnitude(), shift: 4 })
        .collect();
    let matrix = WeightMatrix::new(rows, multipliers).expect("a matrix");
    let x = Draws::new(Pattern::Random(Seed(7)), n, ACTIVATION_BITS).vector(n);
    let store = library.store_mut();
    let arguments =
        [RescaledRows::encode(&matrix, store).term(), <List<Signed>>::encode(&x, store).term()];
    applied(library, "model_llama_apply", &arguments)
}

/// The bits of a weight quantised as a released model's are.
const QUANTISED_BITS: u64 = 9;

/// The seed of an input drawn on a [`Pattern::Random`].
///
/// # Panics
///
/// Panics if the pattern is not random: the laws on weights drawn as a
/// model's are measured on random patterns only.
fn seed(input: Input) -> Seed {
    match input.pattern {
        Pattern::Random(seed) => seed,
        Pattern::Ones | Pattern::Power | Pattern::Alternating => {
            panic!("weights drawn as a model's need a random pattern, not {}", input.pattern)
        }
    }
}

/// `integer_matrix_apply m x` for an `n × n` matrix quantised as
/// stories260K's matrices are, at nine bits a row, and `x` as a
/// normalisation leaves it, ten bits after the point.
fn quantised_product(library: &mut Library, input: Input) -> TermId {
    let n = input.size;
    let Seed(seed) = self::seed(input);
    let rows = quantised(Seed(seed), n, n, QUANTISED_BITS);
    let x = normalised(Seed(seed + 1), n, 10);
    let store = library.store_mut();
    let arguments = [
        <List<List<Signed>>>::encode(&rows, store).term(),
        <List<Signed>>::encode(&x, store).term(),
    ];
    applied(library, "integer_matrix_apply", &arguments)
}

/// `model_llama_apply w x` for the matrix and the vector of
/// [`quantised_product`], each row rescaled by a multiplier of sixteen
/// bits and a shift of 28, as the emulation's are.
fn quantised_rescaled_product(library: &mut Library, input: Input) -> TermId {
    let n = input.size;
    let Seed(seed) = self::seed(input);
    let rows = quantised(Seed(seed), n, n, QUANTISED_BITS);
    let multipliers = Draws::new(Pattern::Random(Seed(seed + 2)), n, 16)
        .vector(n)
        .into_iter()
        .map(|factor| Multiplier { multiplier: factor.magnitude(), shift: 28 })
        .collect();
    let matrix = WeightMatrix::new(rows, multipliers).expect("a matrix");
    let x = normalised(Seed(seed + 1), n, 10);
    let store = library.store_mut();
    let arguments =
        [RescaledRows::encode(&matrix, store).term(), <List<Signed>>::encode(&x, store).term()];
    applied(library, "model_llama_apply", &arguments)
}

/// The width of the head that attends.
const HEAD: u64 = 4;

/// `model_llama_attend` at the default widths for one head of width
/// [`HEAD`] whose query is the same at every size, against `n` keys and
/// values of eight bits drawn on the pattern.
fn head_in_context(library: &mut Library, input: Input) -> TermId {
    let n = input.size;
    let widths = Widths::DEFAULT;
    let query = Draws::new(Pattern::Random(Seed(1)), HEAD, ACTIVATION_BITS).vector(HEAD);
    let mut kept = Draws::new(input.pattern, 2 * n * HEAD, ACTIVATION_BITS);
    let (keys, values) = (kept.matrix(n, HEAD), kept.matrix(n, HEAD));
    let powers = PowerTable::new(widths.exponent, widths.power);
    let store = library.store_mut();
    let arguments = [
        PlacesNumeral::encode(&widths.exponent_places(), store).term(),
        Powers::encode(&powers, store).term(),
        FractionNumeral::encode(&widths.attention_reciprocal_fraction(), store).term(),
        PlacesNumeral::encode(&widths.attended_places(), store).term(),
        <List<Signed>>::encode(&query, store).term(),
        <List<List<Signed>>>::encode(&keys, store).term(),
        <List<List<Signed>>>::encode(&values, store).term(),
    ];
    applied(library, "model_llama_attend", &arguments)
}

/// `model_llama_normalise 0 N p x` at the default widths for `x` of `n`
/// entries of twelve bits.
fn normalisation(library: &mut Library, input: Input) -> TermId {
    let n = input.size;
    let widths = Widths::DEFAULT;
    let x = Draws::new(input.pattern, n, 12).vector(n);
    let store = library.store_mut();
    let arguments = [
        Binary::encode(&Natural::zero(), store).term(),
        FractionNumeral::encode(&widths.norm_reciprocal, store).term(),
        PlacesNumeral::encode(&widths.normalisation_places(), store).term(),
        <List<Signed>>::encode(&x, store).term(),
    ];
    applied(library, "model_llama_normalise", &arguments)
}

/// `model_llama_rotate 14 row x` for one head of `n` pairs at position
/// 100, with `x` of eight bits.
fn rotation(library: &mut Library, input: Input) -> TermId {
    let n = input.size;
    let rotary = Widths::DEFAULT.rotary;
    let row = RotaryTable::new(101, n as usize, 10_000.0, rotary).row(100).to_vec();
    let x = Draws::new(input.pattern, 2 * n, ACTIVATION_BITS).vector(2 * n);
    let store = library.store_mut();
    let arguments = [
        FractionNumeral::encode(&rotary, store).term(),
        <List<Pair<Signed, Signed>>>::encode(&row, store).term(),
        <List<Signed>>::encode(&x, store).term(),
    ];
    applied(library, "model_llama_rotate", &arguments)
}

/// `model_llama_gated` with the table of gates at two bits after the
/// point, for `n` gates of seven bits (inside the table and past it both
/// ways) and up projections of eight.
fn gated_unit(library: &mut Library, input: Input) -> TermId {
    let n = input.size;
    let mut drawn = Draws::new(input.pattern, n, 7);
    let gate = drawn.vector(n);
    let up = Draws::new(Pattern::Random(Seed(5)), n, ACTIVATION_BITS).vector(n);
    let table = GateTable::new(Fraction(2));
    let store = library.store_mut();
    let arguments = [
        Gates::encode(&table, store).term(),
        PlacesNumeral::encode(&Places(2), store).term(),
        <List<Signed>>::encode(&gate, store).term(),
        <List<Signed>>::encode(&up, store).term(),
    ];
    applied(library, "model_llama_gated", &arguments)
}

/// `model_llama_squared_gated 2 g u` for `n` gates of seven bits, of
/// both signs, and up projections of eight.
fn rectified_unit(library: &mut Library, input: Input) -> TermId {
    let n = input.size;
    let gate = Draws::new(input.pattern, n, 7).vector(n);
    let up = Draws::new(Pattern::Random(Seed(5)), n, ACTIVATION_BITS).vector(n);
    let store = library.store_mut();
    let arguments = [
        PlacesNumeral::encode(&Places(2), store).term(),
        <List<Signed>>::encode(&gate, store).term(),
        <List<Signed>>::encode(&up, store).term(),
    ];
    applied(library, "model_llama_squared_gated", &arguments)
}

/// The laws of the group.
pub(super) fn laws(_llama: &Llama) -> Vec<Law> {
    let growth = |name: &'static str, build: fn(&mut Library, Input) -> TermId, sizes, shape| {
        Law::Growth(Growth {
            name: name.into(),
            workload: Workload::new(build),
            patterns: PATTERNS.to_vec(),
            sizes,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape,
        })
    };
    let survivors = |name: &'static str, build: fn(&mut Library, Input) -> TermId, sizes, shape| {
        Law::Growth(Growth {
            name: name.into(),
            workload: Workload::new(build),
            patterns: PATTERNS.to_vec(),
            sizes,
            unit: Unit::PeakSurvivors,
            machine: COLLECTING,
            shape,
        })
    };
    vec![
        // 161n²–175n², and 174n²–189n² unshared, on rows in the lookup
        // form; the lower terms still count a little at 24.
        growth(
            "model_llama_apply w x (n × n of 4 bits, multipliers of 4 bits, x of 8)",
            square_product,
            24..=28,
            Shape::Bounded { degree: 2, leading: 120..=215 },
        ),
        // 3 352n–3 532n, and 3 549n–3 745n unshared.
        growth(
            "model_llama_attend (default widths) q keys values (head of 4, n positions of 8 bits)",
            head_in_context,
            32..=40,
            Shape::Bounded { degree: 1, leading: 2_500..=4_650 },
        ),
        // 1 955n–2 486n, and 2 104n–2 655n unshared: the multiplier by the
        // reciprocal adds once per one bit of it, which differs with n.
        growth(
            "model_llama_normalise 0 30 20 x (n entries of 12 bits)",
            normalisation,
            32..=40,
            Shape::Bounded { degree: 1, leading: 1_400..=2_800 },
        ),
        // 3 003n–3 146n, and 3 299n–3 449n unshared.
        growth(
            "model_llama_rotate 14 row x (n pairs, x of 8 bits)",
            rotation,
            32..=40,
            Shape::Bounded { degree: 1, leading: 2_250..=4_300 },
        ),
        // 324n–361n, and 353n–394n unshared: a gate past the table reads
        // none of it, and a product adds once per one bit.
        growth(
            "model_llama_gated (gates at 2 bits) 2 g u (n entries, g of 7 bits, u of 8)",
            gated_unit,
            128..=136,
            Shape::Bounded { degree: 1, leading: 245..=480 },
        ),
        // 438n–528n, and 486n–586n unshared: a gate below zero multiplies
        // nothing.
        growth(
            "model_llama_squared_gated 2 g u (n entries, g of 7 bits, u of 8)",
            rectified_unit,
            128..=136,
            Shape::Bounded { degree: 1, leading: 330..=655 },
        ),
        // The beta-steps a weight of a product on weights spread as
        // stories260K's are, quantised at nine bits a row (mean magnitude
        // 73; the shares of their magnitudes are with the draws): 244n²–266n²,
        // and 253n²–277n² unshared. A larger matrix costs a little less a
        // weight, its vector prepared once for more rows: 215 to 234 at the
        // shapes of stories260K. Compiling the rows is about a quarter of
        // it, which a second vector on the same rows does not pay again.
        growth(
            "integer_matrix_apply m x (n × n quantised as stories260K's at 9 bits a row, x at 10 \
             places)",
            quantised_product,
            24..=28,
            Shape::Bounded { degree: 2, leading: 185..=325 },
        ),
        // 356n²–404n², and 382n²–433n² unshared: on so few rows the lookup
        // form's tables of multiples of the vector cost more than the
        // rows they serve, and the rescaling of a row adds its share, less
        // among more columns.
        growth(
            "model_llama_apply w x (n × n quantised as stories260K's at 9 bits a row, \
             multipliers of 16 bits, x at 10 places)",
            quantised_rescaled_product,
            24..=28,
            Shape::Bounded { degree: 2, leading: 280..=520 },
        ),
        // What a head holds while it reads the keys and the values of n
        // positions, collecting whenever the heap has doubled from 64
        // objects: 411n–440n, 436n–470n unshared and 404n–443n collecting
        // as often as possible; still 394n–425n at 128 and 256 positions.
        survivors(
            "model_llama_attend (default widths) q keys values (head of 4, n positions of 8 \
             bits), peak survivors",
            head_in_context,
            32..=40,
            Shape::Bounded { degree: 1, leading: 310..=545 },
        ),
    ]
}
