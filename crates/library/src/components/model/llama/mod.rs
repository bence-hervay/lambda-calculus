//! A Llama-style model in integers, sized at run time: its components as
//! terms, each with the native definition of what it computes, and the
//! step of the model composed of them.
//!
//! A model read from a file has sizes known only when it is read, so its
//! [`Shape`] and its [`ModelWeights`] are values, not types. Every
//! component of the model is a [`Component`](crate::evaluation::Component)
//! in [`components`]: a term of the library and a native definition
//! written against an [`Evaluator`](crate::evaluation::Evaluator) of the
//! components it is made of, every quantity an exact [`Integer`].
//! [`ModelForward`] composes them into a step, one position at a time,
//! keeping every position's keys and values, and runs each application
//! natively or through any evaluator.
//!
//! Every quantity is an integer that stands for a real number at a
//! [`Fraction`], and `⟦x⟧ₛ = round(x / 2^s)`, a half away from zero:
//!
//! - A matrix: every row quantised by a step of its own, with its own
//!   [`Multiplier`]; `yᵢ = ⟦(Σⱼ qᵢⱼ xⱼ) · mᵢ⟧_(sᵢ)`, one exact dot product
//!   and one rescaling an output. The gains of a normalisation and `√D`
//!   are folded into the columns of the matrix that follows it. A matrix
//!   is held in the [lookup form](crate::ProductForm::Lookup) of the
//!   product, in its [wide](crate::ProductForm::LookupWide) form if a
//!   weight is wider, or in [digits](crate::ProductForm::Digits) if a
//!   weight is wider still, and is passed to a product a row at a time
//!   ([`apply_by_rows`](crate::components::data::matrix::apply_by_rows)).
//! - Normalisation: `S = Σ xⱼ²`; `r = ⌊√(S + ε)⌋`; `ι = round(2^N / r)`;
//!   `nⱼ = ⟦xⱼ · ι⟧_(N − A)`.
//! - Rotary positions: a [table](RotaryTable) `c, s = round(2^T cos,
//!   2^T sin)` a position and a pair; `(⟦a c − b s⟧_T, ⟦a s + b c⟧_T)` on
//!   the queries and the keys.
//! - Attention with grouped heads (query head `h` reads key-value head
//!   `h / group`) and the keys and values of every position kept: exact
//!   scores `z_u`; `d_u = ⟦max z − z_u⟧`; `e_u = 2^(−d_u)` from a
//!   [table](PowerTable), zero past it; `ρ = round(2^(P + R) / Σ e)`, one
//!   reciprocal a row; `oᵢ = ⟦ρ · Σ_u e_u v_(u,i)⟧`.
//! - Feed-forward with a gate: `g` and `u` by matrices; the gate function
//!   `σ` by a [table](GateTable) inside `±16`, zero below and `g` above;
//!   `h = ⟦σ(g) · u⟧`; then the down matrix.
//! - The scores of the tokens: the final normalisation and the
//!   classifier; the greedy choice is the first greatest.
//!
//! This is the integer definition that the emulator measured against
//! llama2.c's float model; the emulator's own fast path in machine
//! integers is checked equal to it.
//!
//! # Terms
//!
//! The group [`Llama`] has every component as a term on [`List`]s of any
//! length, each checked against its native definition: the rescaled
//! product, the normalisation, the rotation, a head's attention, the
//! gated unit, the residual sum and the choice of a token, and the scalar
//! operations and the rows they are made of. One more is not in the
//! emulator's definition, which gates by `SiLU`: the gated unit of the
//! squared rectifier, as `BitNet` has it. A token is drawn at random by
//! the control family's sampler, `sample_logits`, applied as the component
//! [`Sample`](components::Sample).
//!
//! A runner that reduces one component application at a time applies
//! each to the constants of its model once (the places, the fractions and
//! the tables of [`ModelWeights`], encoded by [`PlacesNumeral`],
//! [`FractionNumeral`], [`Powers`] and [`Gates`]) and then to the values
//! of every position. The tables are lists, which each application makes
//! into a trie as far as its lookups reach.
//!
//! # The cache against recomputing
//!
//! A step with the cache computes one position and reads the keys and the
//! values kept from the others; recomputing the same position from the
//! whole text computes every position again, and makes exactly the
//! applications of the cached steps up to it, less the scores of the
//! positions before it. The tables below, measured by
//! [`RecomputeCosts`], add up those applications at the sizes of two
//! released models, each part reduced once at its size on inputs drawn
//! as the model's are. Work adds up across applications, each reduced by
//! a machine of its own; memory does not, so the peak survivors of a step
//! are those of its largest application, and the same for the cache and
//! for recomputing. Until the run is one term, the cache is held natively
//! between applications and costs the machine nothing there.
//!
#![doc = include_str!("recompute.md")]
//!
//! A figure marked ≈ adds up positions between those measured, each
//! estimated in proportion to its distance from them; a product at the
//! size of `SmolLM2`-135M is reduced on its first rows and on half as
//! many, its work taken on in a straight line through the two to all its
//! rows, and its memory is then a lower bound.
//!
//! Recomputing costs nearly as many steps with the cache as there are
//! positions, at both sizes: the products, most of a step, are paid again
//! at every position, and so is the attention of every position before,
//! which makes recomputing grow with the square of the position where a
//! step with the cache grows with the position. At the 256th position
//! recomputing is about two hundred times the step with the cache. The
//! peak survivors do not tell the two apart: in a staged run every
//! application is reduced by a machine of its own, and the largest is a
//! product either way. What the keys and the values of the positions cost
//! while a head reads them is a law of the group: the peak survivors of a
//! head's attention grow in proportion to the positions it reads.

pub mod components;
mod embedding;
mod forward;
mod laws;
pub mod recompute;
mod shape;
pub mod step;
mod tables;
#[cfg(test)]
mod tests;
mod types;
mod weights;
mod widths;

use self::components::{
    Apply, Attend as Attending, Choose, Embed, GateUnit, Gated, Mix, MultiplyAdd, Normalise, Power,
    Reciprocal, Rescale, Residual, Rotate, SamplingTerm, Scale, Shift, Slice, SquaredGated,
    SquaredUnit, Turn,
};
use crate::TokenId;
use crate::components::Naming;
use crate::components::control::generate::{ShowType, ShownRest};
use crate::evaluation::{Held, HeldName, Kept, SharedValue, TermCell, native};
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::reference::native::{binary, curried, ternary, unary};
use crate::reference::{Specified, Supply};
use crate::typed::Optional;
use crate::typed::number::Binary;
use crate::typed::{
    Byte, Church, Function, Function2, Function3, Function4, List, Pair, Signed, Token,
};
use std::rc::Rc;

pub use self::embedding::EmbeddingTable;
pub use self::forward::{ForwardError, HeadCache, ModelForward, StepError};
pub use self::recompute::RecomputeCosts;
pub use self::shape::{Shape, ShapeError, Size, Sizes};
pub use self::step::{
    EntryValue, HeadEntry, HeldModel, LlamaEntry, LlamaGeneration, LlamaModel, ProgramError,
    ProgramOptions, Step, program, shown_program,
};
pub use self::tables::{GATE_LIMIT, GateTable, PowerTable, RotaryTable};
pub use self::types::{
    EmbeddingRows, FractionNumeral, Gates, PlacesNumeral, Powers, RescaledRows, Rescaling,
};
pub use self::weights::{
    HeldLayer, LayerWeights, MatrixError, MatrixRole, ModelWeights, Multiplier, WeightMatrix,
    WeightsError,
};
pub use self::widths::{Fraction, Places, Widths};

/// The type of [`attend`](Llama::attend): the places of the distances,
/// the table of powers, the fraction of the reciprocal and the places of
/// what is received; then the query, the keys and the values.
pub type Attend = Function<
    PlacesNumeral,
    Function<
        Powers,
        Function<
            FractionNumeral,
            Function<
                PlacesNumeral,
                Function3<List<Signed>, List<List<Signed>>, List<List<Signed>>, List<Signed>>,
            >,
        >,
    >,
>;

/// A value held under the name of what it stands for in a check.
fn held<T>(value: T) -> Held<T> {
    Held::new(HeldName::new("argument"), value)
}

/// Rows kept under the name of what they stand for in a check.
fn kept<T>(entries: Vec<T>) -> Kept<T> {
    Kept::with_entries(HeldName::new("argument"), entries)
}

crate::component_group! {
    /// The components of a Llama-style model in integers, on lists of any
    /// length: each is the term of a [component](components), checked
    /// against its native definition.
    pub struct Llama {
        family: "model",
        group: "llama",
        names: Naming::Prefixed(&["model"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `model_llama_shift x p`: `x` shifted by the places `p`, rounded.
    shift = "model_llama_shift": Function2<Signed, PlacesNumeral, Signed>
        => binary(|x: Integer, places: Places| native::<Shift>((&x, &places)));

    /// `model_llama_multiply_add x y acc`: `acc + x · y`.
    multiply_add = "model_llama_multiply_add": Function3<Signed, Signed, Signed, Signed>
        => curried(|x: Integer, y: Integer, sum: Integer| native::<MultiplyAdd>((&x, &y, sum)));

    /// `model_llama_rescale z r`: `⟦z · m⟧_s` for the rescaling `r` of the
    /// multiplier `m` and the shift `s`.
    rescale = "model_llama_rescale": Function2<Signed, Rescaling, Signed>
        => binary(|z: Integer, rescaling: Multiplier| native::<Rescale>((&z, &rescaling)));

    /// `model_llama_scale c x p`: `c · x` shifted by the places `p`,
    /// rounded.
    scale = "model_llama_scale": Function3<Signed, Signed, PlacesNumeral, Signed>
        => curried(|c: Integer, x: Integer, places: Places| native::<Scale>((&c, &x, &places)));

    /// `model_llama_reciprocal f d`: `round(2^f / d)`, a half up; zero for
    /// a divisor of zero.
    reciprocal = "model_llama_reciprocal": Function2<FractionNumeral, Binary, Binary>
        => binary(|fraction: Fraction, divisor: Natural| {
            native::<Reciprocal>((&fraction, &divisor))
        }),
        checked with divisors;

    /// `model_llama_power d powers greatest z`: the weight of the score `z`
    /// below the greatest.
    power = "model_llama_power": Function4<PlacesNumeral, Powers, Signed, Signed, Binary>
        => curried(|places: Places, powers: PowerTable, greatest: Integer, z: Integer| {
            native::<Power>((&places, &held(powers), &greatest, &z))
        }),
        checked with distances;

    /// `model_llama_turn t angle a b`: the pair `(a, b)` turned by the
    /// angle, at the fraction `t`.
    turn = "model_llama_turn":
        Function4<FractionNumeral, Pair<Signed, Signed>, Signed, Signed, Pair<Signed, Signed>>
        => curried(|fraction: Fraction, angle: (Integer, Integer), a: Integer, b: Integer| {
            native::<Turn>((&fraction, &angle, &a, &b))
        });

    /// `model_llama_gate_unit gates h g u`: the gate function of `g` times
    /// `u`, shifted by `h`.
    gate_unit = "model_llama_gate_unit": Function4<Gates, PlacesNumeral, Signed, Signed, Signed>
        => curried(|gates: GateTable, places: Places, g: Integer, u: Integer| {
            native::<GateUnit>((&held(gates), &places, &g, &u))
        }),
        checked with gate_entries;

    /// `model_llama_squared_unit h g u`: `max(g, 0)² · u` shifted by `h`.
    squared_unit = "model_llama_squared_unit": Function3<PlacesNumeral, Signed, Signed, Signed>
        => curried(|places: Places, g: Integer, u: Integer| {
            native::<SquaredUnit>((&places, &g, &u))
        });

    /// `model_llama_mix weights rows`: the rows added up by their weights.
    mix = "model_llama_mix": Function2<List<Signed>, List<List<Signed>>, List<Signed>>
        => binary(|weights: Vec<Integer>, rows: Vec<Vec<Integer>>| {
            native::<Mix>((&weights, &kept(rows)))
        }),
        checked with mixtures;

    /// `model_llama_apply w x`: every row's exact dot product with `x`,
    /// in the form the matrix is held in, rescaled by the row's multiplier.
    apply = "model_llama_apply": Function2<RescaledRows, List<Signed>, List<Signed>>
        => binary(|matrix: WeightMatrix, x: Vec<Integer>| native::<Apply>((&held(matrix), &x))),
        checked with matrices_and_vectors;

    /// `model_llama_normalise e n p x`: `x` normalised, with `e` added
    /// under the root, the reciprocal at the fraction `n`, and every entry
    /// shifted by `p`.
    normalise = "model_llama_normalise":
        Function4<Binary, FractionNumeral, PlacesNumeral, List<Signed>, List<Signed>>
        => curried(|epsilon: Natural, fraction: Fraction, places: Places, x: Vec<Integer>| {
            native::<Normalise>((&epsilon, &fraction, &places, &x))
        }),
        checked with normalisations;

    /// `model_llama_rotate t row x`: every pair of every head of `x` turned
    /// by the angles of `row`, at the fraction `t`.
    rotate = "model_llama_rotate":
        Function3<FractionNumeral, List<Pair<Signed, Signed>>, List<Signed>, List<Signed>>
        => curried(|fraction: Fraction, row: Vec<(Integer, Integer)>, x: Vec<Integer>| {
            native::<Rotate>((&fraction, &held(row), &x))
        }),
        checked with rotations;

    /// `model_llama_attend d powers f o query keys values`: what a query
    /// head receives from the keys and the values of the positions kept.
    attend = "model_llama_attend": Attend
        => curried(
            |exponent: Places,
             powers: PowerTable,
             fraction: Fraction,
             attended: Places,
             query: Vec<Integer>,
             keys: Vec<Vec<Integer>>,
             values: Vec<Vec<Integer>>| {
                let (powers, keys, values) = (held(powers), kept(keys), kept(values));
                native::<Attending>((&exponent, &powers, &fraction, &attended, &query, &keys, &values))
            },
        ),
        checked with attentions;

    /// `model_llama_gated gates h gate up`: the gated unit of a
    /// feed-forward layer, shifted by `h`.
    gated = "model_llama_gated":
        Function4<Gates, PlacesNumeral, List<Signed>, List<Signed>, List<Signed>>
        => curried(|gates: GateTable, places: Places, gate: Vec<Integer>, up: Vec<Integer>| {
            native::<Gated>((&held(gates), &places, &gate, &up))
        }),
        checked with gates_and_units;

    /// `model_llama_squared_gated h gate up`: the gated unit of the
    /// squared rectifier, as `BitNet` has it, shifted by `h`.
    squared_gated = "model_llama_squared_gated":
        Function3<PlacesNumeral, List<Signed>, List<Signed>, List<Signed>>
        => curried(|places: Places, gate: Vec<Integer>, up: Vec<Integer>| {
            native::<SquaredGated>((&places, &gate, &up))
        }),
        checked with rectified_units;

    /// `model_llama_residual stream added`: the two added up, entry by
    /// entry.
    residual = "model_llama_residual": Function2<List<Signed>, List<Signed>, List<Signed>>
        => binary(|stream: Vec<Integer>, added: Vec<Integer>| {
            native::<Residual>((&stream, &added))
        }),
        checked with streams;

    /// `model_llama_choose logits`: the token of the first greatest logit.
    choose = "model_llama_choose": Function<List<Signed>, Token>
        => unary(|logits: Vec<Integer>| native::<Choose>((&logits,))),
        checked with logits;

    /// `model_llama_slice s c x`: the `c` entries of `x` from the `s`th
    /// on, the vector of one head.
    slice = "model_llama_slice": Function3<Church, Church, List<Signed>, List<Signed>>
        => ternary(|start: u64, count: u64, x: Vec<Integer>| {
            native::<Slice>((&start, &count, SharedValue::new(&x, &TermCell::new())))
        });

    /// `model_llama_embed table t`: row `t` of the embedding, or the empty
    /// row past the end.
    embed = "model_llama_embed": Function2<List<List<Signed>>, Church, List<Signed>>
        => binary(|table: Vec<Vec<Integer>>, token: u64| {
            native::<Embed>((&held(EmbeddingTable::new(&table)), &token))
        });

    /// `model_llama_step model log token`: what `token` adds to the log at
    /// the position after those it holds, and the scores of every token
    /// for the position after; see [`Step`].
    step = "model_llama_step":
        Function3<LlamaModel, List<LlamaEntry>, Token, Pair<LlamaEntry, List<Signed>>>
        => ternary(|model: Rc<ModelWeights>, log: Vec<EntryValue>, token: TokenId| {
            step::natively(&model, &log, token)
        }),
        checked with step::steps;

    /// `model_llama_window model count end size prompt`: the model's
    /// tokens after `prompt` in a rolling window, as `generate_window`
    /// makes them.
    window = "model_llama_window": Function<
            LlamaModel,
            Function4<Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
        >
        => curried(step::windowed),
        checked with step::windows;

    /// `model_llama_drawn model table seed count end size prompt`: the
    /// same, every token drawn by `sample_logits table` with the
    /// generator's state, `seed` at first, as `generate_window_drawn` draws
    /// them.
    drawn = "model_llama_drawn": Function3<
            LlamaModel,
            SamplingTerm,
            Binary,
            Function4<Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
        >
        => curried(step::drawn),
        checked with step::draws;

    /// `model_llama_shown model show shown count end size prompt`: the
    /// tokens `model_llama_window` puts out, each shown by `show` on what
    /// is shown so far, from `shown` on, and what is shown after the last,
    /// as `generate_window_shown` gives them.
    shown<S = List<Byte>> = "model_llama_shown": Function3<
            LlamaModel,
            ShowType<S>,
            S,
            ShownRest<S>,
        >
        => curried(step::shown::<S>),
        checked with step::shows;

    /// `model_llama_drawn_shown model table show from count end size
    /// prompt`: the tokens `model_llama_drawn` puts out from the seed,
    /// where `from` is `pair seed shown`, shown as `model_llama_shown`
    /// shows them.
    drawn_shown<S = List<Byte>> = "model_llama_drawn_shown": Function4<
            LlamaModel,
            SamplingTerm,
            ShowType<S>,
            Pair<Binary, S>,
            ShownRest<S>,
        >
        => curried(step::drawn_shown::<S>),
        checked with step::drawn_shows;
}

/// `values` as integers.
fn integers(values: &[i64]) -> Vec<Integer> {
    values.iter().map(|&value| Integer::from(value)).collect()
}

/// A matrix of `rows` with the multipliers `(m, s)`.
fn matrix(rows: &[&[i64]], multipliers: &[(u64, u64)]) -> WeightMatrix {
    let rows = rows.iter().map(|row| integers(row)).collect();
    let multipliers = multipliers
        .iter()
        .map(|&(multiplier, shift)| Multiplier { multiplier: Natural::from(multiplier), shift })
        .collect();
    WeightMatrix::new(rows, multipliers).expect("rows of one length, a multiplier each")
}

/// Matrices with vectors as long as their rows: a single entry, rows that
/// round both ways, a row of zeros, and more rows than the accumulator
/// multiplies integers for.
fn matrices_and_vectors(
    library: &mut Library,
) -> Supply<(Specified<RescaledRows>, Specified<List<Signed>>)> {
    let tall: Vec<Vec<i64>> = (0..9).map(|row| vec![row - 4, 7 - 2 * row]).collect();
    let tall: Vec<&[i64]> = tall.iter().map(Vec::as_slice).collect();
    let cases = [
        (matrix(&[&[3]], &[(5, 1)]), vec![integers(&[-7]), integers(&[0])]),
        (
            matrix(&[&[1, 2, -3], &[0, 0, 0], &[-4, 5, 6]], &[(3, 1), (0, 0), (181, 7)]),
            vec![integers(&[5, -6, 7]), integers(&[1, 1, 1])],
        ),
        (
            matrix(
                &tall,
                &[(1, 0), (3, 2), (5, 1), (7, 3), (1, 1), (2, 0), (9, 4), (1, 0), (3, 1)],
            ),
            vec![integers(&[13, -11])],
        ),
    ];
    let store = library.store_mut();
    let mut supplied = Vec::new();
    for (matrix, vectors) in cases {
        let matrix = Specified::value(matrix, store);
        for vector in vectors {
            supplied.push((matrix.clone(), Specified::value(vector, store)));
        }
    }
    Ok(supplied)
}

/// No ε and a little, reciprocals of several widths, and shifts both ways.
fn normalisations(
    library: &mut Library,
) -> Supply<(Specified<Binary>, Specified<FractionNumeral>, Specified<PlacesNumeral>)> {
    let store = library.store_mut();
    Ok([(0, 10, 10), (11, 6, 2), (3, 4, -1)]
        .map(|(epsilon, fraction, places)| {
            (
                Specified::value(Natural::from(epsilon), store),
                Specified::value(Fraction(fraction), store),
                Specified::value(Places(places), store),
            )
        })
        .into())
}

/// The arguments of a rotation: the fraction, the row of angles and the
/// vector.
type Rotation =
    (Specified<FractionNumeral>, Specified<List<Pair<Signed, Signed>>>, Specified<List<Signed>>);

/// Rows of one and of two angles, on one head and on two.
fn rotations(library: &mut Library) -> Supply<Rotation> {
    let angles = |pairs: &[(i64, i64)]| -> Vec<(Integer, Integer)> {
        pairs.iter().map(|&(c, s)| (Integer::from(c), Integer::from(s))).collect()
    };
    let cases = [
        (0, angles(&[(1, 0)]), integers(&[5, -3])),
        (3, angles(&[(6, -5)]), integers(&[5, -3, 7, 1])),
        (4, angles(&[(16, 0), (-9, 13)]), integers(&[-2, 9, 4, 4, 1, -1, 0, 3])),
    ];
    let store = library.store_mut();
    Ok(cases
        .into_iter()
        .map(|(fraction, row, x)| {
            (
                Specified::value(Fraction(fraction), store),
                Specified::value(row, store),
                Specified::value(x, store),
            )
        })
        .collect())
}

/// The arguments of an attention: the constants, then a query with its
/// keys and values.
type Attention = (
    Specified<PlacesNumeral>,
    Specified<Powers>,
    Specified<FractionNumeral>,
    Specified<PlacesNumeral>,
    Specified<List<Signed>>,
    Specified<List<List<Signed>>>,
    Specified<List<List<Signed>>>,
);

/// One position, positions of equal scores, scores past the table, and
/// shifts both ways.
fn attentions(library: &mut Library) -> Supply<Attention> {
    let rows =
        |rows: &[&[i64]]| -> Vec<Vec<Integer>> { rows.iter().map(|row| integers(row)).collect() };
    let small = PowerTable::new(Fraction(1), Fraction(3));
    let coarse = PowerTable::new(Fraction(0), Fraction(2));
    let cases = [
        (0, small.clone(), 5, 2, integers(&[1, 2]), rows(&[&[3, -1]]), rows(&[&[7, -9]])),
        (
            1,
            small.clone(),
            6,
            3,
            integers(&[2, -1]),
            rows(&[&[1, 1], &[1, 1], &[-3, 2]]),
            rows(&[&[10, 0], &[-5, 3], &[100, 100]]),
        ),
        (-1, coarse, 4, -1, integers(&[3]), rows(&[&[4], &[-4], &[1]]), rows(&[&[1], &[2], &[3]])),
        (2, small, 7, 0, integers(&[0, 0]), rows(&[&[5, 5], &[6, 6]]), rows(&[&[-1, 1], &[2, -2]])),
    ];
    let store = library.store_mut();
    Ok(cases
        .into_iter()
        .map(|(exponent, powers, fraction, attended, query, keys, values)| {
            (
                Specified::value(Places(exponent), store),
                Specified::value(powers, store),
                Specified::value(Fraction(fraction), store),
                Specified::value(Places(attended), store),
                Specified::value(query, store),
                Specified::value(keys, store),
                Specified::value(values, store),
            )
        })
        .collect())
}

/// The arguments of a gated unit: the table, the places, the gates and
/// the up projections.
type Gating =
    (Specified<Gates>, Specified<PlacesNumeral>, Specified<List<Signed>>, Specified<List<Signed>>);

/// Gates below the table, inside it and above it, with up projections of
/// both signs.
fn gates_and_units(library: &mut Library) -> Supply<Gating> {
    let gate = integers(&[-40, -33, -32, -3, 0, 5, 31, 32, 50]);
    let up = integers(&[3, -3, 7, 11, -5, 2, -1, 4, 6]);
    let store = library.store_mut();
    let cases = [(1, 1), (0, -2)];
    Ok(cases
        .map(|(fraction, places)| {
            (
                Specified::value(GateTable::new(Fraction(fraction)), store),
                Specified::value(Places(places), store),
                Specified::value(gate.clone(), store),
                Specified::value(up.clone(), store),
            )
        })
        .into())
}

/// Two vectors of one length.
type TwoVectors = (Specified<List<Signed>>, Specified<List<Signed>>);

/// Streams with additions as wide as they are.
fn streams(library: &mut Library) -> Supply<TwoVectors> {
    let store = library.store_mut();
    let cases =
        [(vec![], vec![]), (vec![3], vec![-5]), (vec![1, -2, 1 << 40], vec![-1, 7, 1 << 40])];
    Ok(cases
        .map(|(stream, added)| {
            (Specified::value(integers(&stream), store), Specified::value(integers(&added), store))
        })
        .into())
}

/// Logits with a single greatest, with ties for the greatest, and of one
/// token.
fn logits(library: &mut Library) -> Supply<(Specified<List<Signed>>,)> {
    let store = library.store_mut();
    let cases: [&[i64]; 4] = [&[4], &[1, 5, 5, 2], &[-3, -1, -2], &[0, 7, -7, 7]];
    Ok(cases.map(|logits| (Specified::value(integers(logits), store),)).into())
}

/// The places and the two vectors of a squared rectifier's unit.
type Rectified = (Specified<PlacesNumeral>, Specified<List<Signed>>, Specified<List<Signed>>);

/// Gates of both signs and of none, with shifts both ways.
fn rectified_units(library: &mut Library) -> Supply<Rectified> {
    let gate = integers(&[-40, -1, 0, 1, 3, 17, 255]);
    let up = integers(&[3, -3, 7, 11, -5, 2, -1]);
    let store = library.store_mut();
    Ok([3, 0, -2]
        .map(|places| {
            (
                Specified::value(Places(places), store),
                Specified::value(gate.clone(), store),
                Specified::value(up.clone(), store),
            )
        })
        .into())
}

/// Divisors of zero, of one, odd and even, at fractions of none and of
/// several bits, with halves that round up.
fn divisors(library: &mut Library) -> Supply<(Specified<FractionNumeral>, Specified<Binary>)> {
    let store = library.store_mut();
    let cases = [(0, 0), (0, 1), (3, 2), (3, 3), (10, 7), (10, 1_000), (1, 5)];
    Ok(cases
        .map(|(fraction, divisor)| {
            (
                Specified::value(Fraction(fraction), store),
                Specified::value(Natural::from(divisor), store),
            )
        })
        .into())
}

/// The arguments of a power: the places, the table, the greatest score
/// and a score.
type Distance = (Specified<PlacesNumeral>, Specified<Powers>, Specified<Signed>, Specified<Signed>);

/// Scores at the greatest, a little below it, and past the table, at
/// places both ways.
fn distances(library: &mut Library) -> Supply<Distance> {
    let small = PowerTable::new(Fraction(1), Fraction(3));
    let cases = [(0, 5, 5), (0, 5, 4), (1, 9, 2), (-1, 3, 1), (2, 40, -40)];
    let store = library.store_mut();
    Ok(cases
        .map(|(places, greatest, score)| {
            (
                Specified::value(Places(places), store),
                Specified::value(small.clone(), store),
                Specified::value(Integer::from(greatest), store),
                Specified::value(Integer::from(score), store),
            )
        })
        .into())
}

/// The arguments of a gate's unit: the table, the places, a gate and an
/// up projection.
type GateEntry = (Specified<Gates>, Specified<PlacesNumeral>, Specified<Signed>, Specified<Signed>);

/// Gates below the table, at its ends, inside it and above it.
fn gate_entries(library: &mut Library) -> Supply<GateEntry> {
    let cases = [(1, 1, -40, 3), (1, 1, -32, 7), (0, -2, -3, 11), (1, 0, 5, -2), (0, 1, 32, 6)];
    let store = library.store_mut();
    Ok(cases
        .map(|(fraction, places, gate, up)| {
            (
                Specified::value(GateTable::new(Fraction(fraction)), store),
                Specified::value(Places(places), store),
                Specified::value(Integer::from(gate), store),
                Specified::value(Integer::from(up), store),
            )
        })
        .into())
}

/// No rows, one, and several with weights of both signs and of zero.
fn mixtures(library: &mut Library) -> Supply<TwoVectorsAndRows> {
    let rows =
        |rows: &[&[i64]]| -> Vec<Vec<Integer>> { rows.iter().map(|row| integers(row)).collect() };
    let cases = [
        (integers(&[]), rows(&[])),
        (integers(&[3]), rows(&[&[7, -9]])),
        (integers(&[2, 0, -1]), rows(&[&[10, 0], &[-5, 3], &[100, 100]])),
    ];
    let store = library.store_mut();
    Ok(cases
        .into_iter()
        .map(|(weights, rows)| (Specified::value(weights, store), Specified::value(rows, store)))
        .collect())
}

/// Weights and the rows they weigh.
type TwoVectorsAndRows = (Specified<List<Signed>>, Specified<List<List<Signed>>>);
