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

mod checks;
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

use self::checks::{
    attentions, distances, divisors, gate_entries, gates_and_units, logits, matrices_and_vectors,
    mixtures, normalisations, rectified_units, rotations, streams,
};
use self::components::{
    Apply, Attend as Attending, Choose, Embed, GateUnit, Gated, Mix, MultiplyAdd, Normalise, Power,
    Reciprocal, Rescale, Residual, Rotate, SamplingTerm, Scale, Shift, Slice, SquaredGated,
    SquaredUnit, Turn,
};
use crate::TokenId;
use crate::components::Naming;
use crate::components::control::generate::{ShowType, ShownRest};
use crate::evaluation::{Held, HeldName, Kept, SharedValue, TermCell, native};
use crate::number::{Integer, Natural};
use crate::reference::native::{binary, curried, ternary, unary};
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
