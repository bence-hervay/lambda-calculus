//! A Llama-style model in integers, sized at run time: the definition of
//! what the model's terms compute, natively.
//!
//! A model read from a file has sizes known only when it is read, so its
//! [`Shape`] and its [`ModelWeights`] are values, not types, and every
//! component of the model has a native counterpart in [`native`] that
//! takes plain values and gives plain values, every quantity an exact
//! [`Integer`]. [`ModelForward`] runs them one position at a time,
//! keeping every position's keys and values.
//!
//! Every quantity is an integer that stands for a real number at a
//! [`Fraction`], and `⟦x⟧ₛ = round(x / 2^s)`, a half away from zero:
//!
//! - A matrix: every row quantised by a step of its own, with its own
//!   [`Multiplier`]; `yᵢ = ⟦(Σⱼ qᵢⱼ xⱼ) · mᵢ⟧_(sᵢ)`, one exact dot product
//!   and one rescaling an output. The gains of a normalisation and `√D`
//!   are folded into the columns of the matrix that follows it.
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
//! length, each checked against its [`native`] definition: the rescaled
//! product, the normalisation, the rotation, a head's attention, the
//! gated unit, the residual sum and the choice of a token. One more is
//! not in the emulator's definition, which gates by `SiLU`: the gated unit
//! of the squared rectifier, as `BitNet` has it.
//!
//! A runner that reduces one component application at a time applies
//! each to the constants of its model once (the places, the fractions and
//! the tables of [`ModelWeights`], encoded by [`PlacesNumeral`],
//! [`Powers`] and [`Gates`]) and then to the values of every position.
//! The tables are lists, which each application makes into a trie as far
//! as its lookups reach.

mod forward;
mod laws;
pub mod native;
mod shape;
mod tables;
#[cfg(test)]
mod tests;
mod types;
mod weights;
mod widths;

use crate::components::Naming;
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::reference::native::{binary, curried, unary};
use crate::reference::{Specified, Supply};
use crate::typed::number::Binary;
use crate::typed::{Church, Function, Function2, Function3, Function4, List, Pair, Signed, Token};

pub use self::forward::{ForwardError, ModelForward};
pub use self::shape::{Shape, ShapeError, Size, Sizes};
pub use self::tables::{GATE_LIMIT, GateTable, PowerTable, RotaryTable};
pub use self::types::{Gates, PlacesNumeral, Powers, RescaledRows, Rescaling};
pub use self::weights::{
    LayerWeights, MatrixError, MatrixRole, ModelWeights, Multiplier, WeightMatrix, WeightsError,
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
            Church,
            Function<
                PlacesNumeral,
                Function3<List<Signed>, List<List<Signed>>, List<List<Signed>>, List<Signed>>,
            >,
        >,
    >,
>;

crate::component_group! {
    /// The components of a Llama-style model in integers, on lists of any
    /// length: each is its [`native`] definition as a term.
    pub struct Llama {
        family: "model",
        group: "llama",
        names: Naming::Prefixed(&["model"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `model_llama_rescale z r`: `⟦z · m⟧_s` for the rescaling `r` of the
    /// multiplier `m` and the shift `s`.
    rescale = "model_llama_rescale": Function2<Signed, Rescaling, Signed>
        => binary(|z: Integer, multiplier: Multiplier| native::rescale(&z, &multiplier));

    /// `model_llama_apply w x`: every row's exact dot product with `x`,
    /// rescaled by the row's multiplier.
    apply = "model_llama_apply": Function2<RescaledRows, List<Signed>, List<Signed>>
        => binary(|matrix: WeightMatrix, x: Vec<Integer>| native::apply(&matrix, &x)),
        checked with matrices_and_vectors;

    /// `model_llama_normalise e n p x`: `x` normalised, with `e` added
    /// under the root, the reciprocal at the fraction `n`, and every entry
    /// shifted by `p`.
    normalise = "model_llama_normalise":
        Function4<Binary, Church, PlacesNumeral, List<Signed>, List<Signed>>
        => curried(|epsilon: Natural, fraction: u64, places: Places, x: Vec<Integer>| {
            let fraction = Fraction(u32::try_from(fraction).ok()?);
            Some(native::normalise(&x, &epsilon, fraction, places))
        }),
        checked with normalisations;

    /// `model_llama_rotate t row x`: every pair of every head of `x` turned
    /// by the angles of `row`, at the fraction `t`.
    rotate = "model_llama_rotate":
        Function3<Church, List<Pair<Signed, Signed>>, List<Signed>, List<Signed>>
        => curried(|fraction: u64, row: Vec<(Integer, Integer)>, x: Vec<Integer>| {
            let fraction = Fraction(u32::try_from(fraction).ok()?);
            Some(native::rotate(&x, &row, fraction))
        }),
        checked with rotations;

    /// `model_llama_attend d powers f o query keys values`: what a query
    /// head receives from the keys and the values of the positions kept.
    attend = "model_llama_attend": Attend
        => curried(
            |exponent: Places,
             powers: PowerTable,
             fraction: u64,
             attended: Places,
             query: Vec<Integer>,
             keys: Vec<Vec<Integer>>,
             values: Vec<Vec<Integer>>| {
                let fraction = Fraction(u32::try_from(fraction).ok()?);
                let keys: Vec<&[Integer]> = keys.iter().map(Vec::as_slice).collect();
                let values: Vec<&[Integer]> = values.iter().map(Vec::as_slice).collect();
                Some(native::attend(&query, &keys, &values, &powers, exponent, fraction, attended))
            },
        ),
        checked with attentions;

    /// `model_llama_gated gates h gate up`: the gated unit of a
    /// feed-forward layer, shifted by `h`.
    gated = "model_llama_gated":
        Function4<Gates, PlacesNumeral, List<Signed>, List<Signed>, List<Signed>>
        => curried(|gates: GateTable, places: Places, gate: Vec<Integer>, up: Vec<Integer>| {
            native::gated(&gate, &up, &gates, places)
        }),
        checked with gates_and_units;

    /// `model_llama_squared_gated h gate up`: the gated unit of the
    /// squared rectifier, as `BitNet` has it, shifted by `h`.
    squared_gated = "model_llama_squared_gated":
        Function3<PlacesNumeral, List<Signed>, List<Signed>, List<Signed>>
        => curried(|places: Places, gate: Vec<Integer>, up: Vec<Integer>| {
            native::squared_gated(&gate, &up, places)
        }),
        checked with rectified_units;

    /// `model_llama_residual stream added`: the two added up, entry by
    /// entry.
    residual = "model_llama_residual": Function2<List<Signed>, List<Signed>, List<Signed>>
        => binary(|stream: Vec<Integer>, added: Vec<Integer>| native::residual(&stream, &added)),
        checked with streams;

    /// `model_llama_choose logits`: the token of the first greatest logit.
    choose = "model_llama_choose": Function<List<Signed>, Token>
        => unary(|logits: Vec<Integer>| native::choose(&logits)),
        checked with logits;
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
) -> Supply<(Specified<Binary>, Specified<Church>, Specified<PlacesNumeral>)> {
    let store = library.store_mut();
    Ok([(0, 10, 10), (11, 6, 2), (3, 4, -1)]
        .map(|(epsilon, fraction, places)| {
            (
                Specified::value(Natural::from(epsilon), store),
                Specified::value(fraction, store),
                Specified::value(Places(places), store),
            )
        })
        .into())
}

/// Rows of one and of two angles, on one head and on two.
/// The arguments of a rotation: the fraction, the row of angles and the
/// vector.
type Rotation = (Specified<Church>, Specified<List<Pair<Signed, Signed>>>, Specified<List<Signed>>);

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
                Specified::value(fraction, store),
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
    Specified<Church>,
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
                Specified::value(fraction, store),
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
