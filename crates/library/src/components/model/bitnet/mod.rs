//! `BitNet` b1.58 as components of the library, in floating point of any
//! format: binary64, the faithful one, and binary32, the cheap one.
//!
//! Every component is a [`Component`](crate::evaluation::Component) in
//! [`components`]: a term of the library and a native definition written
//! against an [`Evaluator`](crate::evaluation::Evaluator) of the
//! components it is made of, which are the float family's
//! [components](crate::components::float::components). The native
//! definitions follow the order of operations of `lambda-emulate`'s
//! `BitNet` pass, operation for operation, so that the native evaluator,
//! the terms and the pass agree to the bit: every operation rounds once,
//! and every sum is a left fold from `+0` in index order.
//!
//! The queries and the keys turn by halves: the checkpoints store a head
//! with entry `i` paired with entry `i + h/2`, and the ternary matrices
//! are applied as stored, so no row is permuted, which would change the
//! order of a score's sum. [`RotateHalves`] does it with the float
//! family's turn and a rotary table held as a constant, the cosines and
//! sines computed natively as for the Llama.
//!
//! A ternary matrix is never a term held whole: at about three nodes of
//! store a weight, one layer's matrices would take about 2·10⁸ nodes and
//! the model more than the store has handles. A [`TernaryMatrix`] is held
//! natively, four weights a byte, and a row is a term only while a product
//! reads it: a released model's matrices are held for each application
//! ([`Lifetime::Application`]).
//! The linear map is written against the two pieces of a product of
//! ternary rows, a preparation of the quantised vector and a row on the
//! prepared vector; the pieces here are the plain product, which states
//! what a faster one computes, and its laws are the cost such a one has
//! to beat.
//!
//! The best token is found in two passes ([`classifier`]): every token
//! scored in integers with a bound on how far each integer score is from
//! the score in floating point, and only the tokens the bound cannot rule
//! out scored in floating point. The embedding, which the classifier
//! reads too, is an [`Embedding`] held natively, sixteen bits a number.
//!
//! Attention waits for an exponential of binary64 with a term; until then
//! the group has what a step needs besides it.

pub mod classifier;
pub mod components;
mod embedding;
mod laws;
mod matrix;
#[cfg(test)]
mod tests;
mod types;
mod weights;

pub use self::embedding::{Bfloat16, Embedding, EmbeddingError};
pub use self::matrix::{TernaryMatrix, TernaryMatrixError, TernaryRow, Trit};
pub use self::types::{
    FeedForwardParts, PreparedActivations, ScaledTernaryRows, SignedTrit, SignedTrits,
};
pub use self::weights::FeedForwardWeights;

use self::components::{
    FeedForward, Linear, PrepareTernary, RotateHalves, TernaryApply, TernaryRowProduct,
};
use crate::components::Naming;
use crate::evaluation::{
    Held, HeldName, Lifetime, Preparation, PreparedValue, SharedValue, TermCell, native,
};
use crate::library::Library;
use crate::number::{Floating, Integer};
use crate::reference::native::{binary, curried, ternary, unary};
use crate::reference::{Specified, Supply};
use crate::typed::{
    Float, FloatFormat, Function, Function2, Function3, Function4, Function5, List, Pair, Signed,
    Vector,
};

/// The entries of a vector of `N`, from a native definition that gives as
/// many.
fn entries<T, const N: usize>(entries: Vec<T>) -> [T; N] {
    entries.try_into().unwrap_or_else(|_| unreachable!("a definition gives an entry for each"))
}

/// A value held under the name of what it stands for in a check.
fn held<T>(value: T) -> Held<T> {
    Held::new(HeldName::new("argument"), value)
}

/// The group's preparation of a vector for ternary rows, as a reference.
fn preparation(library: &Library) -> Specified<Function<List<Signed>, PreparedActivations>> {
    let term = library.typed(PrepareTernary::NAME).expect("the group defines its preparation");
    Specified::new(term, unary(|v: Vec<Integer>| v))
}

/// The row of `weights`, −1, 0 and 1.
fn trits(weights: &[i8]) -> TernaryRow {
    weights
        .iter()
        .map(|&weight| Trit::from_value(i64::from(weight)).expect("a weight of −1, 0 or 1"))
        .collect()
}

/// Rows on prepared vectors: as long as the vector, shorter and longer,
/// with every weight, on activations of eight bits and wider.
fn prepared_rows(
    library: &mut Library,
) -> Supply<(Specified<PreparedActivations>, Specified<SignedTrits>)> {
    let prepare = preparation(library);
    let cases: [(&[i64], &[i8]); 6] = [
        (&[], &[]),
        (&[5], &[1]),
        (&[3, -7, 0, 127, -128], &[1, -1, 0, 1, -1]),
        (&[100, 27, -5, 300_001], &[-1, 1, 1, 1]),
        (&[1, 2, 3], &[-1, -1]),
        (&[4], &[1, 1]),
    ];
    let store = library.store_mut();
    Ok(cases
        .map(|(activations, weights)| {
            let activations = activations.iter().map(|&x| Integer::from(x)).collect();
            let activations = prepare.apply(&Specified::value(activations, store), store);
            (activations, Specified::value(trits(weights), store))
        })
        .into())
}

/// The arguments of a ternary matrix applied: the format, a matrix, a scale
/// and prepared integers.
type ApplyArguments<const P: usize, const W: usize> = (
    Specified<FloatFormat<P, W>>,
    Specified<ScaledTernaryRows<P, W>>,
    Specified<Float<P, W>>,
    Specified<PreparedActivations>,
);

/// A matrix of one row and one of several, on integers of eight bits and
/// zeros, with scales from quantisations.
fn ternary_maps<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<ApplyArguments<P, W>> {
    let prepare = preparation(library);
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    let matrix = |rows: &[&[i8]], scale: f64| {
        TernaryMatrix::new(rows.iter().map(|row| trits(row)).collect(), number(scale))
            .expect("rows of one length")
    };
    let cases: [(TernaryMatrix<P, W>, f64, &[i64]); 3] = [
        (matrix(&[&[-1]], 0.5), 42.3, &[127]),
        (
            matrix(&[&[1, -1, 0, 1], &[0, 0, 0, 0], &[-1, -1, 1, 0]], 1.75),
            40.96,
            &[20, -51, 123, 0],
        ),
        (matrix(&[&[1, 1], &[-1, 1]], 2.5), 1.27e7, &[0, 0]),
    ];
    let store = library.store_mut();
    Ok(cases
        .into_iter()
        .map(|(matrix, scale, integers)| {
            let integers = integers.iter().map(|&x| Integer::from(x)).collect();
            (
                Specified::value((), store),
                Specified::value(matrix, store),
                Specified::value(number(scale), store),
                prepare.apply(&Specified::value(integers, store), store),
            )
        })
        .collect())
}

/// The constants of a feed-forward part: the format, `ε`, the floor and
/// the parts.
type FeedForwardArguments<const P: usize, const W: usize> = (
    Specified<FloatFormat<P, W>>,
    Specified<Float<P, W>>,
    Specified<Float<P, W>>,
    Specified<FeedForwardParts<P, W>>,
);

/// The parts of a feed-forward part two wide with a hidden layer of
/// three, with the epsilon and the floor of `BitNet` and with larger ones.
fn feed_forward_parts<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<FeedForwardArguments<P, W>> {
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    let numbers = |entries: &[f64]| entries.iter().map(|&x| number(x)).collect::<Vec<_>>();
    let matrix = |rows: &[&[i8]], scale: f64| {
        TernaryMatrix::new(rows.iter().map(|row| trits(row)).collect(), number(scale))
            .expect("rows of one length")
    };
    let gate = matrix(&[&[1, -1], &[0, 0], &[-1, 1]], 1.5);
    let up = matrix(&[&[1, 1], &[-1, 1], &[0, -1]], 0.625);
    let down = matrix(&[&[1, 0, -1], &[-1, 1, 1]], 2.25);
    let parts = FeedForwardWeights::new(
        0,
        numbers(&[1.0, -2.0]),
        [gate, up, down],
        numbers(&[0.75, 1.5, -0.5]),
        Lifetime::Session,
    );
    let store = library.store_mut();
    let format = Specified::value((), store);
    let parts = Specified::value(parts, store);
    Ok([(1e-5, 1e-5), (0.25, 0.5)]
        .map(|(epsilon, floor)| {
            let epsilon = Specified::value(number(epsilon), store);
            (format.clone(), epsilon, Specified::value(number(floor), store), parts.clone())
        })
        .into())
}

/// A linear map's arguments: the format, the floor, a matrix and a vector.
type LinearArguments<const P: usize, const W: usize> = (
    Specified<FloatFormat<P, W>>,
    Specified<Float<P, W>>,
    Specified<ScaledTernaryRows<P, W>>,
    Specified<List<Float<P, W>>>,
);

/// Matrices of one row and of several, on vectors of every size: one
/// whose largest entry sets the scale, one below the floor, and zeros.
fn linear_maps<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<LinearArguments<P, W>> {
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    let numbers = |entries: &[f64]| entries.iter().map(|&x| number(x)).collect::<Vec<_>>();
    let floor = number(1e-5);
    let matrix = |rows: &[&[i8]], scale: f64| {
        TernaryMatrix::new(rows.iter().map(|row| trits(row)).collect(), number(scale))
            .expect("rows of one length")
    };
    let cases = [
        (matrix(&[&[1]], 0.5), numbers(&[3.0])),
        (
            matrix(&[&[1, -1, 0, 1], &[0, 0, 0, 0], &[-1, -1, 1, 0]], 1.75),
            numbers(&[0.5, -1.25, 3.0, 0.0]),
        ),
        (matrix(&[&[1, 1], &[-1, 1]], 2.5), numbers(&[1e-7, -3e-6])),
        (matrix(&[&[1, 1], &[-1, 1]], 2.5), numbers(&[0.0, 0.0])),
    ];
    let store = library.store_mut();
    Ok(cases
        .into_iter()
        .map(|(matrix, x)| {
            (
                Specified::value((), store),
                Specified::value(floor, store),
                Specified::value(matrix, store),
                Specified::value(x, store),
            )
        })
        .collect())
}

crate::component_group! {
    /// The components of `BitNet` b1.58 in floating point of any format,
    /// each checked against its native definition.
    pub struct BitNet {
        family: "model",
        group: "bitnet",
        names: Naming::Prefixed(&["model"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `model_bitnet_rotate_halves format turns x`: every head of `x`, as wide as
    /// twice the table, its entry `i` turned with its entry `i + h/2` by
    /// the table's turn `i`.
    rotate_halves[P = 24, W = 8, T = 2, N = 9] = "model_bitnet_rotate_halves":
        Function3<
            FloatFormat<P, W>,
            Vector<Pair<Float<P, W>, Float<P, W>>, T>,
            Vector<Float<P, W>, N>,
            Vector<Float<P, W>, N>,
        >
        => ternary(
            |(): (), turns: [(Floating<P, W>, Floating<P, W>); T], x: [Floating<P, W>; N]| {
                let turned = native::<RotateHalves<P, W>>((&(), &held(turns.to_vec()), &x.to_vec()));
                entries::<_, N>(turned)
            },
        );

    /// `model_bitnet_prepare_ternary v`: the integers `v` prepared once for
    /// every ternary row that reads them, checked by what rows read.
    prepare_ternary = "model_bitnet_prepare_ternary": Function<List<Signed>, PreparedActivations>
        => unary(|v: Vec<Integer>| v);

    /// `model_bitnet_ternary_row p row`: `Σ row_i · v_i` for the vector `v`
    /// that `p` prepares, over the positions both have.
    ternary_row = "model_bitnet_ternary_row":
        Function2<PreparedActivations, SignedTrits, Signed>
        => binary(|activations: Vec<Integer>, row: TernaryRow| {
            let cells = [TermCell::new(), TermCell::new(), TermCell::new()];
            let activations = SharedValue::new(&activations, &cells[0]);
            let activations = PreparedValue::new(activations, &cells[1]);
            native::<TernaryRowProduct>((activations, SharedValue::new(&row, &cells[2])))
        }),
        checked with prepared_rows;

    /// `model_bitnet_ternary_apply format m s p`: the rows of `m` applied to
    /// the integers `p` prepares, quantised with the scale `s`, and the sums
    /// scaled back by the scale of `m` over `s`.
    ternary_apply[P = 24, W = 8] = "model_bitnet_ternary_apply":
        Function4<
            FloatFormat<P, W>,
            ScaledTernaryRows<P, W>,
            Float<P, W>,
            PreparedActivations,
            List<Float<P, W>>,
        >
        => curried(
            |(): (), matrix: TernaryMatrix<P, W>, scale: Floating<P, W>, integers: Vec<Integer>| {
                let cells = [TermCell::new(), TermCell::new()];
                let integers = PreparedValue::new(SharedValue::new(&integers, &cells[0]), &cells[1]);
                native::<TernaryApply<P, W>>((&(), &held(matrix), &scale, integers))
            },
        ),
        checked with ternary_maps::<P, W>;

    /// `model_bitnet_linear format floor m x`: `x` quantised to eight bits
    /// with the floor `floor`, the ternary rows of `m` applied to the
    /// integers, and the sums scaled back by the scale of `m` over that of
    /// the quantisation.
    linear[P = 24, W = 8] = "model_bitnet_linear":
        Function4<
            FloatFormat<P, W>,
            Float<P, W>,
            ScaledTernaryRows<P, W>,
            List<Float<P, W>>,
            List<Float<P, W>>,
        >
        => curried(
            |(): (), floor: Floating<P, W>, matrix: TernaryMatrix<P, W>, x: Vec<Floating<P, W>>| {
                native::<Linear<P, W>>((&(), &floor, &held(matrix), &x))
            },
        ),
        checked with linear_maps::<P, W>;

    /// `model_bitnet_feed_forward format ε floor parts x`: the stream `x`
    /// with the feed-forward part of `parts` added; checked in binary16,
    /// where its every operation is cheapest.
    feed_forward[P = 11, W = 5, N = 2] = "model_bitnet_feed_forward":
        Function5<
            FloatFormat<P, W>,
            Float<P, W>,
            Float<P, W>,
            FeedForwardParts<P, W>,
            Vector<Float<P, W>, N>,
            Vector<Float<P, W>, N>,
        >
        => curried(
            |(): (),
             epsilon: Floating<P, W>,
             floor: Floating<P, W>,
             parts: FeedForwardWeights<P, W>,
             x: [Floating<P, W>; N]| {
                let added = native::<FeedForward<P, W>>((&(), &epsilon, &floor, &held(parts), &x.to_vec()));
                entries::<_, N>(added)
            },
        ),
        checked with feed_forward_parts::<P, W>;
}
