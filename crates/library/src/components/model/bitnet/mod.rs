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
    BfloatRows, FeedForwardParts, PreparedActivations, ScaledTernaryRows, ScoreBoundsTerm,
    SignedTrit, SignedTrits,
};
pub use self::weights::{ClassifierWeights, FeedForwardWeights};

use self::classifier::{ClassifyOptions, ScoreBounds};
use self::components::{
    Best, Candidates, ClassifierStream, Classify, Embed, FeedForward, Linear, PrepareTernary,
    RotateHalves, Score, TernaryApply, TernaryRowProduct,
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
    Church, Float, FloatFormat, Function, Function2, Function3, Function4, Function5, List, Pair,
    Signed, Vector,
};
use crate::{FormedMatrix, ProductForm, TaggedRows};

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

/// The arguments of the stream's integers: the format, `2^q` and the
/// stream.
type StreamArguments<const P: usize, const W: usize> =
    (Specified<FloatFormat<P, W>>, Specified<Float<P, W>>, Specified<List<Float<P, W>>>);

/// The arguments of the candidates: the bounds, `Δ` and the scores.
type CandidateArguments = (Specified<ScoreBoundsTerm>, Specified<Signed>, Specified<List<Signed>>);

/// The arguments of a score: the format, a row and the stream.
type ScoreArguments<const P: usize, const W: usize> =
    (Specified<FloatFormat<P, W>>, Specified<List<Float<8, 8>>>, Specified<List<Float<P, W>>>);

/// The arguments of the best token: the tokens and their scores.
type BestArguments<const P: usize, const W: usize> =
    (Specified<List<Church>>, Specified<List<Float<P, W>>>);

/// A number of binary64 in bfloat16.
fn bfloat(x: f64) -> Bfloat16 {
    Floating::<53, 11>::from_f64(x).convert()
}

/// Four tokens of two numbers: a row, a row of zeros, a large row and the
/// first again.
fn small_embedding() -> Embedding {
    let rows: [[f64; 2]; 4] = [[0.5, -0.25], [0.0, 0.0], [-1.0, 2.0], [0.5, -0.25]];
    Embedding::new(rows.iter().map(|row| row.iter().map(|&x| bfloat(x)).collect()))
        .expect("rows of one length")
}

/// The classifier of [`small_embedding`], its first pass in the plain form.
fn small_classifier<const P: usize, const W: usize>() -> ClassifierWeights<P, W> {
    ClassifierWeights::new(
        small_embedding(),
        ClassifyOptions::DEFAULT,
        ProductForm::Plain,
        Lifetime::Session,
    )
    .expect("a classifier")
}

/// Streams of two in the format: a clear best, a tie of the first and the
/// last token, and a stream of zeros, for which every token is best.
fn small_streams<const P: usize, const W: usize>() -> Vec<Vec<Floating<P, W>>> {
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    [[-0.75, 3.0], [2.0, 0.5], [0.0, 0.0]]
        .iter()
        .map(|stream| stream.iter().map(|&x| number(x)).collect())
        .collect()
}

/// Rows of the small embedding, one past its end, in the format.
fn embedded_tokens<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<(Specified<FloatFormat<P, W>>, Specified<BfloatRows>, Specified<Church>)> {
    let store = library.store_mut();
    Ok([0_u64, 2, 4]
        .into_iter()
        .map(|token| {
            (
                Specified::value((), store),
                Specified::value(small_embedding(), store),
                Specified::value(token, store),
            )
        })
        .collect())
}

/// Streams of every sign, ties among them, times `2^10`.
fn classifier_streams<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<StreamArguments<P, W>> {
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    let streams: [&[f64]; 3] = [&[], &[0.25, -1.5], &[0.5 / 1024.0, 1.5 / 1024.0, -2.5 / 1024.0]];
    let store = library.store_mut();
    Ok(streams
        .iter()
        .map(|stream| {
            (
                Specified::value((), store),
                Specified::value(stream_factor_of::<P, W>(), store),
                Specified::value(stream.iter().map(|&x| number(x)).collect::<Vec<_>>(), store),
            )
        })
        .collect())
}

/// `2^q` for the default classifier.
fn stream_factor_of<const P: usize, const W: usize>() -> Floating<P, W> {
    components::stream_factor(ClassifyOptions::DEFAULT.fraction)
}

/// The bounds of the small classifier, with the integers of its streams.
fn widened_streams(
    library: &mut Library,
) -> Supply<(Specified<ScoreBoundsTerm>, Specified<List<Signed>>)> {
    let bounds = small_classifier::<24, 8>().bounds.value().clone();
    let integers: [&[i64]; 3] = [&[-768, 3_072], &[0, 0], &[2_048, 512]];
    let store = library.store_mut();
    Ok(integers
        .iter()
        .map(|stream| {
            let stream: Vec<Integer> = stream.iter().map(|&x| Integer::from(x)).collect();
            (Specified::value(bounds.clone(), store), Specified::value(stream, store))
        })
        .collect())
}

/// The bounds of the small classifier with widenings and integer scores
/// that leave one candidate, two, and all.
fn scored_tokens(library: &mut Library) -> Supply<CandidateArguments> {
    let bounds: ScoreBounds = small_classifier::<24, 8>().bounds.value().clone();
    let cases: [(i64, [i64; 4]); 3] = [
        (500, [-1_000, 0, 900_000, -1_000]),
        (500, [800_000, 0, -900_000, 800_000]),
        (2_000_000, [3, 0, -5, 3]),
    ];
    let store = library.store_mut();
    Ok(cases
        .iter()
        .map(|(widening, scores)| {
            let scores: Vec<Integer> = scores.iter().map(|&x| Integer::from(x)).collect();
            (
                Specified::value(bounds.clone(), store),
                Specified::value(Integer::from(*widening), store),
                Specified::value(scores, store),
            )
        })
        .collect())
}

/// Rows of the small embedding with the small streams.
fn scored_rows<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<ScoreArguments<P, W>> {
    let embedding = small_embedding();
    let streams = small_streams::<P, W>();
    let store = library.store_mut();
    Ok([0, 2]
        .into_iter()
        .zip(streams)
        .map(|(token, stream)| {
            (
                Specified::value((), store),
                Specified::value(embedding.row(token), store),
                Specified::value(stream, store),
            )
        })
        .collect())
}

/// Tokens with scores: a clear best, equal best scores, the two zeros
/// and no token at all.
fn best_tokens<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<BestArguments<P, W>> {
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    let cases: [(&[u64], &[f64]); 4] = [
        (&[3, 5, 9], &[1.0, 2.5, -4.0]),
        (&[0, 3], &[1.5, 1.5]),
        (&[1, 2], &[-0.0, 0.0]),
        (&[], &[]),
    ];
    let store = library.store_mut();
    Ok(cases
        .iter()
        .map(|(tokens, scores)| {
            (
                Specified::value(tokens.to_vec(), store),
                Specified::value(scores.iter().map(|&x| number(x)).collect::<Vec<_>>(), store),
            )
        })
        .collect())
}

/// The arguments of the classifier: the format, `2^q`, the first pass,
/// the bounds, the embedding and the stream.
type ClassifyArguments<const P: usize, const W: usize> = (
    Specified<FloatFormat<P, W>>,
    Specified<Float<P, W>>,
    Specified<TaggedRows>,
    Specified<ScoreBoundsTerm>,
    Specified<BfloatRows>,
    Specified<List<Float<P, W>>>,
);

/// The small classifier on its streams.
fn classified_streams<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<ClassifyArguments<P, W>> {
    let ClassifierWeights { factor, first_pass, bounds, embedding } = small_classifier::<P, W>();
    let store = library.store_mut();
    Ok(small_streams::<P, W>()
        .into_iter()
        .take(2)
        .map(|stream| {
            (
                Specified::value((), store),
                Specified::value(factor, store),
                Specified::value(first_pass.value().clone(), store),
                Specified::value(bounds.value().clone(), store),
                Specified::value(embedding.value().clone(), store),
                Specified::value(stream, store),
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

    /// `model_bitnet_embed format table t`: row `t` of the embedding,
    /// widened into the format; the empty row past the end.
    embed[P = 11, W = 8] = "model_bitnet_embed":
        Function3<FloatFormat<P, W>, BfloatRows, Church, List<Float<P, W>>>
        => ternary(|(): (), table: Embedding, token: u64| {
            native::<Embed<P, W>>((&(), &held(table), &token))
        }),
        checked with embedded_tokens::<P, W>;

    /// `model_bitnet_classifier_stream format factor x`: every entry of
    /// `x` times `factor`, rounded to the nearest integer.
    classifier_stream[P = 24, W = 8] = "model_bitnet_classifier_stream":
        Function3<FloatFormat<P, W>, Float<P, W>, List<Float<P, W>>, List<Signed>>
        => ternary(|(): (), factor: Floating<P, W>, stream: Vec<Floating<P, W>>| {
            native::<ClassifierStream<P, W>>((&(), &factor, &stream))
        }),
        checked with classifier_streams::<P, W>;

    /// `model_bitnet_widening bounds X`: the part of every row's doubled
    /// bound that belongs to the stream's integers.
    widening = "model_bitnet_widening": Function2<ScoreBoundsTerm, List<Signed>, Signed>
        => binary(|bounds: ScoreBounds, stream: Vec<Integer>| bounds.widening(&stream)),
        checked with widened_streams;

    /// `model_bitnet_candidates bounds Δ S`: the tokens the first pass
    /// cannot rule out.
    candidates = "model_bitnet_candidates":
        Function3<ScoreBoundsTerm, Signed, List<Signed>, List<Church>>
        => ternary(|bounds: ScoreBounds, widening: Integer, scores: Vec<Integer>| {
            native::<Candidates>((&held(bounds), &widening, &scores))
        }),
        checked with scored_tokens;

    /// `model_bitnet_score format row x`: a bfloat16 row's dot product
    /// with `x` in the format.
    score[P = 24, W = 8] = "model_bitnet_score":
        Function3<FloatFormat<P, W>, List<Float<8, 8>>, List<Float<P, W>>, Float<P, W>>
        => ternary(|(): (), row: Vec<Bfloat16>, stream: Vec<Floating<P, W>>| {
            native::<Score<P, W>>((&(), &row, &stream))
        }),
        checked with scored_rows::<P, W>;

    /// `model_bitnet_best tokens scores`: the first token with the
    /// greatest score.
    best[P = 24, W = 8] = "model_bitnet_best":
        Function2<List<Church>, List<Float<P, W>>, Church>
        => binary(|tokens: Vec<u64>, scores: Vec<Floating<P, W>>| {
            native::<Best<P, W>>((&tokens, &scores))
        }),
        checked with best_tokens::<P, W>;

    /// `model_bitnet_classify format factor m bounds table x`: the best
    /// token of the stream `x`, found in two passes.
    classify[P = 11, W = 8] = "model_bitnet_classify":
        Function<
            FloatFormat<P, W>,
            Function5<Float<P, W>, TaggedRows, ScoreBoundsTerm, BfloatRows, List<Float<P, W>>, Church>,
        >
        => curried(
            |(): (),
             factor: Floating<P, W>,
             matrix: FormedMatrix,
             bounds: ScoreBounds,
             table: Embedding,
             stream: Vec<Floating<P, W>>| {
                native::<Classify<P, W>>((
                    &(),
                    &factor,
                    &held(matrix),
                    &held(bounds),
                    &held(table),
                    &stream,
                ))
            },
        ),
        checked with classified_streams::<P, W>;
}
