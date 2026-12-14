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
//! A ternary matrix is never a term held whole: one layer's matrices
//! would take hundreds of millions of nodes and the model more than the
//! store has handles. A [`TernaryMatrix`] is held natively, four weights a
//! byte, and a row is a term only while a product reads it: a released
//! model's matrices are held for each application
//! ([`Lifetime::Application`]). Its product is the integer family's
//! product of a matrix held in a form, in the
//! [ternary form](ProductForm::Ternary), so that the group's definitions
//! name no form and the product's laws are that form's.
//!
//! A layer is a component, and so is its attention part ([`Layer`],
//! [`Attention`]): each a term of the whole part, with the keys and the
//! values of the positions before as lists, and a native definition that
//! applies its children. [`BitNetForward`] runs a whole model a position
//! at a time through those native definitions, as a straight line of the
//! children's applications, the float family's attention head among them,
//! the keys and values kept between positions; [`ModelWeights`] is the
//! model as it takes it. The token's row of the embedding is selected by
//! the Llama's lookup ([`Lookup`](components::Lookup)), an application
//! like any other.
//!
//! A whole position is one component too, [`Step`]: from the model held
//! as a constant ([`ModelParts`]), the log of what the positions before
//! added and a token, what the token's position adds and the scores of
//! the stream it leaves, the candidates of the classifier's first pass
//! [within](components::Within) its reach, with their scores and logits.
//! [`BitNetGeneration`] runs it in the rolling window of the control
//! family's loops, choosing the first best candidate, the token
//! `BitNetForward` finds, or drawing by the library's sampler with a
//! [`DrawTable`](components::DrawTable) the candidates' [`Reach`] covers,
//! which draws as it would among every token.

pub mod classifier;
pub mod components;
mod embedding;
mod forward;
mod laws;
mod matrix;
mod model;
pub mod step;
#[cfg(test)]
mod tests;
mod types;
mod weights;

pub use self::embedding::{Bfloat16, Embedding, EmbeddingError};
pub use self::forward::{BitNetForward, HeadCache, Prediction};
pub use self::matrix::{TernaryMatrix, TernaryMatrixError, TernaryRow, Trit};
pub use self::model::{ModelWeights, Part, WeightsError};
pub use self::step::{BitNetEntry, BitNetGeneration, EntryValue, HeadEntry, ModelParts, Step};
pub use self::types::{
    AttentionParts, BfloatRows, FeedForwardParts, FirstPassTerm, LayerConstantsTerm, LayerParts,
    ScaledTernaryRows, ScoreBoundsTerm,
};
pub use self::weights::{
    AttentionWeights, ClassifierWeights, FeedForwardWeights, LayerConstants, LayerWeights,
};

use self::classifier::{ClassifyOptions, FirstPassRows, Reach, ScoreBounds};
use self::components::{
    Attention, Best, Candidates, Choose, ClassifierStream, Classify, Embed, FeedForward, HeadLists,
    Layer, Linear, PartResult, RotateHalves, Score, Scored, ScoredValue, Scores, Slice,
    TernaryApply, Within, drawn_from,
};
use crate::ProductForm;
use crate::TokenId;
use crate::components::Naming;
use crate::components::control::generate::{ShowType, ShownRest};
use crate::components::model::llama::components::SamplingTerm;
use crate::evaluation::{Held, HeldName, Lifetime, SharedValue, TermCell, native};
use crate::library::Library;
use crate::number::{Floating, Integer, Natural};
use crate::reference::native::{binary, curried, ternary, unary};
use crate::reference::{Specified, Supply};
use crate::typed::number::Binary;
use crate::typed::{
    Byte, Church, Float, FloatFormat, Function, Function2, Function3, Function4, Function5, List,
    Optional, Pair, Signed, TermType, Token, Vector,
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

/// The row of `weights`, −1, 0 and 1.
fn trits(weights: &[i8]) -> TernaryRow {
    weights
        .iter()
        .map(|&weight| Trit::from_value(i64::from(weight)).expect("a weight of −1, 0 or 1"))
        .collect()
}

/// The arguments of a ternary matrix applied: the format, a matrix, a scale
/// and integers.
type ApplyArguments<const P: usize, const W: usize> = (
    Specified<FloatFormat<P, W>>,
    Specified<ScaledTernaryRows<P, W>>,
    Specified<Float<P, W>>,
    Specified<List<Signed>>,
);

/// A matrix of one row and one of several, on integers of eight bits and
/// zeros, with scales from quantisations.
fn ternary_maps<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<ApplyArguments<P, W>> {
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
            let integers: Vec<Integer> = integers.iter().map(|&x| Integer::from(x)).collect();
            (
                Specified::value((), store),
                Specified::value(matrix, store),
                Specified::value(number(scale), store),
                Specified::value(integers, store),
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

/// The arguments of an attention part or a layer: the format, the
/// constants, the weights, the turns, the keys and the values before, and
/// the stream.
type PartArguments<Parts, const P: usize, const W: usize> = (
    Specified<FloatFormat<P, W>>,
    Specified<LayerConstantsTerm<P, W>>,
    Specified<Parts>,
    Specified<List<Pair<Float<P, W>, Float<P, W>>>>,
    Specified<HeadLists<P, W>>,
    Specified<HeadLists<P, W>>,
    Specified<List<Float<P, W>>>,
);

/// A layer four wide with two heads of two sharing one key-value head and
/// a hidden layer of three: its constants, its attention weights, its
/// feed-forward weights and the turns of `position`.
#[allow(clippy::type_complexity)]
fn small_layer<const P: usize, const W: usize>(
    position: u32,
) -> (LayerConstants<P, W>, LayerWeights<P, W>, Vec<(Floating<P, W>, Floating<P, W>)>) {
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    let numbers = |entries: &[f64]| entries.iter().map(|&x| number(x)).collect::<Vec<_>>();
    let matrix = |rows: &[&[i8]], scale: f64| {
        TernaryMatrix::new(rows.iter().map(|row| trits(row)).collect(), number(scale))
            .expect("rows of one length")
    };
    let square = |scale: f64| {
        matrix(&[&[1, -1, 0, 1], &[0, 1, 1, -1], &[-1, 0, 1, 1], &[1, 1, -1, 0]], scale)
    };
    let attention = AttentionWeights::new(
        0,
        numbers(&[1.0, -0.5, 2.0, 0.75]),
        [
            square(0.5),
            matrix(&[&[1, 0, -1, 1], &[-1, 1, 0, 1]], 1.25),
            matrix(&[&[0, 1, 1, -1], &[1, -1, 1, 0]], 0.875),
            square(1.5),
        ],
        numbers(&[0.5, 1.0, -1.5, 2.0]),
        Lifetime::Session,
    );
    let feed_forward = FeedForwardWeights::new(
        0,
        numbers(&[1.0, -2.0, 0.5, 1.25]),
        [
            matrix(&[&[1, -1, 0, 1], &[0, 0, 1, -1], &[-1, 1, 1, 0]], 1.5),
            matrix(&[&[1, 1, -1, 0], &[-1, 1, 0, 1], &[0, -1, 1, 1]], 0.625),
            matrix(&[&[1, 0, -1], &[-1, 1, 1], &[0, 1, 0], &[1, -1, 1]], 2.25),
        ],
        numbers(&[0.75, 1.5, -0.5]),
        Lifetime::Session,
    );
    let constants = LayerConstants {
        epsilon: number(1e-5),
        floor: number(1e-5),
        head_scale: number(2.0).square_root(),
        group: 2,
    };
    let angle = f64::from(position);
    let turns = vec![(number(angle.cos()), number(angle.sin()))];
    (constants, LayerWeights { attention, feed_forward }, turns)
}

/// The keys and the values of one key-value head two wide at
/// `positions` positions before.
fn small_cache<const P: usize, const W: usize>(
    positions: usize,
) -> [Vec<Vec<Vec<Floating<P, W>>>>; 2] {
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    let keys = (0..positions).map(|u| vec![number(0.5 + u as f64), number(-1.25)]).collect();
    let values = (0..positions).map(|u| vec![number(1.5), number(u as f64 - 0.75)]).collect();
    [vec![keys], vec![values]]
}

/// A small layer's attention part at the first position and at the
/// second, and the stream it is given.
fn attention_parts<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<PartArguments<AttentionParts<P, W>, P, W>> {
    let stream = |store: &mut _| {
        let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
        Specified::value(vec![number(0.25), number(-1.5), number(3.0), number(0.0)], store)
    };
    Ok((0..2)
        .map(|position| {
            let (constants, layer, turns) = small_layer::<P, W>(position);
            let [keys, values] = small_cache::<P, W>(position as usize);
            let store = library.store_mut();
            (
                Specified::value((), store),
                Specified::value(constants, store),
                Specified::value(layer.attention, store),
                Specified::value(turns, store),
                Specified::value(keys, store),
                Specified::value(values, store),
                stream(store),
            )
        })
        .collect())
}

/// A small layer at the first position and at the second, and the stream
/// it is given.
fn layer_parts<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<PartArguments<LayerParts<P, W>, P, W>> {
    Ok(attention_parts::<P, W>(library)?
        .into_iter()
        .enumerate()
        .map(|(position, (format, constants, _, turns, keys, values, x))| {
            let (_, layer, _) = small_layer::<P, W>(position as u32);
            (
                format,
                constants,
                Specified::value(layer, library.store_mut()),
                turns,
                keys,
                values,
                x,
            )
        })
        .collect())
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

/// The arguments of a score, and of a row widened: the format, a row and
/// the stream.
type ScoreArguments<const P: usize, const W: usize> =
    (Specified<FloatFormat<P, W>>, Specified<List<Float<8, 8>>>, Specified<List<Float<P, W>>>);

/// The arguments of the best token: the tokens and their scores.
type BestArguments<const P: usize, const W: usize> =
    (Specified<List<Token>>, Specified<List<Float<P, W>>>);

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
    classifier_reaching(Reach::BEST)
}

/// The classifier of [`small_embedding`] whose candidates cover `reach`,
/// its first pass in the plain form.
fn classifier_reaching<const P: usize, const W: usize>(reach: Reach) -> ClassifierWeights<P, W> {
    let options = ClassifyOptions { reach, ..ClassifyOptions::DEFAULT };
    ClassifierWeights::new(small_embedding(), options, ProductForm::Plain, Lifetime::Session)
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

/// Rows of the small embedding, and an empty row, in the format.
fn embedded_tokens<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<(Specified<FloatFormat<P, W>>, Specified<List<Float<8, 8>>>)> {
    let embedding = small_embedding();
    let store = library.store_mut();
    Ok([embedding.row(0), embedding.row(2), Vec::new()]
        .into_iter()
        .map(|row| (Specified::value((), store), Specified::value(row, store)))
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
    let cases: [(&[u32], &[f64]); 4] = [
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
                Specified::value(tokens.iter().copied().map(TokenId::new).collect(), store),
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
    Specified<FirstPassTerm>,
    Specified<ScoreBoundsTerm>,
    Specified<BfloatRows>,
    Specified<List<Float<P, W>>>,
);

/// The small classifier on its streams.
fn classified_streams<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<ClassifyArguments<P, W>> {
    let ClassifierWeights { factor, first_pass, bounds, embedding, .. } =
        small_classifier::<P, W>();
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

/// The value of a [`SamplingTerm`]: its length and its trie.
type SamplingValue = <SamplingTerm as TermType>::Value;

/// The scores of candidates: a clear best, equal best scores and the two
/// zeros, with logits of their own.
fn scored_choices<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<(Specified<Scored<P, W>>,)> {
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    let cases: [(&[u32], &[f64]); 3] =
        [(&[3, 5, 9], &[1.0, 2.5, -4.0]), (&[0, 3], &[1.5, 1.5]), (&[1, 2], &[-0.0, 0.0])];
    let store = library.store_mut();
    Ok(cases
        .iter()
        .map(|(tokens, scores)| {
            let tokens = tokens.iter().copied().map(TokenId::new).collect();
            let logits = scores.iter().map(|&x| Integer::from(x as i64)).collect();
            let scores = scores.iter().map(|&x| number(x)).collect();
            (Specified::value((tokens, (scores, logits)), store),)
        })
        .collect())
}

/// Scores kept whole by no entries, kept to the greatest and its ties by
/// one, cut at a logit as far below the greatest as the entries, kept
/// whole by entries past every logit, and empty.
fn within_cases<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<(Specified<Binary>, Specified<Scored<P, W>>)> {
    let number = |logit: i64| Floating::<53, 11>::from_f64(logit as f64 / 16.0).convert::<P, W>();
    let cases: [(u64, &[u32], &[i64]); 5] = [
        (0, &[3, 5, 9], &[10, -400, 7]),
        (1, &[0, 3, 4, 6], &[5, 9, 9, 8]),
        (4, &[1, 2, 3, 4, 5, 6], &[100, 96, 97, 103, 99, -1_000]),
        (1_000, &[7, 0, 2], &[-5, -3, -900]),
        (3, &[], &[]),
    ];
    let store = library.store_mut();
    Ok(cases
        .iter()
        .map(|&(entries, tokens, logits)| {
            let tokens = tokens.iter().copied().map(TokenId::new).collect();
            let scores = logits.iter().map(|&logit| number(logit)).collect();
            let logits = logits.iter().map(|&logit| Integer::from(logit)).collect();
            (
                Specified::value(Natural::from(entries), store),
                Specified::value((tokens, (scores, logits)), store),
            )
        })
        .collect())
}

/// The arguments of the scores: the format, `2^q`, the first pass, the
/// bounds, the embedding, `2^f` and the stream.
type ScoresArguments<const P: usize, const W: usize> = (
    Specified<FloatFormat<P, W>>,
    Specified<Float<P, W>>,
    Specified<FirstPassTerm>,
    Specified<ScoreBoundsTerm>,
    Specified<BfloatRows>,
    Specified<Float<P, W>>,
    Specified<List<Float<P, W>>>,
);

/// The small classifier for the best alone and for a draw that reaches
/// some of the other tokens, on a stream with a clear best and on one
/// with a tie.
fn scored_streams<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<ScoresArguments<P, W>> {
    let reaches = [Reach::BEST, Reach { logits: 4, entries: 40 }];
    let store = library.store_mut();
    let mut supply = Vec::new();
    for reach in reaches {
        let classifier = classifier_reaching::<P, W>(reach);
        for stream in small_streams::<P, W>().into_iter().take(2) {
            supply.push((
                Specified::value((), store),
                Specified::value(classifier.factor, store),
                Specified::value(classifier.first_pass.value().clone(), store),
                Specified::value(classifier.bounds.value().clone(), store),
                Specified::value(classifier.embedding.value().clone(), store),
                Specified::value(classifier.logit_factor, store),
                Specified::value(stream, store),
            ));
        }
    }
    Ok(supply)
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

    /// `model_bitnet_slice s c x`: the `c` entries of `x` from the `s`th
    /// on.
    slice[P = 24, W = 8] = "model_bitnet_slice":
        Function3<Church, Church, List<Float<P, W>>, List<Float<P, W>>>
        => ternary(|start: u64, count: u64, x: Vec<Floating<P, W>>| {
            let cell = TermCell::new();
            native::<Slice<P, W>>((&start, &count, SharedValue::new(&x, &cell)))
        });

    /// `model_bitnet_ternary_apply format m s v`: the rows of `m`, in the
    /// ternary form, applied to the integers `v`, quantised with the scale
    /// `s`, and the sums scaled back by the scale of `m` over `s`.
    ternary_apply[P = 24, W = 8] = "model_bitnet_ternary_apply":
        Function4<
            FloatFormat<P, W>,
            ScaledTernaryRows<P, W>,
            Float<P, W>,
            List<Signed>,
            List<Float<P, W>>,
        >
        => curried(
            |(): (), matrix: TernaryMatrix<P, W>, scale: Floating<P, W>, integers: Vec<Integer>| {
                native::<TernaryApply<P, W>>((&(), &held(matrix), &scale, &integers))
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

    /// `model_bitnet_float32_attention format constants parts turns keys values x`:
    /// the attention part of a layer in binary32: the stream after it, and the key and
    /// the value of the position for every key-value head.
    attention = "model_bitnet_float32_attention":
        Function2<
            FloatFormat<24, 8>,
            LayerConstantsTerm<24, 8>,
            Function5<
                AttentionParts<24, 8>,
                List<Pair<Float<24, 8>, Float<24, 8>>>,
                HeadLists<24, 8>,
                HeadLists<24, 8>,
                List<Float<24, 8>>,
                PartResult<24, 8>,
            >,
        >
        => curried(
            |(): (),
             constants: LayerConstants<24, 8>,
             parts: AttentionWeights<24, 8>,
             turns: Vec<(Floating<24, 8>, Floating<24, 8>)>,
             keys: Vec<Vec<Vec<Floating<24, 8>>>>,
             values: Vec<Vec<Vec<Floating<24, 8>>>>,
             x: Vec<Floating<24, 8>>| {
                native::<Attention<24, 8>>((
                    &(),
                    &held(constants),
                    &held(parts),
                    &held(turns),
                    &keys,
                    &values,
                    &x,
                ))
            },
        ),
        checked with attention_parts::<24, 8>;

    /// `model_bitnet_float64_attention format constants parts turns keys values x`:
    /// the attention part of a layer in binary64: the stream after it, and the key and
    /// the value of the position for every key-value head.
    attention_binary64 = "model_bitnet_float64_attention":
        Function2<
            FloatFormat<53, 11>,
            LayerConstantsTerm<53, 11>,
            Function5<
                AttentionParts<53, 11>,
                List<Pair<Float<53, 11>, Float<53, 11>>>,
                HeadLists<53, 11>,
                HeadLists<53, 11>,
                List<Float<53, 11>>,
                PartResult<53, 11>,
            >,
        >
        => curried(
            |(): (),
             constants: LayerConstants<53, 11>,
             parts: AttentionWeights<53, 11>,
             turns: Vec<(Floating<53, 11>, Floating<53, 11>)>,
             keys: Vec<Vec<Vec<Floating<53, 11>>>>,
             values: Vec<Vec<Vec<Floating<53, 11>>>>,
             x: Vec<Floating<53, 11>>| {
                native::<Attention<53, 11>>((
                    &(),
                    &held(constants),
                    &held(parts),
                    &held(turns),
                    &keys,
                    &values,
                    &x,
                ))
            },
        ),
        checked with attention_parts::<53, 11>;

    /// `model_bitnet_float32_layer format constants parts turns keys values x`:
    /// a whole layer, its attention part and its feed-forward part in binary32: the stream after it, and the key and
    /// the value of the position for every key-value head.
    layer = "model_bitnet_float32_layer":
        Function2<
            FloatFormat<24, 8>,
            LayerConstantsTerm<24, 8>,
            Function5<
                LayerParts<24, 8>,
                List<Pair<Float<24, 8>, Float<24, 8>>>,
                HeadLists<24, 8>,
                HeadLists<24, 8>,
                List<Float<24, 8>>,
                PartResult<24, 8>,
            >,
        >
        => curried(
            |(): (),
             constants: LayerConstants<24, 8>,
             parts: LayerWeights<24, 8>,
             turns: Vec<(Floating<24, 8>, Floating<24, 8>)>,
             keys: Vec<Vec<Vec<Floating<24, 8>>>>,
             values: Vec<Vec<Vec<Floating<24, 8>>>>,
             x: Vec<Floating<24, 8>>| {
                native::<Layer<24, 8>>((
                    &(),
                    &held(constants),
                    &held(parts),
                    &held(turns),
                    &keys,
                    &values,
                    &x,
                ))
            },
        ),
        checked with layer_parts::<24, 8>;

    /// `model_bitnet_float64_layer format constants parts turns keys values x`:
    /// a whole layer, its attention part and its feed-forward part in binary64: the stream after it, and the key and
    /// the value of the position for every key-value head.
    layer_binary64 = "model_bitnet_float64_layer":
        Function2<
            FloatFormat<53, 11>,
            LayerConstantsTerm<53, 11>,
            Function5<
                LayerParts<53, 11>,
                List<Pair<Float<53, 11>, Float<53, 11>>>,
                HeadLists<53, 11>,
                HeadLists<53, 11>,
                List<Float<53, 11>>,
                PartResult<53, 11>,
            >,
        >
        => curried(
            |(): (),
             constants: LayerConstants<53, 11>,
             parts: LayerWeights<53, 11>,
             turns: Vec<(Floating<53, 11>, Floating<53, 11>)>,
             keys: Vec<Vec<Vec<Floating<53, 11>>>>,
             values: Vec<Vec<Vec<Floating<53, 11>>>>,
             x: Vec<Floating<53, 11>>| {
                native::<Layer<53, 11>>((
                    &(),
                    &held(constants),
                    &held(parts),
                    &held(turns),
                    &keys,
                    &values,
                    &x,
                ))
            },
        ),
        checked with layer_parts::<53, 11>;

    /// `model_bitnet_embed format row`: a token's row of the embedding,
    /// widened into the format.
    embed[P = 11, W = 8] = "model_bitnet_embed":
        Function2<FloatFormat<P, W>, List<Float<8, 8>>, List<Float<P, W>>>
        => binary(|(): (), row: Vec<Bfloat16>| native::<Embed<P, W>>((&(), &row))),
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
        Function3<ScoreBoundsTerm, Signed, List<Signed>, List<Token>>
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
        Function2<List<Token>, List<Float<P, W>>, Token>
        => binary(|tokens: Vec<TokenId>, scores: Vec<Floating<P, W>>| {
            native::<Best<P, W>>((&tokens, &scores))
        }),
        checked with best_tokens::<P, W>;

    /// `model_bitnet_classify format factor m bounds table x`: the best
    /// token of the stream `x`, found in two passes.
    classify[P = 11, W = 8] = "model_bitnet_classify":
        Function<
            FloatFormat<P, W>,
            Function5<Float<P, W>, FirstPassTerm, ScoreBoundsTerm, BfloatRows, List<Float<P, W>>, Token>,
        >
        => curried(
            |(): (),
             factor: Floating<P, W>,
             matrix: FirstPassRows,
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

    /// `model_bitnet_scores format factor m bounds table g x`: the
    /// candidates of the stream `x`, their scores in floating point and
    /// their logits, the scores times `g` rounded.
    scores[P = 11, W = 8] = "model_bitnet_scores":
        Function2<
            FloatFormat<P, W>,
            Float<P, W>,
            Function5<FirstPassTerm, ScoreBoundsTerm, BfloatRows, Float<P, W>, List<Float<P, W>>, Scored<P, W>>,
        >
        => curried(
            |(): (),
             factor: Floating<P, W>,
             matrix: FirstPassRows,
             bounds: ScoreBounds,
             table: Embedding,
             logits: Floating<P, W>,
             stream: Vec<Floating<P, W>>| {
                native::<Scores<P, W>>((
                    &(),
                    &factor,
                    &held(matrix),
                    &held(bounds),
                    &held(table),
                    &logits,
                    &stream,
                ))
            },
        ),
        checked with scored_streams::<P, W>;

    /// `model_bitnet_within entries scores`: the candidates of `scores`
    /// whose logits are fewer than `entries` below the greatest, every one
    /// if `entries` is zero; see [`Within`].
    within[P = 24, W = 8] = "model_bitnet_within":
        Function2<Binary, Scored<P, W>, Scored<P, W>>
        => binary(|entries: Natural, scores: ScoredValue<P, W>| {
            native::<Within<P, W>>((&entries, &scores))
        }),
        checked with within_cases::<P, W>;

    /// `model_bitnet_choose scores`: the first candidate with the
    /// greatest score.
    choose[P = 24, W = 8] = "model_bitnet_choose": Function<Scored<P, W>, Token>
        => unary(|scores: ScoredValue<P, W>| native::<Choose<P, W>>((&scores,))),
        checked with scored_choices::<P, W>;

    /// `model_bitnet_float32_step model log token`: what `token` adds to
    /// the log at the position after those it holds, and the scores of
    /// the stream it leaves, in binary32; see [`Step`].
    step = "model_bitnet_float32_step":
        Function3<ModelParts<24, 8>, List<BitNetEntry<24, 8>>, Token, Pair<BitNetEntry<24, 8>, Scored<24, 8>>>
        => ternary(|model: ModelWeights<24, 8>, log: Vec<EntryValue<24, 8>>, token: TokenId| {
            step::natively(&model, &log, token)
        }),
        checked with step::steps::<24, 8>;

    /// `model_bitnet_float64_step model log token`: the same in binary64.
    step_binary64 = "model_bitnet_float64_step":
        Function3<ModelParts<53, 11>, List<BitNetEntry<53, 11>>, Token, Pair<BitNetEntry<53, 11>, Scored<53, 11>>>
        => ternary(|model: ModelWeights<53, 11>, log: Vec<EntryValue<53, 11>>, token: TokenId| {
            step::natively(&model, &log, token)
        }),
        checked with step::steps::<53, 11>;

    /// `model_bitnet_float32_window model count end size prompt`: the
    /// model's tokens after `prompt` in a rolling window, in binary32, as
    /// `generate_window` makes them.
    window = "model_bitnet_float32_window": Function<
            ModelParts<24, 8>,
            Function4<Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
        >
        => curried(step::windowed::<24, 8>),
        checked with step::windows::<24, 8>;

    /// `model_bitnet_float64_window model count end size prompt`: the
    /// same in binary64.
    window_binary64 = "model_bitnet_float64_window": Function<
            ModelParts<53, 11>,
            Function4<Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
        >
        => curried(step::windowed::<53, 11>),
        checked with step::windows::<53, 11>;

    /// `model_bitnet_draw table scores state`: the candidate drawn from
    /// the logits of `scores` by `sample_logits table`, and the state of
    /// the generator after.
    draw[P = 24, W = 8] = "model_bitnet_draw":
        Function3<SamplingTerm, Scored<P, W>, Binary, Pair<Binary, Binary>>
        => ternary(|table: SamplingValue, scores: ScoredValue<P, W>, state: Natural| {
            drawn_from(&table, &scores, state)
        }),
        checked with step::drawn_scores::<P, W>;

    /// `model_bitnet_float32_drawn model table seed count end size
    /// prompt`: the window's tokens each drawn by `model_bitnet_draw
    /// table` with the generator's state, `seed` at first, as
    /// `generate_window_drawn` draws them, in binary32.
    drawn = "model_bitnet_float32_drawn": Function3<
            ModelParts<24, 8>,
            SamplingTerm,
            Binary,
            Function4<Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
        >
        => curried(step::drawn::<24, 8>),
        checked with step::draws::<24, 8>(2);

    /// `model_bitnet_float64_drawn model table seed count end size
    /// prompt`: the same in binary64.
    drawn_binary64 = "model_bitnet_float64_drawn": Function3<
            ModelParts<53, 11>,
            SamplingTerm,
            Binary,
            Function4<Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>, List<Token>>,
        >
        => curried(step::drawn::<53, 11>),
        checked with step::draws::<53, 11>(1);

    /// `model_bitnet_float32_shown model show shown count end size
    /// prompt`: the tokens `model_bitnet_float32_window` puts out, each
    /// shown by `show` on what is shown so far, from `shown` on, and what
    /// is shown after the last, as `generate_window_shown` gives them.
    shown<S = List<Byte>> = "model_bitnet_float32_shown":
        Function3<ModelParts<24, 8>, ShowType<S>, S, ShownRest<S>>
        => curried(step::shown::<24, 8, S>),
        checked with step::shows::<24, 8>;

    /// `model_bitnet_float64_shown model show shown count end size
    /// prompt`: the same in binary64.
    shown_binary64<S = List<Byte>> = "model_bitnet_float64_shown":
        Function3<ModelParts<53, 11>, ShowType<S>, S, ShownRest<S>>
        => curried(step::shown::<53, 11, S>),
        checked with step::shows::<53, 11>;

    /// `model_bitnet_float32_drawn_shown model table show from count end
    /// size prompt`: the tokens `model_bitnet_float32_drawn` puts out from
    /// the seed, where `from` is `pair seed shown`, shown as
    /// `model_bitnet_float32_shown` shows them.
    drawn_shown<S = List<Byte>> = "model_bitnet_float32_drawn_shown":
        Function4<ModelParts<24, 8>, SamplingTerm, ShowType<S>, Pair<Binary, S>, ShownRest<S>>
        => curried(step::drawn_shown::<24, 8, S>),
        checked with step::drawn_shows::<24, 8>(2);

    /// `model_bitnet_float64_drawn_shown model table show from count end
    /// size prompt`: the same in binary64.
    drawn_shown_binary64<S = List<Byte>> = "model_bitnet_float64_drawn_shown":
        Function4<ModelParts<53, 11>, SamplingTerm, ShowType<S>, Pair<Binary, S>, ShownRest<S>>
        => curried(step::drawn_shown::<53, 11, S>),
        checked with step::drawn_shows::<53, 11>(1);
}
