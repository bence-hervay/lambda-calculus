//! What the group's components are checked on: a small model's
//! matrices, layers, caches, embedding and classifier, the streams they
//! read, and the arguments each component is checked with.

use super::classifier::{ClassifyOptions, Reach, ScoreBounds};
use super::components::{HeadLists, Scored};
use super::{
    AttentionParts, AttentionWeights, Bfloat16, BfloatRows, ClassifierWeights, Embedding,
    FeedForwardParts, FeedForwardWeights, FirstPassTerm, LayerConstants, LayerConstantsTerm,
    LayerParts, LayerWeights, ScaledTernaryRows, ScoreBoundsTerm, TernaryMatrix, TernaryRow, Trit,
};
use crate::ProductForm;
use crate::TokenId;
use crate::components::model::llama::components::SamplingTerm;
use crate::evaluation::Lifetime;
use crate::library::Library;
use crate::number::{Floating, Integer, Natural};
use crate::reference::{Specified, Supply};
use crate::typed::number::Binary;
use crate::typed::{Float, FloatFormat, List, Pair, Signed, TermType, Token};

/// The row of `weights`, −1, 0 and 1.
pub(super) fn trits(weights: &[i8]) -> TernaryRow {
    weights
        .iter()
        .map(|&weight| Trit::from_value(i64::from(weight)).expect("a weight of −1, 0 or 1"))
        .collect()
}

/// The arguments of a ternary matrix applied: the format, a matrix, a scale
/// and integers.
pub(super) type ApplyArguments<const P: usize, const W: usize> = (
    Specified<FloatFormat<P, W>>,
    Specified<ScaledTernaryRows<P, W>>,
    Specified<Float<P, W>>,
    Specified<List<Signed>>,
);

/// A matrix of one row and one of several, on integers of eight bits and
/// zeros, with scales from quantisations.
pub(super) fn ternary_maps<const P: usize, const W: usize>(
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
pub(super) type FeedForwardArguments<const P: usize, const W: usize> = (
    Specified<FloatFormat<P, W>>,
    Specified<Float<P, W>>,
    Specified<Float<P, W>>,
    Specified<FeedForwardParts<P, W>>,
);

/// The parts of a feed-forward part two wide with a hidden layer of
/// three, with the epsilon and the floor of `BitNet` and with larger ones.
pub(super) fn feed_forward_parts<const P: usize, const W: usize>(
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
pub(super) type PartArguments<Parts, const P: usize, const W: usize> = (
    Specified<FloatFormat<P, W>>,
    Specified<LayerConstantsTerm<P, W>>,
    Specified<Parts>,
    Specified<List<Pair<Float<P, W>, Float<P, W>>>>,
    Specified<HeadLists<P, W>>,
    Specified<HeadLists<P, W>>,
    Specified<List<Float<P, W>>>,
);

/// A layer's constants, its weights and the turns of a position.
pub(super) type SmallLayer<const P: usize, const W: usize> =
    (LayerConstants<P, W>, LayerWeights<P, W>, Vec<(Floating<P, W>, Floating<P, W>)>);

/// A layer four wide with two heads of two sharing one key-value head and
/// a hidden layer of three: its constants, its attention weights, its
/// feed-forward weights and the turns of `position`.
pub(super) fn small_layer<const P: usize, const W: usize>(position: u32) -> SmallLayer<P, W> {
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
pub(super) fn small_cache<const P: usize, const W: usize>(
    positions: usize,
) -> [Vec<Vec<Vec<Floating<P, W>>>>; 2] {
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    let keys = (0..positions).map(|u| vec![number(0.5 + u as f64), number(-1.25)]).collect();
    let values = (0..positions).map(|u| vec![number(1.5), number(u as f64 - 0.75)]).collect();
    [vec![keys], vec![values]]
}

/// A small layer's attention part at the first position and at the
/// second, and the stream it is given.
pub(super) fn attention_parts<const P: usize, const W: usize>(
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
pub(super) fn layer_parts<const P: usize, const W: usize>(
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
pub(super) type LinearArguments<const P: usize, const W: usize> = (
    Specified<FloatFormat<P, W>>,
    Specified<Float<P, W>>,
    Specified<ScaledTernaryRows<P, W>>,
    Specified<List<Float<P, W>>>,
);

/// Matrices of one row and of several, on vectors of every size: one
/// whose largest entry sets the scale, one below the floor, and zeros.
pub(super) fn linear_maps<const P: usize, const W: usize>(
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
pub(super) type StreamArguments<const P: usize, const W: usize> =
    (Specified<FloatFormat<P, W>>, Specified<Float<P, W>>, Specified<List<Float<P, W>>>);

/// The arguments of the candidates: the bounds, `Δ` and the scores.
pub(super) type CandidateArguments =
    (Specified<ScoreBoundsTerm>, Specified<Signed>, Specified<List<Signed>>);

/// The arguments of a score, and of a row widened: the format, a row and
/// the stream.
pub(super) type ScoreArguments<const P: usize, const W: usize> =
    (Specified<FloatFormat<P, W>>, Specified<List<Float<8, 8>>>, Specified<List<Float<P, W>>>);

/// The arguments of the best token: the tokens and their scores.
pub(super) type BestArguments<const P: usize, const W: usize> =
    (Specified<List<Token>>, Specified<List<Float<P, W>>>);

/// A number of binary64 in bfloat16.
pub(super) fn bfloat(x: f64) -> Bfloat16 {
    Floating::<53, 11>::from_f64(x).convert()
}

/// Four tokens of two numbers: a row, a row of zeros, a large row and the
/// first again.
pub(super) fn small_embedding() -> Embedding {
    let rows: [[f64; 2]; 4] = [[0.5, -0.25], [0.0, 0.0], [-1.0, 2.0], [0.5, -0.25]];
    Embedding::new(rows.iter().map(|row| row.iter().map(|&x| bfloat(x)).collect()))
        .expect("rows of one length")
}

/// The classifier of [`small_embedding`], its first pass in the plain form.
pub(super) fn small_classifier<const P: usize, const W: usize>() -> ClassifierWeights<P, W> {
    classifier_reaching(Reach::BEST)
}

/// The classifier of [`small_embedding`] whose candidates cover `reach`,
/// its first pass in the plain form.
pub(super) fn classifier_reaching<const P: usize, const W: usize>(
    reach: Reach,
) -> ClassifierWeights<P, W> {
    let options = ClassifyOptions { reach, ..ClassifyOptions::DEFAULT };
    ClassifierWeights::new(small_embedding(), options, ProductForm::Plain, Lifetime::Session)
        .expect("a classifier")
}

/// Streams of two in the format: a clear best, a tie of the first and the
/// last token, and a stream of zeros, for which every token is best.
pub(super) fn small_streams<const P: usize, const W: usize>() -> Vec<Vec<Floating<P, W>>> {
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    [[-0.75, 3.0], [2.0, 0.5], [0.0, 0.0]]
        .iter()
        .map(|stream| stream.iter().map(|&x| number(x)).collect())
        .collect()
}

/// Rows of the small embedding, and an empty row, in the format.
pub(super) fn embedded_tokens<const P: usize, const W: usize>(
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
pub(super) fn classifier_streams<const P: usize, const W: usize>(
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
pub(super) fn stream_factor_of<const P: usize, const W: usize>() -> Floating<P, W> {
    super::components::stream_factor(ClassifyOptions::DEFAULT.fraction)
}

/// The bounds of the small classifier, with the integers of its streams.
pub(super) fn widened_streams(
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
pub(super) fn scored_tokens(library: &mut Library) -> Supply<CandidateArguments> {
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
pub(super) fn scored_rows<const P: usize, const W: usize>(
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
pub(super) fn best_tokens<const P: usize, const W: usize>(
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
pub(super) type ClassifyArguments<const P: usize, const W: usize> = (
    Specified<FloatFormat<P, W>>,
    Specified<Float<P, W>>,
    Specified<FirstPassTerm>,
    Specified<ScoreBoundsTerm>,
    Specified<BfloatRows>,
    Specified<List<Float<P, W>>>,
);

/// The small classifier on its streams.
pub(super) fn classified_streams<const P: usize, const W: usize>(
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
pub(super) type SamplingValue = <SamplingTerm as TermType>::Value;

/// The scores of candidates: a clear best, equal best scores and the two
/// zeros, with logits of their own.
pub(super) fn scored_choices<const P: usize, const W: usize>(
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
pub(super) fn within_cases<const P: usize, const W: usize>(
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
pub(super) type ScoresArguments<const P: usize, const W: usize> = (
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
pub(super) fn scored_streams<const P: usize, const W: usize>(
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
