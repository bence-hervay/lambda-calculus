//! What the step and the loops are checked on: a model two wide made by
//! hand, at its first position and after it, and the sampler's table at a
//! temperature that spreads the draws of its scores; and the small model
//! of two layers the tests run with more fuel than a check has.

use super::{BitNetEntry, EntryValue, ModelParts, natively};
use crate::ProductForm;
use crate::TokenId;
use crate::components::control::generate::ShowType;
use crate::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
#[cfg(test)]
use crate::components::model::bitnet::checks::small_layer;
use crate::components::model::bitnet::checks::{bfloat, trits};
use crate::components::model::bitnet::classifier::{ClassifyOptions, Reach};
use crate::components::model::bitnet::components::Choose;
use crate::components::model::bitnet::components::Scored;
use crate::components::model::bitnet::embedding::Embedding;
use crate::components::model::bitnet::matrix::TernaryMatrix;
use crate::components::model::bitnet::model::ModelWeights;
use crate::components::model::bitnet::weights::{
    AttentionWeights, ClassifierWeights, FeedForwardWeights, LayerWeights,
};
use crate::components::model::llama::components::SamplingTerm;
use crate::components::model::llama::{Shape, Sizes};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::evaluation::{Lifetime, native};
use crate::library::Library;
use crate::number::{FixedExponential, Floating, Integer, Natural};
use crate::reference::native::binary;
use crate::reference::{Specified, Supply};
use crate::typed::number::Binary;
use crate::typed::{Byte, List, Optional, Pair, Token, Typed};

/// Two layers four wide, two heads of two that read one key-value head, a
/// hidden layer of three, five tokens and six positions.
#[cfg(test)]
pub(super) const SMALL: Sizes = Sizes {
    width: 4,
    hidden: 3,
    layers: 2,
    heads: 2,
    key_value_heads: 1,
    vocabulary: 5,
    context: 6,
};

/// Five rows of four: two that tie, one of zeros and two of their own.
fn embedding() -> Embedding {
    let rows: [[f64; 4]; 5] = [
        [0.5, -0.25, 1.0, 0.75],
        [-1.0, 2.0, 0.125, -0.5],
        [0.0, 0.0, 0.0, 0.0],
        [0.5, -0.25, 1.0, 0.75],
        [1.5, 0.375, -2.0, 0.25],
    ];
    Embedding::new(rows.iter().map(|row| row.iter().map(|&x| bfloat(x)).collect()))
        .expect("rows of one length")
}

/// The small model of [`SMALL`] in the format, the layers made by hand,
/// its classifier's candidates covering `reach`.
#[cfg(test)]
pub(super) fn model<const P: usize, const W: usize>(reach: Reach) -> ModelWeights<P, W> {
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    let shape = Shape::new(SMALL).expect("sizes that divide each other");
    let (constants, first, _) = small_layer::<P, W>(0);
    let (_, mut second, _) = small_layer::<P, W>(0);
    // The second layer's query is the first's output matrix and its gate
    // the first's up matrix, so that the two layers differ.
    second.attention.query = second.attention.output.clone();
    second.feed_forward.gate = second.feed_forward.up.clone();
    let layers: Vec<LayerWeights<P, W>> = vec![first, second];
    let rotary = (0..SMALL.context)
        .map(|position| {
            let angle = position as f64;
            vec![(number(angle.cos()), number(angle.sin()))]
        })
        .collect();
    let options = ClassifyOptions { reach, ..ClassifyOptions::DEFAULT };
    let classifier =
        ClassifierWeights::new(embedding(), options, ProductForm::Plain, Lifetime::Session)
            .expect("a classifier");
    let gains = [1.25, -0.5, 0.75, 2.0].iter().map(|&x| number(x)).collect();
    ModelWeights::new(shape, constants.epsilon, constants.floor, layers, gains, rotary, classifier)
        .expect("weights that fit")
}

/// The model the group checks its step and its loops on: one layer two
/// wide, one head that reads its own key and value, a hidden layer of
/// two, five tokens and six positions; narrow enough that a check reduces
/// two steps in binary32, or one in binary64, within its fuel.
pub(super) const CHECKED: Sizes = Sizes {
    width: 2,
    hidden: 2,
    layers: 1,
    heads: 1,
    key_value_heads: 1,
    vocabulary: 5,
    context: 6,
};

/// The model of [`CHECKED`] in the format, made by hand, its embedding
/// the first two columns of the small model's, its classifier's
/// candidates covering `reach`.
pub(super) fn checked_model<const P: usize, const W: usize>(reach: Reach) -> ModelWeights<P, W> {
    checked_model_with(CHECKED.context, reach)
}

/// The model of [`checked_model`] with `context` positions.
pub(in crate::components::model::bitnet) fn checked_model_with<const P: usize, const W: usize>(
    context: usize,
    reach: Reach,
) -> ModelWeights<P, W> {
    let number = |x: f64| Floating::<53, 11>::from_f64(x).convert::<P, W>();
    let numbers = |entries: &[f64]| entries.iter().map(|&x| number(x)).collect::<Vec<_>>();
    let matrix = |rows: [[i8; 2]; 2], scale: f64| {
        TernaryMatrix::new(rows.iter().map(|row| trits(row)).collect(), number(scale))
            .expect("rows of one length")
    };
    let attention = AttentionWeights::new(
        0,
        numbers(&[1.0, -0.5]),
        [
            matrix([[1, -1], [0, 1]], 0.5),
            matrix([[1, 1], [-1, 0]], 1.25),
            matrix([[0, 1], [1, -1]], 0.875),
            matrix([[-1, 1], [1, 1]], 1.5),
        ],
        numbers(&[0.5, 2.0]),
        Lifetime::Session,
    );
    let feed_forward = FeedForwardWeights::new(
        0,
        numbers(&[1.0, -2.0]),
        [
            matrix([[1, -1], [0, 1]], 1.5),
            matrix([[1, 1], [-1, 1]], 0.625),
            matrix([[1, 0], [-1, 1]], 2.25),
        ],
        numbers(&[0.75, 1.5]),
        Lifetime::Session,
    );
    let rotary = (0..context)
        .map(|position| {
            let angle = position as f64;
            vec![(number(angle.cos()), number(angle.sin()))]
        })
        .collect();
    let small = embedding();
    let embedding = Embedding::new((0..small.rows()).map(|token| small.row(token)[..2].to_vec()))
        .expect("rows of one length");
    let options = ClassifyOptions { reach, ..ClassifyOptions::DEFAULT };
    let classifier =
        ClassifierWeights::new(embedding, options, ProductForm::Plain, Lifetime::Session)
            .expect("a classifier");
    let shape = Shape::new(Sizes { context, ..CHECKED }).expect("sizes that divide each other");
    let (epsilon, floor) = (number(1e-5), number(1e-5));
    let layers = vec![LayerWeights { attention, feed_forward }];
    ModelWeights::new(shape, epsilon, floor, layers, numbers(&[1.25, -0.5]), rotary, classifier)
        .expect("weights that fit")
}

/// The logs of `weights` from the empty one on, after each of `tokens`.
pub(super) fn logs<const P: usize, const W: usize>(
    weights: &ModelWeights<P, W>,
    tokens: &[u32],
) -> Vec<Vec<EntryValue<P, W>>>
where
    Floating<P, W>: FixedExponential,
{
    let mut logs = vec![Vec::new()];
    for &token in tokens {
        let mut log: Vec<EntryValue<P, W>> = logs.last().cloned().expect("the empty log");
        let (entry, _) = natively(weights, &log, TokenId::new(token));
        log.push(entry);
        logs.push(log);
    }
    logs
}

/// The token the model chooses after `log` and `token`.
pub(super) fn chosen<const P: usize, const W: usize>(
    weights: &ModelWeights<P, W>,
    log: &[EntryValue<P, W>],
    token: u32,
) -> TokenId
where
    Floating<P, W>: FixedExponential,
{
    let (_, scores) = natively(weights, log, TokenId::new(token));
    native::<Choose<P, W>>((&scores,))
}

/// The arguments of `model_bitnet_float32_step`.
type Steps<const P: usize, const W: usize> =
    (Specified<ModelParts<P, W>>, Specified<List<BitNetEntry<P, W>>>, Specified<Token>);

/// The checked model at its first position, with the first token and the
/// last, and at its third, after two tokens.
pub(in super::super) fn steps<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<Steps<P, W>>
where
    Floating<P, W>: FixedExponential,
{
    let store = library.store_mut();
    let weights = checked_model::<P, W>(Reach::BEST);
    let logs = logs(&weights, &[3, 1]);
    let weights = Specified::value(weights, store);
    let mut supply = Vec::new();
    for (log, tokens) in [(&logs[0], &[0, 4][..]), (&logs[2], &[2][..])] {
        let log = Specified::value(log.clone(), store);
        for &token in tokens {
            let token = Specified::value(TokenId::new(token), store);
            supply.push((weights.clone(), log.clone(), token));
        }
    }
    Ok(supply)
}

/// The arguments of `model_bitnet_float32_window`, every one supplied: a
/// sampled prompt would name tokens past the model's vocabulary, and a
/// long one would take more steps than a check has fuel for.
type Windows<const P: usize, const W: usize> = (
    Specified<ModelParts<P, W>>,
    Specified<Binary>,
    Specified<Optional<Token>>,
    Specified<Pair<Binary, Binary>>,
    Specified<List<Token>>,
);

/// The size of the window in the checks: four positions, two kept when it
/// rolls.
const SIZE: (u64, u64) = (4, 2);

/// The size of the window in the checks as numbers.
pub(super) fn size() -> (Natural, Natural) {
    (Natural::from(SIZE.0), Natural::from(SIZE.1))
}

/// The checked model after a prompt of one token: one token and no end,
/// and two that end at the token it chooses first.
pub(in super::super) fn windows<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<Windows<P, W>>
where
    Floating<P, W>: FixedExponential,
{
    let store = library.store_mut();
    let weights = checked_model::<P, W>(Reach::BEST);
    let end = chosen(&weights, &[], 1);
    let weights = Specified::value(weights, store);
    let size = Specified::value(size(), store);
    let prompt = Specified::value(vec![TokenId::new(1)], store);
    Ok([(1_u64, None), (2, Some(end))]
        .map(|(count, end)| {
            (
                weights.clone(),
                Specified::value(Natural::from(count), store),
                Specified::value(end, store),
                size.clone(),
                prompt.clone(),
            )
        })
        .into())
}

/// The temperature of the sampler's table in the checks and the tests:
/// the small model's scores are close, and it spreads the draws among
/// them.
pub(super) const TEMPERATURE: f64 = 0.5;

/// The options of the sampler's table at `temperature`.
pub(super) fn table_options(temperature: f64) -> TableOptions {
    TableOptions { temperature, ..TableOptions::DEFAULT }
}

/// The sampler's table at `temperature`.
pub(super) fn table(temperature: f64) -> SamplingTable {
    SamplingTable::exponential(table_options(temperature), LengthLimit::DEFAULT)
        .expect("a table of the default size")
}

/// The reach of the table at `temperature`.
pub(super) fn reach_of(temperature: f64) -> Reach {
    Reach::of(&table(temperature), table_options(temperature).logits)
}

/// The arguments of `model_bitnet_float32_drawn`, every one supplied, as
/// the window's are.
type Drawn<const P: usize, const W: usize> = (
    Specified<ModelParts<P, W>>,
    Specified<SamplingTerm>,
    Specified<Binary>,
    Specified<Binary>,
    Specified<Optional<Token>>,
    Specified<Pair<Binary, Binary>>,
    Specified<List<Token>>,
);

/// The checked model, its candidates covering the sampler's table, after
/// a prompt of one token: `count` tokens drawn from one seed. A check
/// draws two in binary32 and one in binary64, whose step takes about
/// three times binary32's work.
pub(in super::super) fn draws<const P: usize, const W: usize>(
    count: u64,
) -> impl FnOnce(&mut Library) -> Supply<Drawn<P, W>>
where
    Floating<P, W>: FixedExponential,
{
    move |library| {
        let store = library.store_mut();
        let table =
            table(TEMPERATURE).term(store, DEFAULT_NODE_LIMIT).expect("a table within the limit");
        let weights = checked_model::<P, W>(reach_of(TEMPERATURE));
        Ok(vec![(
            Specified::value(weights, store),
            table,
            Specified::value(Natural::from(2_026_u64), store),
            Specified::value(Natural::from(count), store),
            Specified::value(None, store),
            Specified::value(size(), store),
            Specified::value(vec![TokenId::new(1)], store),
        )])
    }
}

/// A show of tokens on bytes.
type Show = Specified<ShowType<List<Byte>>>;

/// The show that appends a token as its byte, which every token of the
/// checked model is, and forces every byte.
fn show(library: &mut Library) -> Show {
    let source = "pair (λshown token. append shown (cons token nil)) (force_list force_binary)";
    let term = library.parse(source).expect("a show");
    let meaning = binary(|shown: Vec<u8>, token: TokenId| {
        let byte = u8::try_from(token.get()).ok()?;
        Some([shown, vec![byte]].concat())
    });
    Specified::new(Typed::assume(term), (meaning, ()))
}

/// What the shown loops show on at first: a prompt's bytes.
const SHOWN: &[u8] = b"Hi";

/// The arguments of `model_bitnet_float32_shown`, every one supplied, as
/// the window's are.
type Shown<const P: usize, const W: usize> = (
    Specified<ModelParts<P, W>>,
    Show,
    Specified<List<Byte>>,
    Specified<Binary>,
    Specified<Optional<Token>>,
    Specified<Pair<Binary, Binary>>,
    Specified<List<Token>>,
);

/// The runs of [`windows`], shown from [`SHOWN`] on.
pub(in super::super) fn shows<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<Shown<P, W>>
where
    Floating<P, W>: FixedExponential,
{
    let show = show(library);
    let windows = windows::<P, W>(library)?;
    let shown = Specified::value(SHOWN.to_vec(), library.store_mut());
    Ok(windows
        .into_iter()
        .map(|(weights, count, end, size, prompt)| {
            (weights, show.clone(), shown.clone(), count, end, size, prompt)
        })
        .collect())
}

/// The arguments of `model_bitnet_float32_drawn_shown`, every one
/// supplied, as the window's are.
type DrawnShown<const P: usize, const W: usize> = (
    Specified<ModelParts<P, W>>,
    Specified<SamplingTerm>,
    Show,
    Specified<Pair<Binary, List<Byte>>>,
    Specified<Binary>,
    Specified<Optional<Token>>,
    Specified<Pair<Binary, Binary>>,
    Specified<List<Token>>,
);

/// The runs of [`draws`] of `count` tokens, shown from [`SHOWN`] on.
pub(in super::super) fn drawn_shows<const P: usize, const W: usize>(
    count: u64,
) -> impl FnOnce(&mut Library) -> Supply<DrawnShown<P, W>>
where
    Floating<P, W>: FixedExponential,
{
    move |library| {
        let show = show(library);
        let draws = draws::<P, W>(count)(library)?;
        let store = library.store_mut();
        Ok(draws
            .into_iter()
            .filter_map(|(weights, table, seed, count, end, size, prompt)| {
                let from =
                    Specified::value((seed.reference().ok()?.clone(), SHOWN.to_vec()), store);
                Some((weights, table, show.clone(), from, count, end, size, prompt))
            })
            .collect())
    }
}

/// The arguments of `model_bitnet_draw`.
type Draws<const P: usize, const W: usize> =
    (Specified<SamplingTerm>, Specified<Scored<P, W>>, Specified<Binary>);

/// Candidates with logits close enough for the table to draw any, one far
/// below the rest, and one candidate alone, each from two states.
pub(in super::super) fn drawn_scores<const P: usize, const W: usize>(
    library: &mut Library,
) -> Supply<Draws<P, W>> {
    let store = library.store_mut();
    let table = table(1.0).term(store, DEFAULT_NODE_LIMIT).expect("a table within the limit");
    let cases: [(&[u32], &[i64]); 3] =
        [(&[0, 2, 7], &[100, 40, 120]), (&[1, 4], &[-5_000, 300]), (&[3], &[0])];
    let mut supply = Vec::new();
    for (tokens, logits) in cases {
        let scores: Vec<Floating<P, W>> = logits
            .iter()
            .map(|&logit| Floating::<53, 11>::from_f64(logit as f64 / 256.0).convert())
            .collect();
        let logits = logits.iter().map(|&logit| Integer::from(logit)).collect();
        let tokens = tokens.iter().copied().map(TokenId::new).collect();
        let scores = Specified::value((tokens, (scores, logits)), store);
        for state in [7_u64, 2_026] {
            supply.push((
                table.clone(),
                scores.clone(),
                Specified::value(Natural::from(state), store),
            ));
        }
    }
    Ok(supply)
}
