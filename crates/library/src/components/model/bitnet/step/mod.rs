//! A whole step of the model as one component, its cache a log of what
//! every position added, and the model's loop in a rolling window.
//!
//! [`BitNetForward`](super::BitNetForward) keeps its cache natively and
//! applies the components of a position one by one. [`Step`] is the same
//! position as a single component, `model_bitnet_float64_step model log
//! token` (or `float32`), whose term composes the components' terms and
//! whose cache is a term too: the log of the positions before, an entry a
//! position, the key and the value of every key-value head of every layer,
//! the earliest first. The step gives the entry of its own position and the
//! [`Scores`] of the stream it leaves: the candidates of the classifier's
//! first pass, their scores in floating point and their logits, those
//! [`Within`] the classifier's reach. A loop adds one entry a step to the
//! log, a [`Kept`] list, and a journal of a staged run holds what a step
//! adds and never the whole cache. Its native definition applies the
//! components through its evaluator on the log it is passed, as
//! `BitNetForward` does, so that a staged run can compute the step
//! natively, reduce it as its term, or descend into it.
//!
//! With [`BitNetGeneration`] the model is a [`WindowedGeneration`] and a
//! [`SampledGeneration`] of [`generate`], whose loops choose the first
//! greatest score, a [`Choose`]: the token `BitNetForward` finds; or draw
//! from the candidates' logits with the library's sampler, a [`Draw`],
//! by a [`DrawTable`] the model's candidates cover, so that the draw is
//! the one over every token's logits. As a [`ShownGeneration`] and a
//! [`ShownSampledGeneration`] its loops show every token they put out on
//! a sink as they go, a display's page for one.
//!
//! [`Kept`]: crate::evaluation::Kept

mod checks;
mod model;
#[cfg(test)]
mod tests;

use std::rc::Rc;

use super::components::{
    Choose, Draw, DrawTable, Embed, Lookup, Scored, ScoredValue, Scores, Within, attention_part,
    drawn_from, feed_forward_part, named, newest,
};
use super::forward::HeadCache;
use super::model::ModelWeights;
use crate::TokenId;
use crate::components::control::generate::{
    self, SampledGeneration, ShowType, ShownGeneration, ShownRest, ShownSampledGeneration,
    WindowedGeneration,
};
use crate::components::float::components::Normalise;
use crate::components::model::llama::components::SamplingTerm;
use crate::evaluation::{Built, Component, Constant, Evaluator, Log, Native, Passed, native};
use crate::number::{FixedExponential, Floating, Natural};
use crate::reference::ReferenceOverflow;
use crate::typed::number::Binary;
use crate::typed::{Float, Function, List, NativeFunction, Pair, TermType, Token};

pub(super) use self::checks::{
    checked_model_with, drawn_scores, drawn_shows, draws, shows, steps, windows,
};
pub use self::model::ModelParts;

/// What a step adds at one key-value head of one layer: the key, turned
/// by its position's turns, and the value, rows of the head's width.
pub type HeadEntry<const P: usize, const W: usize> = Pair<List<Float<P, W>>, List<Float<P, W>>>;

/// What a step adds to the model's log at its position: for every layer,
/// the key and the value of every key-value head.
pub type BitNetEntry<const P: usize, const W: usize> = List<List<HeadEntry<P, W>>>;

/// The value of a [`BitNetEntry`].
pub type EntryValue<const P: usize, const W: usize> = <BitNetEntry<P, W> as TermType>::Value;

/// `model_bitnet_float64_step model log token`, or
/// `model_bitnet_float32_step`: the entry of `token` at the position after
/// those `log` holds, the key and the value of every key-value head of
/// every layer, and the [`Scores`] of the stream it leaves, as
/// [`BitNetForward::step`](super::BitNetForward::step) computes them with
/// the cache the log holds, those [`Within`] the classifier's reach.
///
/// The native definition applies the components through its evaluator as
/// `BitNetForward` does: the token's row of the embedding, a
/// [`Lookup`], widened, an [`Embed`]; every layer's attention part and
/// feed-forward part, through their children, every list of keys and of
/// values [`Kept`](crate::evaluation::Kept) under the name
/// `BitNetForward` gives it (`layer 3 head 1 keys`), made of the log's
/// entries and the position's; the stream normalised, a [`Normalise`];
/// its [`Scores`]; and those [`Within`] the reach. After a window rolls,
/// the lists begin again under those names, which a journal follows.
///
/// # Panics
///
/// The native definition panics if the position is past the context,
/// whose turns the term holds and past which the term does not end, if
/// the token is past the vocabulary, or if an entry of the log lacks a
/// key and a value for a key-value head of a layer.
pub struct Step<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Step<P, W>
where
    Floating<P, W>: FixedExponential,
{
    const NAME: &'static str =
        named::<P, W>("model_bitnet_float32_step", "model_bitnet_float64_step");
    type Arguments = (Constant<ModelParts<P, W>>, Log<BitNetEntry<P, W>>, Token);
    type Result = Pair<BitNetEntry<P, W>, Scored<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (model, log, token): Passed<'_, Self>,
    ) -> Result<(EntryValue<P, W>, ScoredValue<P, W>), E::Error> {
        stepped(evaluator, model.value(), log.entries(), *token)
    }
}

/// The step of `weights` after the positions of `log` with `token`,
/// through `evaluator`.
fn stepped<E: Evaluator, const P: usize, const W: usize>(
    evaluator: &mut E,
    weights: &ModelWeights<P, W>,
    log: &[EntryValue<P, W>],
    token: TokenId,
) -> Result<(EntryValue<P, W>, ScoredValue<P, W>), E::Error>
where
    Floating<P, W>: FixedExponential,
{
    let shape = weights.shape();
    let (context, vocabulary) = (shape.context(), shape.vocabulary());
    let at = log.len();
    assert!(at < context, "a position inside the context of {context}");
    assert!(token.index() < vocabulary, "a token of the vocabulary of {vocabulary}");
    let (layers, key_value_heads) = (shape.layers(), shape.key_value_heads());
    assert!(
        log.iter().all(|entry| {
            entry.len() == layers && entry.iter().all(|heads| heads.len() == key_value_heads)
        }),
        "a key and a value for every key-value head of every layer"
    );
    let classifier = weights.classifier();
    let token = token.index() as u64;
    let row = evaluator.apply::<Lookup>((&classifier.embedding, &token))?;
    let mut stream = evaluator.apply::<Embed<P, W>>((&(), &row))?;
    let (turns, constants) = (weights.rotary_row(at), weights.constants());
    let (epsilon, floor) = (&constants.epsilon, &constants.floor);
    let mut entry = Vec::with_capacity(layers);
    for (index, layer) in weights.layers().iter().enumerate() {
        let mut cache: Vec<HeadCache<P, W>> = (0..key_value_heads)
            .map(|head| {
                let keys = log.iter().map(|entry| entry[index][head].0.clone()).collect();
                let values = log.iter().map(|entry| entry[index][head].1.clone()).collect();
                HeadCache::with_entries(index, head, keys, values)
            })
            .collect();
        stream =
            attention_part(evaluator, constants, &layer.attention, turns, &mut cache, &stream)?;
        stream = feed_forward_part(evaluator, epsilon, floor, &layer.feed_forward, &stream)?;
        let (keys, values) = newest(&cache);
        entry.push(keys.into_iter().zip(values).collect());
    }
    let normalised =
        evaluator.apply::<Normalise<P, W>>((&(), epsilon, weights.final_gains(), &stream))?;
    let scores = evaluator.apply::<Scores<P, W>>((
        &(),
        &classifier.factor,
        &classifier.first_pass,
        &classifier.bounds,
        &classifier.embedding,
        &classifier.logit_factor,
        &normalised,
    ))?;
    let entries = Natural::from(classifier.reach.entries);
    let scores = evaluator.apply::<Within<P, W>>((&entries, &scores))?;
    Ok((entry, scores))
}

/// The model in the format of precision `P` and exponent width `W` as the
/// loops of [`generate`] in a rolling window run it: the weights held, the
/// [`Step`], and the [`Choose`] of the first greatest score or the
/// [`Draw`] of the library's sampler with its [`DrawTable`] held;
/// `model_bitnet_float64_window` and `model_bitnet_float64_drawn` (or
/// `float32`) are its loops, and `model_bitnet_float64_shown` and
/// `model_bitnet_float64_drawn_shown` the same loops showing their text.
pub struct BitNetGeneration<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> WindowedGeneration for BitNetGeneration<P, W>
where
    Floating<P, W>: FixedExponential,
{
    const WINDOWED: &'static str =
        named::<P, W>("model_bitnet_float32_window", "model_bitnet_float64_window");
    type Constants = Constant<ModelParts<P, W>>;
    type Entry = BitNetEntry<P, W>;
    type Scores = Scored<P, W>;
    type Step = Step<P, W>;
    type Choice = Choose<P, W>;
}

impl<const P: usize, const W: usize> SampledGeneration for BitNetGeneration<P, W>
where
    Floating<P, W>: FixedExponential,
{
    const DRAWN: &'static str =
        named::<P, W>("model_bitnet_float32_drawn", "model_bitnet_float64_drawn");
    type Table = Built<DrawTable, SamplingTerm>;
    type Draw = Draw<P, W>;
}

impl<const P: usize, const W: usize> ShownGeneration for BitNetGeneration<P, W>
where
    Floating<P, W>: FixedExponential,
{
    const SHOWN: &'static str =
        named::<P, W>("model_bitnet_float32_shown", "model_bitnet_float64_shown");
}

impl<const P: usize, const W: usize> ShownSampledGeneration for BitNetGeneration<P, W>
where
    Floating<P, W>: FixedExponential,
{
    const SHOWN_DRAWN: &'static str =
        named::<P, W>("model_bitnet_float32_drawn_shown", "model_bitnet_float64_drawn_shown");
}

/// The meaning of `model_bitnet_float64_step model log token`: the step
/// natively.
pub(super) fn natively<const P: usize, const W: usize>(
    weights: &ModelWeights<P, W>,
    log: &[EntryValue<P, W>],
    token: TokenId,
) -> (EntryValue<P, W>, ScoredValue<P, W>)
where
    Floating<P, W>: FixedExponential,
{
    match stepped(&mut Native, weights, log, token) {
        Ok(stepped) => stepped,
        Err(never) => match never {},
    }
}

/// The step of a model as a native function of the log and the token.
type NativeStep<const P: usize, const W: usize> =
    NativeFunction<List<BitNetEntry<P, W>>, Function<Token, Pair<BitNetEntry<P, W>, Scored<P, W>>>>;

/// The step of `weights` as a native function, for the meanings of the
/// loops.
fn native_step<const P: usize, const W: usize>(weights: Rc<ModelWeights<P, W>>) -> NativeStep<P, W>
where
    Floating<P, W>: FixedExponential,
{
    Rc::new(move |log: Vec<EntryValue<P, W>>| {
        let weights = Rc::clone(&weights);
        let after: NativeFunction<Token, Pair<BitNetEntry<P, W>, Scored<P, W>>> =
            Rc::new(move |token: TokenId| Ok(natively(&weights, &log, token)));
        Ok(after)
    })
}

/// The meaning of `model_bitnet_float64_window model count end size
/// prompt`.
pub(super) fn windowed<const P: usize, const W: usize>(
    weights: ModelWeights<P, W>,
    count: Natural,
    end: Option<TokenId>,
    size: (Natural, Natural),
    prompt: Vec<TokenId>,
) -> Result<Vec<TokenId>, ReferenceOverflow>
where
    Floating<P, W>: FixedExponential,
{
    let step = native_step(Rc::new(weights));
    generate::generated_window::<BitNetEntry<P, W>, Scored<P, W>>(
        (),
        step,
        native_choose(),
        count,
        end,
        size,
        prompt,
    )
}

/// The choice of the first greatest score as a native function.
fn native_choose<const P: usize, const W: usize>() -> NativeFunction<Scored<P, W>, Token> {
    Rc::new(|scores: ScoredValue<P, W>| Ok(native::<Choose<P, W>>((&scores,))))
}

/// The value of a [`SamplingTerm`]: its length and its trie.
type SamplingValue = <SamplingTerm as TermType>::Value;

/// The meaning of `model_bitnet_float64_drawn model table seed count end
/// size prompt`.
///
/// # Panics
///
/// Panics if a draw gives an index past the candidates, which a draw
/// among their logits never does.
pub(super) fn drawn<const P: usize, const W: usize>(
    weights: ModelWeights<P, W>,
    table: SamplingValue,
    seed: Natural,
    count: Natural,
    end: Option<TokenId>,
    size: (Natural, Natural),
    prompt: Vec<TokenId>,
) -> Result<Vec<TokenId>, ReferenceOverflow>
where
    Floating<P, W>: FixedExponential,
{
    let step = native_step(Rc::new(weights));
    generate::drawn_window::<BitNetEntry<P, W>, Scored<P, W>>(
        (),
        step,
        native_draw(table),
        seed,
        count,
        end,
        size,
        prompt,
    )
}

/// A draw from a step's scores as a native function.
type NativeDraw<const P: usize, const W: usize> =
    NativeFunction<Scored<P, W>, Function<Binary, Pair<Token, Binary>>>;

/// The draw of `model_bitnet_draw table` as a native function.
///
/// # Panics
///
/// The function panics if a draw gives an index past the candidates,
/// which a draw among their logits never does.
fn native_draw<const P: usize, const W: usize>(table: SamplingValue) -> NativeDraw<P, W> {
    Rc::new(move |scores: ScoredValue<P, W>| {
        let table = table.clone();
        let from: NativeFunction<Binary, Pair<Token, Binary>> =
            Rc::new(move |generator: Natural| {
                let (token, after) = drawn_from(&table, &scores, generator)?;
                let token = u32::try_from(&token).expect("a candidate is a token");
                Ok((TokenId::new(token), after))
            });
        Ok(from)
    })
}

/// The meaning of `model_bitnet_float64_shown model show shown count end
/// size prompt`, or `float32`.
pub(super) fn shown<const P: usize, const W: usize, S: TermType>(
    weights: ModelWeights<P, W>,
    show: <ShowType<S> as TermType>::Value,
    shown: S::Value,
    count: Natural,
    end: Option<TokenId>,
    size: (Natural, Natural),
    prompt: Vec<TokenId>,
) -> Result<(Vec<TokenId>, S::Value), ReferenceOverflow>
where
    Floating<P, W>: FixedExponential,
{
    let step = native_step(Rc::new(weights));
    let rest = generate::shown_window::<BitNetEntry<P, W>, Scored<P, W>, S>(
        (),
        step,
        native_choose(),
        show,
        shown,
    );
    rest(count)?(end)?(size)?(prompt)
}

/// The meaning of `model_bitnet_float64_drawn_shown model table show
/// from`, or `float32`, which takes the count, the end, the size and the
/// prompt.
pub(super) fn drawn_shown<const P: usize, const W: usize, S: TermType>(
    weights: ModelWeights<P, W>,
    table: SamplingValue,
    show: <ShowType<S> as TermType>::Value,
    from: (Natural, S::Value),
) -> <ShownRest<S> as TermType>::Value
where
    Floating<P, W>: FixedExponential,
{
    let step = native_step(Rc::new(weights));
    generate::drawn_shown_window::<BitNetEntry<P, W>, Scored<P, W>, S>(
        (),
        step,
        native_draw(table),
        show,
        from,
    )
}
