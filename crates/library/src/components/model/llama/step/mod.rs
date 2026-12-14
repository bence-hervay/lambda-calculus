//! A whole step of the model as one component, its cache a log of what
//! every position added, and the model's loops in a rolling window; and
//! the model made a program that reads its prompt and writes its
//! continuation as bytes, in the convention of binary lambda calculus.
//!
//! [`ModelForward`](super::ModelForward) keeps its cache natively and
//! applies the components of a position one by one. [`Step`] is the same
//! position as a single component, `model_llama_step model log token`,
//! whose term composes the components' terms and whose cache is a term
//! too: the log of the positions before, an entry a position, the key
//! and the value of every key-value head of every block, the earliest
//! first. The step gives the entry of its own position and the scores, so
//! that a loop adds one entry a step to the log, a [`Kept`] list, and a
//! journal of a staged run holds what a step adds and never the whole
//! cache. Its native definition applies the components through its
//! evaluator on the log it is passed, so that a staged run can compute
//! the step natively, reduce it as its term, or descend into it. With
//! [`LlamaGeneration`] the model is a [`WindowedGeneration`] and a
//! [`SampledGeneration`] of [`generate`], whose loops choose the first
//! greatest score or draw from the scores with the library's sampler; and
//! [`program`] makes the first a closed term.

mod checks;
mod program;
#[cfg(test)]
mod tests;

use std::rc::Rc;

use lambda_term::{TermId, TermStore};

use super::components::{
    Append, Apply, Attend, Choose, Embed, Gated, Normalise, Residual, Rotate, Sample, SamplingTerm,
    Slice,
};
use super::types::{EmbeddingRows, FractionNumeral, Gates, PlacesNumeral, Powers, RescaledRows};
use super::weights::{HeldLayer, ModelWeights};
use crate::TokenId;
use crate::components::control::generate::{
    self, SampledGeneration, ShownGeneration, ShownRest, ShownSampledGeneration, WindowedGeneration,
};
use crate::components::control::sample::{self, SamplingTable};
use crate::encoding::Encoding;
use crate::encoding::list::write_list_of_terms;
use crate::encoding::scott::Constructors;
use crate::evaluation::{
    Built, Component, Evaluator, Held, HeldName, HeldTerm, Kept, Log, Native, Passed, SharedValue,
    TermCell, native,
};
use crate::number::{Integer, Natural};
use crate::reference::ReferenceOverflow;
use crate::typed::number::Binary;
use crate::typed::{
    Church, Function, List, NativeFunction, Pair, Signature, Signed, TermType, Token, Typed,
};

pub(super) use self::checks::{drawn_shows, draws, shows, steps, windows};
pub use self::program::{ProgramError, ProgramOptions, program, shown_program};

/// The weights of a model as one term, a record of sixteen fields:
/// `λk. k embedding layers classifier e n p t angles d powers f o gates h
/// heads width`, as `model_llama_step` takes it apart. Its value is the
/// weights; it is built once, by [`LlamaModel::hold`], and never read
/// back.
pub struct LlamaModel(());

impl TermType for LlamaModel {
    type Value = Rc<ModelWeights>;

    fn signature() -> Signature {
        Signature::named("LlamaModel")
    }
}

/// The weights held under a name, with their term built once.
pub type HeldModel = HeldTerm<Rc<ModelWeights>, LlamaModel>;

/// What a step adds at one key-value head of one block: the key, turned
/// by its position's angles, and the value, rows of the head's width.
pub type HeadEntry = Pair<List<Signed>, List<Signed>>;

/// What a step adds to the model's log at its position: for every block,
/// the key and the value of every key-value head.
pub type LlamaEntry = List<List<HeadEntry>>;

/// The value of a [`LlamaEntry`].
pub type EntryValue = <LlamaEntry as TermType>::Value;

/// The record of the weights: one constructor of sixteen fields.
const MODEL: Constructors<'static> = Constructors::new(&[16]);

/// The record of a block: one constructor of seven fields.
const BLOCK: Constructors<'static> = Constructors::new(&[7]);

impl LlamaModel {
    /// The term of `weights`, in `store`: every matrix as
    /// [`Apply`] takes it, the angles of every position of the context,
    /// and the widths as the components take them.
    pub fn term(weights: &ModelWeights, store: &mut TermStore) -> Typed<Self> {
        let (shape, widths) = (weights.shape(), weights.widths());
        let matrix = |held: &Held<_>, store: &mut TermStore| {
            RescaledRows::encode(held.value(), store).term()
        };
        let blocks: Vec<TermId> = weights
            .layers()
            .iter()
            .map(|layer| {
                let HeldLayer { query, key, value, output, gate, up, down } = layer;
                let fields =
                    [query, key, value, output, gate, up, down].map(|held| matrix(held, store));
                BLOCK.construct(0, &fields, store)
            })
            .collect();
        let angles: Vec<TermId> = (0..shape.context())
            .map(|position| {
                <List<Pair<Signed, Signed>>>::encode(weights.rotary_row(position).value(), store)
                    .term()
            })
            .collect();
        let width = shape.head_width() as u64;
        let heads: Vec<(u64, Vec<u64>)> = (0..shape.key_value_heads())
            .map(|head| {
                let queries = head * shape.group()..(head + 1) * shape.group();
                (head as u64 * width, queries.map(|query| query as u64 * width).collect())
            })
            .collect();
        let fields = [
            EmbeddingRows::encode(weights.embedding_table().value(), store).term(),
            write_list_of_terms(&blocks, store),
            matrix(weights.classifier(), store),
            Binary::encode(weights.epsilon(), store).term(),
            FractionNumeral::encode(&widths.norm_reciprocal, store).term(),
            PlacesNumeral::encode(&widths.normalisation_places(), store).term(),
            FractionNumeral::encode(&widths.rotary, store).term(),
            write_list_of_terms(&angles, store),
            PlacesNumeral::encode(&widths.exponent_places(), store).term(),
            Powers::encode(weights.powers().value(), store).term(),
            FractionNumeral::encode(&widths.attention_reciprocal_fraction(), store).term(),
            PlacesNumeral::encode(&widths.attended_places(), store).term(),
            Gates::encode(weights.gates().value(), store).term(),
            PlacesNumeral::encode(&widths.hidden_places(), store).term(),
            <List<Pair<Church, List<Church>>>>::encode(&heads, store).term(),
            Church::encode(&width, store).term(),
        ];
        Typed::assume(MODEL.construct(0, &fields, store))
    }

    /// `weights` held as `name`, their term built in `store`: the store of
    /// the staged run that passes them to [`Step`].
    pub fn hold(name: HeldName, weights: Rc<ModelWeights>, store: &mut TermStore) -> HeldModel {
        let term = Self::term(&weights, store);
        HeldTerm::new(Held::new(name, weights), term, store)
    }
}

/// `model_llama_step model log token`: the entry of `token` at the
/// position after those `log` holds, the key and the value of every
/// key-value head of every block, and the scores of every token for the
/// position after, as [`ModelForward::step`](super::ModelForward::step)
/// computes them with the cache the log holds.
///
/// The native definition applies the components through its evaluator as
/// [`ModelForward`](super::ModelForward) does, every list of keys and of
/// values [`Kept`] under the name `ModelForward` gives it (`layer 3 head 1
/// keys`), made of the log's entries and the position's. After a window
/// rolls, the lists begin again under those names, which a journal
/// follows.
///
/// # Panics
///
/// The native definition panics if the position is past the context, whose
/// angles the term holds and past which the term does not end, or if an
/// entry of the log lacks a key and a value for a key-value head of a
/// block.
pub struct Step;

impl Component for Step {
    const NAME: &'static str = "model_llama_step";
    type Arguments = (Built<Rc<ModelWeights>, LlamaModel>, Log<LlamaEntry>, Token);
    type Result = Pair<LlamaEntry, List<Signed>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (model, log, token): Passed<'_, Self>,
    ) -> Result<(EntryValue, Vec<Integer>), E::Error> {
        stepped(evaluator, model.value(), log.entries(), *token)
    }
}

/// The step of `weights` after the positions of `log` with `token`,
/// through `evaluator`.
pub(super) fn stepped<E: Evaluator>(
    evaluator: &mut E,
    weights: &ModelWeights,
    log: &[EntryValue],
    token: TokenId,
) -> Result<(EntryValue, Vec<Integer>), E::Error> {
    let (shape, widths) = (weights.shape(), weights.widths());
    let context = shape.context();
    let at = log.len();
    assert!(at < context, "a position inside the context of {context}");
    let (layers, key_value_heads) = (shape.layers(), shape.key_value_heads());
    assert!(
        log.iter().all(|entry| {
            entry.len() == layers && entry.iter().all(|heads| heads.len() == key_value_heads)
        }),
        "a key and a value for every key-value head of every block"
    );
    let head_width = shape.head_width();
    let angles = weights.rotary_row(at);
    let (epsilon, rotary) = (weights.epsilon(), &widths.rotary);
    let (normalisation, norm_reciprocal) = (widths.normalisation_places(), widths.norm_reciprocal);
    let (exponent, attended) = (widths.exponent_places(), widths.attended_places());
    let attention_reciprocal = widths.attention_reciprocal_fraction();
    let hidden_places = widths.hidden_places();
    let token = token.index() as u64;
    let mut stream = evaluator.apply::<Embed>((weights.embedding_table(), &token))?;
    let width = head_width as u64;
    let start = |head: usize| (head * head_width) as u64;
    let mut entry = Vec::with_capacity(layers);
    for (index, layer) in weights.layers().iter().enumerate() {
        let normalised =
            evaluator.apply::<Normalise>((epsilon, &norm_reciprocal, &normalisation, &stream))?;
        let query = evaluator.apply::<Apply>((&layer.query, &normalised))?;
        let query = evaluator.apply::<Rotate>((rotary, angles, &query))?;
        let key = evaluator.apply::<Apply>((&layer.key, &normalised))?;
        let key = evaluator.apply::<Rotate>((rotary, angles, &key))?;
        let value = evaluator.apply::<Apply>((&layer.value, &normalised))?;
        let (key_cell, value_cell, query_cell) =
            (TermCell::new(), TermCell::new(), TermCell::new());
        let key = SharedValue::new(&key, &key_cell);
        let value = SharedValue::new(&value, &value_cell);
        let query = SharedValue::new(&query, &query_cell);
        let mut heads = Vec::with_capacity(key_value_heads);
        let mut added = Vec::with_capacity(key_value_heads);
        for head in 0..key_value_heads {
            let named = |what: &str| HeldName::new(format!("layer {index} head {head} {what}"));
            let keys = log.iter().map(|entry| entry[index][head].0.clone()).collect();
            let values = log.iter().map(|entry| entry[index][head].1.clone()).collect();
            let mut keys = Kept::with_entries(named("keys"), keys);
            let mut values = Kept::with_entries(named("values"), values);
            let head_key = evaluator.apply::<Slice>((&start(head), &width, key))?;
            let head_value = evaluator.apply::<Slice>((&start(head), &width, value))?;
            keys.push(head_key.clone());
            values.push(head_value.clone());
            heads.push((keys, values));
            added.push((head_key, head_value));
        }
        let mut received = Vec::with_capacity(shape.heads());
        for index in 0..shape.heads() {
            let query = evaluator.apply::<Slice>((&start(index), &width, query))?;
            let (keys, values) = &heads[index / shape.group()];
            received.push(evaluator.apply::<Attend>((
                &exponent,
                weights.powers(),
                &attention_reciprocal,
                &attended,
                &query,
                keys,
                values,
            ))?);
        }
        // Joined from the last head back, so that every append walks one
        // head.
        let mut joined = received.pop().unwrap_or_else(|| unreachable!("a model has heads"));
        while let Some(head) = received.pop() {
            joined = evaluator.apply::<Append>((&head, &joined))?;
        }
        let output = evaluator.apply::<Apply>((&layer.output, &joined))?;
        stream = evaluator.apply::<Residual>((&stream, &output))?;
        let normalised =
            evaluator.apply::<Normalise>((epsilon, &norm_reciprocal, &normalisation, &stream))?;
        let gate = evaluator.apply::<Apply>((&layer.gate, &normalised))?;
        let up = evaluator.apply::<Apply>((&layer.up, &normalised))?;
        let hidden = evaluator.apply::<Gated>((weights.gates(), &hidden_places, &gate, &up))?;
        let down = evaluator.apply::<Apply>((&layer.down, &hidden))?;
        stream = evaluator.apply::<Residual>((&stream, &down))?;
        entry.push(added);
    }
    let normalised =
        evaluator.apply::<Normalise>((epsilon, &norm_reciprocal, &normalisation, &stream))?;
    let scores = evaluator.apply::<Apply>((weights.classifier(), &normalised))?;
    Ok((entry, scores))
}

/// The model as the loops of [`generate`] in a rolling window run it: the
/// weights held, the [`Step`], and the [`Choose`] of the first greatest
/// score or the [`Sample`] of the library's sampler with its table held;
/// `model_llama_window` and `model_llama_drawn` are its loops, and
/// `model_llama_shown` and `model_llama_drawn_shown` the same loops
/// showing their text.
pub struct LlamaGeneration;

impl ShownGeneration for LlamaGeneration {
    const SHOWN: &'static str = "model_llama_shown";
}

impl ShownSampledGeneration for LlamaGeneration {
    const SHOWN_DRAWN: &'static str = "model_llama_drawn_shown";
}

impl WindowedGeneration for LlamaGeneration {
    const WINDOWED: &'static str = "model_llama_window";
    type Constants = Built<Rc<ModelWeights>, LlamaModel>;
    type Entry = LlamaEntry;
    type Scores = List<Signed>;
    type Step = Step;
    type Choice = Choose;
}

impl SampledGeneration for LlamaGeneration {
    const DRAWN: &'static str = "model_llama_drawn";
    type Table = Built<SamplingTable, SamplingTerm>;
    type Draw = Sample;
}

/// The meaning of `model_llama_step model log token`: the step natively.
pub(super) fn natively(
    weights: &ModelWeights,
    log: &[EntryValue],
    token: TokenId,
) -> (EntryValue, Vec<Integer>) {
    match stepped(&mut Native, weights, log, token) {
        Ok(stepped) => stepped,
        Err(never) => match never {},
    }
}

/// The step of a model as a native function of the log and the token.
type NativeStep = NativeFunction<List<LlamaEntry>, Function<Token, Pair<LlamaEntry, List<Signed>>>>;

/// The step of `weights` as a native function, for the meanings of the
/// loops.
fn native_step(weights: Rc<ModelWeights>) -> NativeStep {
    Rc::new(move |log: Vec<EntryValue>| {
        let weights = Rc::clone(&weights);
        let after: NativeFunction<Token, Pair<LlamaEntry, List<Signed>>> =
            Rc::new(move |token: TokenId| Ok(natively(&weights, &log, token)));
        Ok(after)
    })
}

/// The meaning of `model_llama_window model count end size prompt`.
pub(super) fn windowed(
    weights: Rc<ModelWeights>,
    count: Natural,
    end: Option<TokenId>,
    size: (Natural, Natural),
    prompt: Vec<TokenId>,
) -> Result<Vec<TokenId>, ReferenceOverflow> {
    let choose: NativeFunction<List<Signed>, Token> =
        Rc::new(|scores: Vec<Integer>| Ok(native::<Choose>((&scores,))));
    let step = native_step(weights);
    generate::generated_window::<LlamaEntry, List<Signed>>(
        (),
        step,
        choose,
        count,
        end,
        size,
        prompt,
    )
}

/// The value of a [`SamplingTerm`]: its length and its trie.
type SamplingValue = <SamplingTerm as TermType>::Value;

/// The meaning of `model_llama_drawn model table seed count end size
/// prompt`.
///
/// # Panics
///
/// Panics if a draw gives an index past the tokens, which a draw among
/// the scores never does.
pub(super) fn drawn(
    weights: Rc<ModelWeights>,
    table: SamplingValue,
    seed: Natural,
    count: Natural,
    end: Option<TokenId>,
    size: (Natural, Natural),
    prompt: Vec<TokenId>,
) -> Result<Vec<TokenId>, ReferenceOverflow> {
    let step = native_step(weights);
    generate::drawn_window::<LlamaEntry, List<Signed>>(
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

/// The draw of `sample_logits table` as a native function.
///
/// # Panics
///
/// Panics if a draw gives an index past the tokens, which a draw among
/// the scores never does.
fn native_draw(table: SamplingValue) -> NativeDraw {
    Rc::new(move |logits: Vec<Integer>| {
        let table = table.clone();
        let from: NativeFunction<Binary, Pair<Token, Binary>> =
            Rc::new(move |generator: Natural| {
                let (index, after) = sample::drawn_by(&table, &logits, generator)?;
                let index = u32::try_from(&index).expect("a draw gives the index of a token");
                Ok((TokenId::new(index), after))
            });
        Ok(from)
    })
}

/// A draw from the scores as a native function.
type NativeDraw = NativeFunction<List<Signed>, Function<Binary, Pair<Token, Binary>>>;

/// The meaning of `model_llama_shown model show shown count end size
/// prompt`.
pub(super) fn shown<S: TermType>(
    weights: Rc<ModelWeights>,
    show: (NativeFunction<S, Function<Token, S>>, ()),
    shown: S::Value,
    count: Natural,
    end: Option<TokenId>,
    size: (Natural, Natural),
    prompt: Vec<TokenId>,
) -> Result<(Vec<TokenId>, S::Value), ReferenceOverflow> {
    let choose: NativeFunction<List<Signed>, Token> =
        Rc::new(|scores: Vec<Integer>| Ok(native::<Choose>((&scores,))));
    let step = native_step(weights);
    let rest = generate::shown_window::<LlamaEntry, List<Signed>, S>((), step, choose, show, shown);
    rest(count)?(end)?(size)?(prompt)
}

/// The meaning of `model_llama_drawn_shown model table show from`, which
/// takes the count, the end, the size and the prompt.
pub(super) fn drawn_shown<S: TermType>(
    weights: Rc<ModelWeights>,
    table: SamplingValue,
    show: (NativeFunction<S, Function<Token, S>>, ()),
    from: (Natural, S::Value),
) -> <ShownRest<S> as TermType>::Value {
    let step = native_step(weights);
    generate::drawn_shown_window::<LlamaEntry, List<Signed>, S>(
        (),
        step,
        native_draw(table),
        show,
        from,
    )
}
