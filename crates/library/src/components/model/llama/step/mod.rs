//! A whole step of the model as one component, its state a value, and the
//! model's loops; and the model made a program that reads its prompt and
//! writes its continuation as bytes, in the convention of binary lambda
//! calculus.
//!
//! [`ModelForward`](super::ModelForward) keeps its cache natively and
//! applies the components of a position one by one. [`Step`] is the same
//! position as a single component, `model_llama_step model state token`,
//! whose term composes the components' terms and whose state is a term
//! too: the position computed next and, for every block and every
//! key-value head, the keys and the values kept. Its native definition
//! applies the components through its evaluator on the state it is
//! passed, so that a staged run can compute the step natively, reduce it
//! as its term, or descend into it. With [`LlamaGeneration`] the model is
//! one of the loops of [`generate`],
//! and [`program`] makes the loop in a rolling window a closed term.

mod checks;
mod program;
#[cfg(test)]
mod tests;

use std::rc::Rc;

use lambda_term::{TermId, TermStore};

use super::components::Slice;
use super::components::{Append, Apply, Attend, Choose, Embed, Gated, Normalise, Residual, Rotate};
use super::types::{EmbeddingRows, FractionNumeral, Gates, PlacesNumeral, Powers, RescaledRows};
use super::weights::{HeldLayer, ModelWeights};
use crate::TokenId;
use crate::components::control::generate::{self, Generation, WindowedGeneration};
use crate::encoding::Encoding;
use crate::encoding::list::write_list_of_terms;
use crate::encoding::scott::Constructors;
use crate::evaluation::{
    Built, Component, Evaluator, Held, HeldName, HeldTerm, Kept, Native, Passed, SharedValue,
    TermCell, native,
};
use crate::number::{Integer, Natural};
use crate::reference::ReferenceOverflow;
use crate::typed::number::Binary;
use crate::typed::{
    Church, Function, List, NativeFunction, Pair, Signature, Signed, TermType, Token, Typed,
};

pub(super) use self::checks::{generations, models, steps, windows};
pub use self::program::{ProgramError, ProgramOptions, program};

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

/// What one key-value head of one block has kept: its keys, turned by
/// their positions' angles, and its values, a row a position.
pub type HeadState = Pair<List<List<Signed>>, List<List<Signed>>>;

/// The state of a model between steps: the position computed next, and
/// what every key-value head of every block has kept.
pub type LlamaState = Pair<Binary, List<List<HeadState>>>;

/// The value of a [`LlamaState`].
pub type StateValue = <LlamaState as TermType>::Value;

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

/// The state of `weights` before the first position, as
/// `model_llama_empty` makes it: nothing kept.
#[must_use]
pub fn empty_state(weights: &ModelWeights) -> StateValue {
    let shape = weights.shape();
    let heads = vec![(Vec::new(), Vec::new()); shape.key_value_heads()];
    (Natural::zero(), vec![heads; shape.layers()])
}

/// `model_llama_step model state token`: the state after `token` at the
/// state's position, and the scores of every token for the position
/// after, as [`ModelForward::step`](super::ModelForward::step) computes
/// them with the cache the state holds.
///
/// The native definition applies the components through its evaluator as
/// [`ModelForward`](super::ModelForward) does, every list of keys and of
/// values [`Kept`] under the name `ModelForward` gives it (`layer 3 head 1
/// keys`). A list a window has rolled is cut back under that name, which a
/// journal follows.
///
/// # Panics
///
/// The native definition panics if the position is past the context, whose
/// angles the term holds and past which the term does not end, or if the
/// state does not keep a list for every key-value head of every block.
pub struct Step;

impl Component for Step {
    const NAME: &'static str = "model_llama_step";
    type Arguments = (Built<Rc<ModelWeights>, LlamaModel>, LlamaState, Token);
    type Result = Pair<LlamaState, List<Signed>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (model, state, token): Passed<'_, Self>,
    ) -> Result<(StateValue, Vec<Integer>), E::Error> {
        stepped(evaluator, model.value(), state, *token)
    }
}

/// The step of `weights` from `state` with `token`, through `evaluator`.
pub(super) fn stepped<E: Evaluator>(
    evaluator: &mut E,
    weights: &ModelWeights,
    (position, caches): &StateValue,
    token: TokenId,
) -> Result<(StateValue, Vec<Integer>), E::Error> {
    let (shape, widths) = (weights.shape(), weights.widths());
    let context = shape.context();
    let at = usize::try_from(position)
        .ok()
        .filter(|&at| at < context)
        .unwrap_or_else(|| panic!("a position inside the context of {context}"));
    assert!(
        caches.len() == shape.layers()
            && caches.iter().all(|heads| heads.len() == shape.key_value_heads()),
        "a list of keys and of values for every key-value head of every block"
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
    let mut kept_after = Vec::with_capacity(caches.len());
    for (index, (layer, cache)) in weights.layers().iter().zip(caches).enumerate() {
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
        let mut heads = Vec::with_capacity(cache.len());
        for (head, (keys, values)) in cache.iter().enumerate() {
            let named = |what: &str| HeldName::new(format!("layer {index} head {head} {what}"));
            let mut keys = Kept::with_entries(named("keys"), keys.clone());
            let mut values = Kept::with_entries(named("values"), values.clone());
            keys.push(evaluator.apply::<Slice>((&start(head), &width, key))?);
            values.push(evaluator.apply::<Slice>((&start(head), &width, value))?);
            heads.push((keys, values));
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
        kept_after.push(
            heads
                .into_iter()
                .map(|(keys, values)| (keys.entries().to_vec(), values.entries().to_vec()))
                .collect(),
        );
    }
    let normalised =
        evaluator.apply::<Normalise>((epsilon, &norm_reciprocal, &normalisation, &stream))?;
    let scores = evaluator.apply::<Apply>((weights.classifier(), &normalised))?;
    Ok(((position.successor(), kept_after), scores))
}

/// The model as the loops of
/// [`generate`] run it: the weights
/// held, the [`Step`], and the [`Choose`] of the first greatest score;
/// `model_llama_generate` and `model_llama_window` are its loops.
pub struct LlamaGeneration;

impl Generation for LlamaGeneration {
    const NAME: &'static str = "model_llama_generate";
    type Constants = Built<Rc<ModelWeights>, LlamaModel>;
    type State = LlamaState;
    type Scores = List<Signed>;
    type Step = Step;
    type Choice = Choose;
}

impl WindowedGeneration for LlamaGeneration {
    const WINDOWED: &'static str = "model_llama_window";
}

/// The meaning of `model_llama_step model state token`: the step natively.
pub(super) fn natively(
    weights: &ModelWeights,
    state: &StateValue,
    token: TokenId,
) -> (StateValue, Vec<Integer>) {
    match stepped(&mut Native, weights, state, token) {
        Ok(stepped) => stepped,
        Err(never) => match never {},
    }
}

/// The step of a model as a native function.
type NativeStep = NativeFunction<LlamaState, Function<Token, Pair<LlamaState, List<Signed>>>>;

/// The choice of a model as a native function.
type NativeChoice = NativeFunction<List<Signed>, Token>;

/// The step and the choice of `weights` as native functions, for the
/// meaning of the loops.
fn native_model(weights: Rc<ModelWeights>) -> (NativeStep, NativeChoice) {
    let step: NativeStep = Rc::new(move |state: StateValue| {
        let weights = Rc::clone(&weights);
        let after: NativeFunction<Token, Pair<LlamaState, List<Signed>>> =
            Rc::new(move |token: TokenId| Ok(natively(&weights, &state, token)));
        Ok(after)
    });
    let choose: NativeChoice = Rc::new(|scores: Vec<Integer>| Ok(native::<Choose>((&scores,))));
    (step, choose)
}

/// The meaning of `model_llama_generate model count end state token`.
pub(super) fn generated(
    weights: Rc<ModelWeights>,
    count: Natural,
    end: Option<TokenId>,
    state: StateValue,
    token: TokenId,
) -> Result<Vec<TokenId>, ReferenceOverflow> {
    let (step, choose) = native_model(weights);
    generate::generated::<LlamaState, List<Signed>>((), step, choose, count, end, state, token)
}

/// The meaning of `model_llama_window model empty count end size prompt`.
pub(super) fn windowed(
    weights: Rc<ModelWeights>,
    empty: StateValue,
    count: Natural,
    end: Option<TokenId>,
    size: (Natural, Natural),
    prompt: Vec<TokenId>,
) -> Result<Vec<TokenId>, ReferenceOverflow> {
    let (step, choose) = native_model(weights);
    generate::generated_window::<LlamaState, List<Signed>>(
        (),
        step,
        choose,
        empty,
        count,
        end,
        size,
        prompt,
    )
}
