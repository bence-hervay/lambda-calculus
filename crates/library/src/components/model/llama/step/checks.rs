//! What the step, the empty state and the loops are checked on: small
//! models with weights drawn from a seed.

use std::rc::Rc;

use lambda_term::TermStore;

use super::super::components::Choose;
use super::super::{
    EmbeddingTable, LayerWeights, ModelWeights, Multiplier, Shape, Sizes, WeightMatrix, Widths,
};
use super::{LlamaModel, LlamaState, StateValue, empty_state, natively};
use crate::TokenId;
use crate::components::model::draws::Draws;
use crate::cost::law::{Pattern, Seed};
use crate::evaluation::native;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::{Specified, Supply};
use crate::typed::number::Binary;
use crate::typed::{Optional, Token};

/// One block of width two, one head, a vocabulary of twelve tokens, the
/// largest a sample names, and a context of sixteen positions, more than
/// a loop of every sample of a window size reaches.
pub(super) const SINGLE: Sizes = Sizes {
    width: 2,
    hidden: 2,
    layers: 1,
    heads: 1,
    key_value_heads: 1,
    vocabulary: 12,
    context: 16,
};

/// Two blocks of width four, two heads that read one key-value head.
pub(super) const GROUPED: Sizes = Sizes {
    width: 4,
    hidden: 4,
    layers: 2,
    heads: 2,
    key_value_heads: 1,
    vocabulary: 12,
    context: 16,
};

/// A matrix of `rows × columns` weights of four bits, each row rescaled
/// by a multiplier of eight bits and a shift of ten.
fn drawn(draws: &mut Draws, rows: usize, columns: usize) -> WeightMatrix {
    let weights = draws.matrix(rows as u64, columns as u64);
    let multipliers = draws
        .vector(rows as u64)
        .into_iter()
        .map(|factor| Multiplier { multiplier: factor.magnitude(), shift: 10 })
        .collect();
    WeightMatrix::new(weights, multipliers).expect("rows of one length, a multiplier each")
}

/// A model of `sizes` with weights drawn from `seed`.
pub(super) fn model(sizes: Sizes, seed: u64) -> ModelWeights {
    let shape = Shape::new(sizes).expect("sizes that divide each other");
    let mut draws = Draws::new(Pattern::Random(Seed(seed)), 1_000, 4);
    let (width, hidden, key_value) = (shape.width(), shape.hidden(), shape.key_value_width());
    let layers = (0..shape.layers())
        .map(|_| LayerWeights {
            query: drawn(&mut draws, width, width),
            key: drawn(&mut draws, key_value, width),
            value: drawn(&mut draws, key_value, width),
            output: drawn(&mut draws, width, width),
            gate: drawn(&mut draws, hidden, width),
            up: drawn(&mut draws, hidden, width),
            down: drawn(&mut draws, width, hidden),
        })
        .collect();
    let classifier = drawn(&mut draws, shape.vocabulary(), width);
    let mut embedding = Draws::new(Pattern::Random(Seed(seed + 1)), 100, 12);
    let embedding = EmbeddingTable::new(&embedding.matrix(shape.vocabulary() as u64, width as u64));
    let epsilon = Natural::from(10_u64);
    ModelWeights::new(shape, Widths::DEFAULT, embedding, layers, classifier, epsilon, 10_000.0)
        .expect("weights that fit")
}

/// `weights` with their term.
fn specified(weights: ModelWeights, store: &mut TermStore) -> Specified<LlamaModel> {
    let term = LlamaModel::term(&weights, store);
    Specified::new(term, Rc::new(weights))
}

/// The states of `weights` from the empty one on, after each of `tokens`.
fn states(weights: &ModelWeights, tokens: &[u32]) -> Vec<StateValue> {
    let mut states = vec![empty_state(weights)];
    for &token in tokens {
        let last = states.last().expect("the empty state");
        let (next, _) = natively(weights, last, TokenId::new(token));
        states.push(next);
    }
    states
}

/// The token the model chooses after `state` and `token`.
fn chosen(weights: &ModelWeights, state: &StateValue, token: u32) -> TokenId {
    let (_, scores) = natively(weights, state, TokenId::new(token));
    native::<Choose>((&scores,))
}

/// The two small models.
pub(in super::super) fn models(library: &mut Library) -> Supply<(Specified<LlamaModel>,)> {
    let store = library.store_mut();
    Ok([SINGLE, GROUPED].map(|sizes| (specified(model(sizes, 7), store),)).into())
}

/// The arguments of `model_llama_step`.
type Steps = (Specified<LlamaModel>, Specified<LlamaState>, Specified<Token>);

/// Both models at the first three positions, with the first token, a
/// middle one and the last.
pub(in super::super) fn steps(library: &mut Library) -> Supply<Steps> {
    let store = library.store_mut();
    let mut supply = Vec::new();
    for sizes in [SINGLE, GROUPED] {
        let weights = model(sizes, 7);
        let states = states(&weights, &[3, 11]);
        let weights = specified(weights, store);
        for state in states {
            let state = Specified::value(state, store);
            for token in [0, 5, 11] {
                let token = Specified::value(TokenId::new(token), store);
                supply.push((weights.clone(), state.clone(), token));
            }
        }
    }
    Ok(supply)
}

/// The arguments of `model_llama_generate` before its token.
type Generations =
    (Specified<LlamaModel>, Specified<Binary>, Specified<Optional<Token>>, Specified<LlamaState>);

/// The grouped model from the first position and the second, no round and
/// three, with no end and with the token it chooses first after the
/// token 0, so that a sample of the token ends the loop at once.
pub(in super::super) fn generations(library: &mut Library) -> Supply<Generations> {
    let store = library.store_mut();
    let weights = model(GROUPED, 7);
    let states = states(&weights, &[5]);
    let end = chosen(&weights, &states[0], 0);
    let weights = specified(weights, store);
    let mut supply = Vec::new();
    for state in states {
        let state = Specified::value(state, store);
        for count in [0_u64, 3] {
            for end in [None, Some(end)] {
                supply.push((
                    weights.clone(),
                    Specified::value(Natural::from(count), store),
                    Specified::value(end, store),
                    state.clone(),
                ));
            }
        }
    }
    Ok(supply)
}

/// The arguments of `model_llama_window` before its size and its prompt.
type Windows =
    (Specified<LlamaModel>, Specified<LlamaState>, Specified<Binary>, Specified<Optional<Token>>);

/// The single model from its empty state, two tokens and no end, and three
/// that end at the token it chooses first after the token 0; every sample
/// of a size and a prompt after them.
pub(in super::super) fn windows(library: &mut Library) -> Supply<Windows> {
    let store = library.store_mut();
    let weights = model(SINGLE, 7);
    let empty = empty_state(&weights);
    let end = chosen(&weights, &empty, 0);
    let weights = specified(weights, store);
    let empty = Specified::value(empty, store);
    Ok([(2_u64, None), (3, Some(end))]
        .map(|(count, end)| {
            (
                weights.clone(),
                empty.clone(),
                Specified::value(Natural::from(count), store),
                Specified::value(end, store),
            )
        })
        .into())
}
