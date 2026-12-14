//! What the step and the loops are checked on: small models with weights
//! drawn from a seed, and the sampler's table at a temperature that
//! spreads the draws of their scores.

use std::rc::Rc;

use lambda_term::TermStore;

use super::super::components::{Choose, SamplingTerm};
use super::super::{
    EmbeddingTable, LayerWeights, ModelWeights, Multiplier, Shape, Sizes, WeightMatrix, Widths,
};
use super::{EntryValue, LlamaEntry, LlamaModel, natively};
use crate::TokenId;
use crate::components::control::generate::ShowType;
use crate::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use crate::components::model::draws::Draws;
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::cost::law::{Pattern, Seed};
use crate::evaluation::native;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::native::binary;
use crate::reference::{Specified, Supply};
use crate::typed::number::Binary;
use crate::typed::{Byte, List, Optional, Pair, Token, Typed};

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

/// The logs of `weights` from the empty one on, after each of `tokens`.
fn logs(weights: &ModelWeights, tokens: &[u32]) -> Vec<Vec<EntryValue>> {
    let mut logs = vec![Vec::new()];
    for &token in tokens {
        let mut log: Vec<EntryValue> = logs.last().cloned().expect("the empty log");
        let (entry, _) = natively(weights, &log, TokenId::new(token));
        log.push(entry);
        logs.push(log);
    }
    logs
}

/// The token the model chooses after `log` and `token`.
fn chosen(weights: &ModelWeights, log: &[EntryValue], token: u32) -> TokenId {
    let (_, scores) = natively(weights, log, TokenId::new(token));
    native::<Choose>((&scores,))
}

/// The arguments of `model_llama_step`.
type Steps = (Specified<LlamaModel>, Specified<List<LlamaEntry>>, Specified<Token>);

/// Both models at the first three positions, with the first token, a
/// middle one and the last.
pub(in super::super) fn steps(library: &mut Library) -> Supply<Steps> {
    let store = library.store_mut();
    let mut supply = Vec::new();
    for sizes in [SINGLE, GROUPED] {
        let weights = model(sizes, 7);
        let logs = logs(&weights, &[3, 11]);
        let weights = specified(weights, store);
        for log in logs {
            let log = Specified::value(log, store);
            for token in [0, 5, 11] {
                let token = Specified::value(TokenId::new(token), store);
                supply.push((weights.clone(), log.clone(), token));
            }
        }
    }
    Ok(supply)
}

/// The arguments of `model_llama_window` before its size and its prompt.
type Windows = (Specified<LlamaModel>, Specified<Binary>, Specified<Optional<Token>>);

/// The single model, two tokens and no end, and three that end at the
/// token it chooses first after the token 0; every sample of a size and a
/// prompt after them.
pub(in super::super) fn windows(library: &mut Library) -> Supply<Windows> {
    let store = library.store_mut();
    let weights = model(SINGLE, 7);
    let end = chosen(&weights, &[], 0);
    let weights = specified(weights, store);
    Ok([(2_u64, None), (3, Some(end))]
        .map(|(count, end)| {
            (
                weights.clone(),
                Specified::value(Natural::from(count), store),
                Specified::value(end, store),
            )
        })
        .into())
}

/// The temperature of the sampler's table in the checks and the tests: the
/// small models' scores are close, and it spreads the draws among them.
pub(super) const TEMPERATURE: f64 = 4.0;

/// The sampler's table at [`TEMPERATURE`].
pub(super) fn table() -> SamplingTable {
    let options = TableOptions { temperature: TEMPERATURE, ..TableOptions::DEFAULT };
    SamplingTable::exponential(options, LengthLimit::DEFAULT).expect("a table of the default size")
}

/// The arguments of `model_llama_drawn` before its end, its size and its
/// prompt.
type Drawn = (Specified<LlamaModel>, Specified<SamplingTerm>, Specified<Binary>, Specified<Binary>);

/// The single model with the sampler's table, two tokens from one seed;
/// every sample of an end, a size and a prompt after them.
pub(in super::super) fn draws(library: &mut Library) -> Supply<Drawn> {
    let store = library.store_mut();
    let table = table().term(store, DEFAULT_NODE_LIMIT).expect("a table within the limit");
    let weights = specified(model(SINGLE, 7), store);
    let seed = Specified::value(Natural::from(2_026_u64), store);
    let count = Specified::value(Natural::from(2_u64), store);
    Ok(vec![(weights, table, seed, count)])
}

/// A show of tokens on bytes.
type Show = Specified<ShowType<List<Byte>>>;

/// The show that appends a token as its byte, which every token of the
/// small models is.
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

/// The arguments of `model_llama_shown` before its size and its prompt.
type Shown = (
    Specified<LlamaModel>,
    Show,
    Specified<List<Byte>>,
    Specified<Binary>,
    Specified<Optional<Token>>,
);

/// The runs of [`windows`], with the show from [`SHOWN`].
pub(in super::super) fn shows(library: &mut Library) -> Supply<Shown> {
    let show = show(library);
    let windows = windows(library)?;
    let shown = Specified::value(SHOWN.to_vec(), library.store_mut());
    Ok(windows
        .into_iter()
        .map(|(weights, count, end)| (weights, show.clone(), shown.clone(), count, end))
        .collect())
}

/// The arguments of `model_llama_drawn_shown` before its end, its size and
/// its prompt.
type DrawnShown = (
    Specified<LlamaModel>,
    Specified<SamplingTerm>,
    Show,
    Specified<Pair<Binary, List<Byte>>>,
    Specified<Binary>,
);

/// The run of [`draws`], with the show from [`SHOWN`].
pub(in super::super) fn drawn_shows(library: &mut Library) -> Supply<DrawnShown> {
    let show = show(library);
    let draws = draws(library)?;
    let store = library.store_mut();
    Ok(draws
        .into_iter()
        .filter_map(|(weights, table, seed, count)| {
            let from = (seed.reference().ok()?.clone(), SHOWN.to_vec());
            Some((weights, table, show.clone(), Specified::value(from, store), count))
        })
        .collect())
}
