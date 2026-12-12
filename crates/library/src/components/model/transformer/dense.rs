//! The dense models: one block in which every shape is the same width `N`
//! (tokens, positions, the width of a position, of a key and value and of
//! the hidden layer), with every weight drawn. They are what the laws of
//! the group measure in the width and in the bits, what
//! [`PassCosts::dense`](super::PassCosts::dense) takes apart, and what a
//! benchmark should build to measure the same model.
//!
//! [`dense_weights`] draws the weights for a width, a number of bits and a
//! [`Pattern`]. On [`Pattern::Random`], every weight has a random sign and
//! random bits below a one at the top, so that its magnitude lies between
//! one half and one at the scale of its bits; a weight of `b + 1` bits is
//! the weight of `b` bits with one more bit of precision, so that the cost
//! of a pass grows smoothly with the bits. On the other patterns every
//! weight is the number of that many bits the pattern gives, with signs
//! that alternate along rows and columns. The model is run at the scale of
//! its bits, on [`dense_tokens`].
//!
//! ```
//! use lambda_library::components::model::transformer::{DENSE_BITS, dense_tokens, dense_weights};
//! use lambda_library::cost::law::{Pattern, Seed};
//! use lambda_library::{SelectionRule, StandardLibrary};
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let weights = dense_weights::<3>(DENSE_BITS, Pattern::Random(Seed(1)));
//! let tokens = dense_tokens::<3>();
//! let chosen = weights.forward::<{ DENSE_BITS as usize }>(SelectionRule::Hard, &tokens);
//! let store = library.store_mut();
//! let pass = components
//!     .model
//!     .transformer
//!     .forward::<{ DENSE_BITS as usize }, 3, 3, 3, 3, 3>(SelectionRule::Hard)
//!     .apply_to(DENSE_BITS, store)
//!     .apply_to(weights, store)
//!     .apply_to(tokens, store);
//! assert_eq!(pass.reference(), Ok(&chosen));
//! assert_eq!(library.evaluate(pass.term(), Fuel::steps(1_000_000)), Ok(chosen));
//! ```

use lambda_term::{TermId, TermStore};

use super::weights::{BLOCK, BlockWeights, FEED_FORWARD, FeedForwardWeights, MODEL, Weights};
use crate::components::model::attention::HeadWeights;
use crate::components::model::attention::head::RECORD as HEAD;
use crate::components::model::draws::{Draws, array, entries};
use crate::cost::law::Pattern;
use crate::encoding::{Encoding, list};
use crate::number::Natural;
use crate::typed::{List, Signed};

/// The bits of every weight of the dense models whose width grows, and
/// the scale they are run at, so that every weight lies between −1 and 1.
/// [`PassCosts::dense`](super::PassCosts::dense) is the model of width 8
/// at these bits, drawn on `Pattern::Random(Seed(1))`.
pub const DENSE_BITS: u64 = 4;

/// How many weights a dense model of width `width` has: nine matrices of
/// `width × width` and two vectors of `width`.
const fn count(width: u64) -> u64 {
    9 * width * width + 2 * width
}

/// The weights of the dense model of width `N` with weights of `bits`
/// bits, drawn on `pattern` in the order of the record: the embedding, the
/// positions, the head's query, key, value and output projection, the
/// feed-forward layer's two matrices, the unembedding, and the two biases
/// last.
///
/// # Panics
///
/// Panics if `bits` is zero or more than 32.
#[must_use]
pub fn dense_weights<const N: usize>(bits: u64, pattern: Pattern) -> Weights<N, N, N, N, N> {
    let width = N as u64;
    let mut draws = Draws::new(pattern, count(width), bits);
    let embedding = array(draws.matrix(width, width));
    let positions = array(draws.matrix(width, width));
    let query = array(draws.matrix(width, width));
    let key = array(draws.matrix(width, width));
    let value = array(draws.matrix(width, width));
    let projection = array(draws.matrix(width, width));
    let hidden = array(draws.matrix(width, width));
    let output = array(draws.matrix(width, width));
    let unembedding = array(draws.matrix(width, width));
    let hidden_bias = entries(draws.vector(width));
    let output_bias = entries(draws.vector(width));
    Weights {
        embedding,
        positions,
        blocks: vec![BlockWeights {
            heads: vec![HeadWeights { query, key, value, output: projection }],
            feed_forward: FeedForwardWeights { hidden, hidden_bias, output, output_bias },
        }],
        unembedding,
    }
}

/// The tokens a dense model of width `N` is run on: 0, 1, …, `N − 1`.
#[must_use]
pub fn dense_tokens<const N: usize>() -> [Natural; N] {
    std::array::from_fn(|token| Natural::from(token as u64))
}

/// [`dense_tokens`] for a width known when the term is built.
pub(in crate::components::model) fn dense_token_list(width: u64) -> Vec<Natural> {
    (0..width).map(Natural::from).collect()
}

/// The term of [`dense_weights`] for a width known when the term is built:
/// the same weights, drawn in the same order.
///
/// # Panics
///
/// Panics if `bits` is zero or more than 32.
pub(in crate::components::model) fn dense_model(
    store: &mut TermStore,
    width: u64,
    bits: u64,
    pattern: Pattern,
) -> TermId {
    dense_model_with_positions(store, width, width, bits, pattern)
}

/// The dense model of width `width` with `positions` positions in place of
/// `width`: the same weights as [`dense_model`] where the two are equal,
/// and otherwise every weight drawn in the same order from a draw of the
/// new number of weights.
///
/// # Panics
///
/// Panics if `bits` is zero or more than 32.
pub(in crate::components::model) fn dense_model_with_positions(
    store: &mut TermStore,
    width: u64,
    positions: u64,
    bits: u64,
    pattern: Pattern,
) -> TermId {
    let weights = count(width) - width * width + positions * width;
    let mut draws = Draws::new(pattern, weights, bits);
    let mut matrix = |store: &mut TermStore, rows: u64, columns: u64| {
        <List<List<Signed>>>::encode(&draws.matrix(rows, columns), store).term()
    };
    let embedding = matrix(store, width, width);
    let positions = matrix(store, positions, width);
    let query = matrix(store, width, width);
    let key = matrix(store, width, width);
    let value = matrix(store, width, width);
    let projection = matrix(store, width, width);
    let hidden = matrix(store, width, width);
    let output = matrix(store, width, width);
    let unembedding = matrix(store, width, width);
    let hidden_bias = <List<Signed>>::encode(&draws.vector(width), store).term();
    let output_bias = <List<Signed>>::encode(&draws.vector(width), store).term();
    let head = HEAD.construct([query, key, value, projection], store);
    let layer = FEED_FORWARD.construct([hidden, hidden_bias, output, output_bias], store);
    // The list of the one head, and that of the one block.
    let empty = list::CONSTRUCTORS.construct(list::EMPTY, &[], store);
    let heads = list::CONSTRUCTORS.construct(list::CELL, &[head, empty], store);
    let block = BLOCK.construct([heads, layer], store);
    let blocks = list::CONSTRUCTORS.construct(list::CELL, &[block, empty], store);
    MODEL.construct([embedding, positions, blocks, unembedding], store)
}

/// The block of a dense model of width `width`, drawn from `draws` in the
/// order of [`dense_weights`]: the head's four matrices, the feed-forward
/// layer's two, and the two biases, [`block_count`] weights in all.
///
/// # Panics
///
/// Panics if `draws` has fewer weights left than the block takes.
pub(in crate::components::model) fn dense_block(
    store: &mut TermStore,
    width: u64,
    draws: &mut Draws,
) -> TermId {
    let mut matrix = |store: &mut TermStore| {
        <List<List<Signed>>>::encode(&draws.matrix(width, width), store).term()
    };
    let query = matrix(store);
    let key = matrix(store);
    let value = matrix(store);
    let projection = matrix(store);
    let hidden = matrix(store);
    let output = matrix(store);
    let hidden_bias = <List<Signed>>::encode(&draws.vector(width), store).term();
    let output_bias = <List<Signed>>::encode(&draws.vector(width), store).term();
    let head = HEAD.construct([query, key, value, projection], store);
    let layer = FEED_FORWARD.construct([hidden, hidden_bias, output, output_bias], store);
    let empty = list::CONSTRUCTORS.construct(list::EMPTY, &[], store);
    let heads = list::CONSTRUCTORS.construct(list::CELL, &[head, empty], store);
    BLOCK.construct([heads, layer], store)
}

/// How many weights [`dense_block`] draws for a width.
pub(in crate::components::model) const fn block_count(width: u64) -> u64 {
    6 * width * width + 2 * width
}
