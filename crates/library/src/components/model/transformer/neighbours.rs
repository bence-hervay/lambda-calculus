//! A model whose weights are written by hand for a task that one head of
//! hard attention cannot do: every position outputs the sum of the tokens
//! of its two neighbours on a ring, modulo 4.
//!
//! A head of hard attention brings a position the value of one position,
//! chosen by the scores: what the position learns of the others is that
//! value and which position won. The sum depends on the tokens at two
//! positions, and the larger of two tokens and where it lies do not fix
//! the smaller, so a block with one head cannot output it. Two heads can:
//! one brings every position the token of the position before it, the
//! other that of the position after it, and the feed-forward layer adds
//! them.
//!
//! The model has four tokens, four positions, two heads with queries,
//! keys and values of width four, a hidden layer of sixteen units and one
//! block, at the scale [`DEMONSTRATION_SCALE`]: [`NeighbourSumWeights`].
//! A position of width twenty has five blocks of four entries, each
//! holding one-hot vectors of one kind:
//!
//! | entries  | holds                                                        |
//! |----------|--------------------------------------------------------------|
//! | 0 to 3   | the token at the position, put there by the embedding        |
//! | 4 to 7   | the position, put there by the positional rows               |
//! | 8 to 11  | the token of the position before, put there by the first head |
//! | 12 to 15 | the token of the position after, put there by the second head |
//! | 16 to 19 | the token the position will output, put there by the layer   |
//!
//! Both heads' values are the token block of a position, and their output
//! projections write what a position receives into the third and the
//! fourth block. The query of position `i` in the first head is position
//! `i − 1`, modulo 4, one-hot, and in the second `i + 1`; every key is its
//! own position, one-hot. Hidden unit `4a + b` is
//! `relu(before_a + after_b − ONE)`, which is `ONE` when the token before
//! is `a` and the token after is `b` and zero otherwise, and writes `ONE`
//! into entry `16 + (a + b) mod 4`. The unembedding reads the last block.
//!
//! Every score is `ONE²` or zero and every row has one of each kind, so
//! the normalised rule gives the selected position the whole weight, and
//! the model gives the same answers under both rules. A pass costs about
//! three times one of the reversal with its one head, a little more under
//! the normalised rule: a position is twenty entries wide rather than
//! twelve, and the hidden layer sixteen rather than four.

use super::demonstration::{DEMONSTRATION_SCALE, ONE, rows};
use super::weights::{BlockWeights, FeedForwardWeights, Transformer, Weights};
use crate::components::model::attention::HeadWeights;
use crate::number::{Integer, Natural};

/// The shape of the neighbour sum: four tokens, four positions of width
/// twenty, heads of width four, a hidden layer of sixteen.
pub type NeighbourSumWeights = Weights<4, 4, 20, 4, 16>;

/// The type of the neighbour sum's term, at [`DEMONSTRATION_SCALE`].
pub type NeighbourSumModel = Transformer<DEMONSTRATION_SCALE, 4, 4, 20, 4, 16>;

/// Where the token at a position is held.
const TOKEN: usize = 0;
/// Where the position is held.
const POSITION: usize = 4;
/// Where the token of the position before is held.
const BEFORE: usize = 8;
/// Where the token of the position after is held.
const AFTER: usize = 12;
/// Where the token to output is held.
const OUTPUT: usize = 16;

/// A head that brings every position the token of the position `offset`
/// after it on the ring, into the block that starts at `into`.
fn neighbour(offset: usize, into: usize) -> HeadWeights<20, 4> {
    HeadWeights {
        // Query entry k is ONE at the position whose neighbour is k.
        query: rows(|entry| vec![POSITION + (entry + 4 - offset) % 4]),
        key: rows(|entry| vec![POSITION + entry]),
        value: rows(|entry| vec![TOKEN + entry]),
        output: std::array::from_fn(|entry| {
            let unit = entry.checked_sub(into).filter(|&unit| unit < 4);
            std::array::from_fn(|column| Integer::from(if unit == Some(column) { ONE } else { 0 }))
        }),
    }
}

/// The neighbour sum: position `i` outputs the sum of the tokens at
/// positions `i − 1` and `i + 1`, both modulo 4, itself modulo 4.
#[must_use]
pub fn neighbour_sum() -> NeighbourSumWeights {
    let output = std::array::from_fn(|entry| {
        std::array::from_fn(|unit| {
            let sum = (unit / 4 + unit % 4) % 4;
            Integer::from(if entry == OUTPUT + sum { ONE } else { 0 })
        })
    });
    Weights {
        embedding: rows(|token| vec![TOKEN + token]),
        positions: rows(|position| vec![POSITION + position]),
        blocks: vec![BlockWeights {
            heads: vec![neighbour(3, BEFORE), neighbour(1, AFTER)],
            feed_forward: FeedForwardWeights {
                hidden: rows(|unit| vec![BEFORE + unit / 4, AFTER + unit % 4]),
                hidden_bias: std::array::from_fn(|_| Integer::from(-ONE)),
                output,
                output_bias: std::array::from_fn(|_| Integer::zero()),
            },
        }],
        unembedding: rows(|token| vec![OUTPUT + token]),
    }
}

/// What the neighbour sum makes of `tokens`, each below 4.
///
/// # Panics
///
/// Panics if a token does not fit in 64 bits.
#[must_use]
pub fn neighbour_sum_task(tokens: &[Natural; 4]) -> [Natural; 4] {
    let tokens = tokens.each_ref().map(|token| u64::try_from(token).expect("a token of 64 bits"));
    std::array::from_fn(|position| {
        Natural::from((tokens[(position + 3) % 4] + tokens[(position + 1) % 4]) % 4)
    })
}
