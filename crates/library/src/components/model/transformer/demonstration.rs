//! Models whose weights are written by hand, for tasks one head of hard
//! attention solves.
//!
//! All three have the same shape, [`DemonstrationWeights`]: four tokens,
//! four positions, one head with queries, keys and values of width four,
//! hidden layers of width four and one block, at the scale [`DEMONSTRATION_SCALE`], where one is
//! `ONE` = 2² = 4. A position of width twelve has three blocks of four
//! entries, each holding one-hot vectors of one kind:
//!
//! | entries | holds                                                  |
//! |---------|--------------------------------------------------------|
//! | 0 to 3  | the token at the position, put there by the embedding  |
//! | 4 to 7  | the position, put there by the positional rows         |
//! | 8 to 11 | the token the position will output, put there by the head |
//!
//! The head's value is the first block of a position, and its output
//! projection writes what a position receives into the third block, so
//! that the head copies the first block of the position it selects into
//! the third block of the position that selects; the residual sum keeps
//! the other two blocks as they were; and the unembedding reads the third
//! block only. What a demonstration chooses is which position every
//! position selects, through its queries and keys.
//!
//! The feed-forward layer keeps every entry of the third block at `ONE` or
//! below: hidden unit `t` is `relu(out_t − ONE)`, the excess of entry
//! `OUTPUT + t` over one, and the output takes it back off that entry. One
//! block finds the third block empty and leaves its `ONE` in place; a
//! second copy of the block writes the same token again, to `2·ONE`, and
//! the layer brings it back to `ONE`. So the block can be stacked any
//! number of times, every copy after the first computing exactly what the
//! second does, and the cost of a model of `L` copies is a polynomial in
//! `L` from `L = 2`: a [law](crate::cost::law) of the group.

use lambda_term::option::named_option;

use super::weights::{BlockWeights, FeedForwardWeights, Transformer, Weights};
use crate::components::model::attention::HeadWeights;
use crate::number::{Integer, Natural};

/// The scale of the demonstrations: two binary digits after the point.
pub const DEMONSTRATION_SCALE: usize = 2;

/// The shape of the demonstrations: four tokens, four positions of width
/// twelve, keys of width four, hidden layers of width four.
pub type DemonstrationWeights = Weights<4, 4, 12, 4, 4>;

/// The type of a demonstration's term, at [`DEMONSTRATION_SCALE`].
pub type DemonstrationModel = Transformer<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>;

/// One, at [`DEMONSTRATION_SCALE`].
pub(super) const ONE: i64 = 1 << DEMONSTRATION_SCALE;

/// Where the token at a position is held.
const TOKEN: usize = 0;
/// Where the position is held.
const POSITION: usize = 4;
/// Where the token to output is held.
const OUTPUT: usize = 8;

/// A row of twelve with `ONE` at each of `entries`.
fn one_hot<const D: usize>(entries: &[usize]) -> [Integer; D] {
    std::array::from_fn(|entry| Integer::from(if entries.contains(&entry) { ONE } else { 0 }))
}

/// The rows `row(0)`, `row(1)`, … of a matrix.
pub(super) fn rows<const D: usize, const M: usize>(
    row: impl Fn(usize) -> Vec<usize>,
) -> [[Integer; D]; M] {
    std::array::from_fn(|index| one_hot(&row(index)))
}

/// The weights the demonstrations share, with the queries and keys given:
/// every token and position one-hot in its block, a value that is the
/// token block and an output projection that writes it into the output
/// block, a feed-forward layer that keeps the output block at one or
/// below, and an unembedding that reads the output block.
fn demonstration(query: [[Integer; 12]; 4], key: [[Integer; 12]; 4]) -> DemonstrationWeights {
    let value = rows(|entry| vec![TOKEN + entry]);
    let projection = std::array::from_fn(|entry| {
        std::array::from_fn(|unit| Integer::from(if entry == OUTPUT + unit { ONE } else { 0 }))
    });
    let capped = std::array::from_fn(|entry| {
        std::array::from_fn(|unit| Integer::from(if entry == OUTPUT + unit { -ONE } else { 0 }))
    });
    Weights {
        embedding: rows(|token| vec![TOKEN + token]),
        positions: rows(|position| vec![POSITION + position]),
        blocks: vec![BlockWeights {
            heads: vec![HeadWeights { query, key, value, output: projection }],
            feed_forward: FeedForwardWeights {
                hidden: rows(|unit| vec![OUTPUT + unit]),
                hidden_bias: std::array::from_fn(|_| Integer::from(-ONE)),
                output: capped,
                output_bias: std::array::from_fn(|_| Integer::zero()),
            },
        }],
        unembedding: rows(|token| vec![OUTPUT + token]),
    }
}

/// The key of every position is its own position, one-hot: key entry `k`
/// reads entry `POSITION + k`.
fn keys_by_position() -> [[Integer; 12]; 4] {
    rows(|entry| vec![POSITION + entry])
}

/// Reverses a sequence of four tokens: position `i` outputs the token at
/// position `3 − i`.
///
/// The query of position `i` is position `3 − i`, one-hot: query entry `k`
/// reads entry `POSITION + 3 − k`, which is `ONE` at position `3 − k`
/// only. The key of position `j` is `j`, one-hot. So position `i` scores
/// `ONE²` against position `3 − i` and zero against all others, selects it,
/// and receives its token in its output block. The attention depends on
/// the positions only, never on the tokens.
#[must_use]
pub fn reversal() -> DemonstrationWeights {
    demonstration(rows(|entry| vec![POSITION + 3 - entry]), keys_by_position())
}

/// Follows a pointer: position `i`, holding the token `t`, outputs the
/// token at position `t`. Tokens and positions are both counted 0 to 3.
///
/// The query of a position is its own token, one-hot: query entry `k` reads
/// entry `TOKEN + k`. The key of position `j` is `j`, one-hot. So a
/// position holding `t` scores `ONE²` against position `t` and zero
/// against all others, selects it, and receives its token. The attention
/// depends on the content: the same position attends elsewhere when its
/// token changes.
#[must_use]
pub fn indirection() -> DemonstrationWeights {
    demonstration(rows(|entry| vec![TOKEN + entry]), keys_by_position())
}

/// Repeats every third token: position `i` outputs the token two
/// positions before it, and the first two positions their own.
///
/// The query of position `i` is position `i − 2`, one-hot, and that of
/// the first two positions is their own: query entry `k` reads the
/// entries `POSITION + k` and `POSITION + k + 2` for `k` below 2, and
/// nothing above. The key of position `j` is `j`, one-hot. So position `i`
/// scores `ONE²` against the position it copies and zero against all
/// others, and never against a position after it: the model is the same
/// with the causal mask and without.
///
/// What the last position outputs is the token after the sequence of a
/// sequence that repeats every three tokens. Run one token after another,
/// so that every token it chooses is appended
/// ([`generation`](crate::components::model::generation)), the model
/// continues the last three tokens of its prompt for ever.
#[must_use]
pub fn period() -> DemonstrationWeights {
    let query =
        rows(
            |entry| {
                if entry < 2 { vec![POSITION + entry, POSITION + entry + 2] } else { Vec::new() }
            },
        );
    demonstration(query, keys_by_position())
}

/// A task with hand-written weights, as the command line names it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Demonstration {
    /// [`reversal`].
    Reversal,
    /// [`indirection`].
    Indirection,
    /// [`period`].
    Period,
}

named_option! {
    Demonstration: "demonstration" {
        Reversal => "reversal",
        Indirection => "indirection",
        Period => "period",
    }
}

impl Demonstration {
    /// The weights that do the task.
    #[must_use]
    pub fn weights(self) -> DemonstrationWeights {
        match self {
            Self::Reversal => reversal(),
            Self::Indirection => indirection(),
            Self::Period => period(),
        }
    }

    /// What the task makes of `tokens`, each below 4.
    ///
    /// # Panics
    ///
    /// Panics if a token is 4 or more: there is no position it names.
    #[must_use]
    pub fn task(self, tokens: &[Natural; 4]) -> [Natural; 4] {
        match self {
            Self::Reversal => std::array::from_fn(|position| tokens[3 - position].clone()),
            Self::Indirection => tokens.clone().map(|token| {
                let position = usize::try_from(&token).ok().filter(|&position| position < 4);
                tokens[position.expect("a token names one of the four positions")].clone()
            }),
            Self::Period => std::array::from_fn(|position| {
                tokens[if position < 2 { position } else { position - 2 }].clone()
            }),
        }
    }

    /// Every input of the task: the 256 sequences of four tokens below 4,
    /// in counting order.
    pub fn inputs() -> impl Iterator<Item = [Natural; 4]> {
        (0..256_u64).map(|number| {
            std::array::from_fn(|digit| Natural::from((number >> (2 * (3 - digit))) & 3))
        })
    }
}
