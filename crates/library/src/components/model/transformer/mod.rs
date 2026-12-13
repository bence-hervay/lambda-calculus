//! A transformer as one term: blocks of attention and feed-forward layers
//! between an embedding and an unembedding, from a sequence of tokens to
//! the token chosen at every position.
//!
//! All of a model's weights are one value, a [`Weights`], encoded as one
//! term ([`Transformer`]); the number of blocks is part of the value, not
//! of the type. [`forward_hard`](Transformers::forward_hard) applied to a
//! scale and to the weights is then a closed term from tokens to tokens,
//! and [`Library::link`](crate::Library::link) writes it as a pure lambda
//! term that names every definition once. [`Weights::forward`] computes
//! the same natively.
//!
//! A block is what its heads of attention add, added to what it was given,
//! then the feed-forward layer `W₂ relu(W₁ x + b₁) + b₂` added to that.
//! The heads are a list in the block's weights, so that the number of
//! heads is data, as the number of blocks is, and may differ from block
//! to block. There is no
//! softmax and no layer norm, for the reasons the
//! [attention group](super::attention) gives.
//! [`forward_causal_hard`](Transformers::forward_causal_hard) and
//! [`forward_causal_normalised`](Transformers::forward_causal_normalised)
//! mask the attention of every block, so that the token chosen at a
//! position does not depend on the tokens after it: what a decoder that
//! generates one token after another needs.
//!
//! [`reversal`], [`indirection`] and [`period`] are models whose weights
//! are written by hand, each checked on every input of its task under both
//! rules; the example `model_term` writes any of them as one closed term in
//! binary lambda calculus, alone or applied to tokens. [`neighbour_sum`]
//! is written by hand too, with two heads, for a task that one head of
//! hard attention cannot do. [`dense_weights`] draws the dense models the
//! laws below measure, for any width, bits and pattern, so that a
//! benchmark can build exactly the same model.
//!
//! ```
//! use lambda_library::components::model::transformer::{DEMONSTRATION_SCALE, reversal};
//! use lambda_library::{Natural, StandardLibrary};
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let store = library.store_mut();
//! // One closed term from four tokens to four tokens: the model with its
//! // weights.
//! let model = components
//!     .model
//!     .transformer
//!     .forward_hard::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>()
//!     .apply_to(DEMONSTRATION_SCALE as u64, store)
//!     .apply_to(reversal(), store);
//! let reversed = model.apply_to([3, 1, 2, 0].map(Natural::from), store);
//! let expected = [0, 2, 1, 3].map(Natural::from);
//! assert_eq!(reversed.reference(), Ok(&expected));
//! assert_eq!(library.evaluate(reversed.term(), Fuel::steps(100_000)), Ok(expected));
//! ```
//!
//! # Where the time goes
//!
//! [`PassCosts`] takes one forward pass apart: a part's beta-steps are
//! those the pass no longer takes when the part's result is handed to it
//! as a value, less those of the parts that only feed it. The pass computes
//! only what it uses, so a value row no position selects, or an entry a
//! weight of zero multiplies, costs nothing and is counted nowhere; the
//! parts add up to the total. On the default machine:
//!
#![doc = include_str!("parts.md")]
//!
//! In the reversal model most weights are zero, and a product whose first
//! operand is zero is decided without reading the second: what is counted
//! is mostly the walk over the entries and the sums. In the dense model
//! the seven products of a matrix with the sequence and the scores take 97
//! hundredths of the pass. Each is up to 512 products of two numbers, and
//! each of those costs between 180 and 300 beta-steps with its share of
//! the sum and of the rounding. The values cost less, as only the rows
//! some position selects are computed, and so does the output layer, whose
//! entries the rectifier has made zero in part; the scores, whose first
//! operands are computed keys rather than weights, and the hidden layer
//! and the unembedding, which read the sequence after a sum, cost most.
//! That is the cost of a dot product of fixed-point numbers, and the place
//! where a cheaper multiplication pays.
//!
//! With the [cache of keys and values](crate::components::model::cache),
//! the last step of the dense model reads only the new position: its
//! products of a matrix with one vector and its scores against the keys
//! kept again take nearly all of it, and the step costs between a sixth
//! and a seventh of the pass that reads the whole window.
//!
//! After a change to the machine or to a definition that moves the tables,
//! regenerate them and say why they moved:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table model-parts \
//!     > crates/library/src/components/model/transformer/parts.md
//! ```
//!
//! # Laws
//!
//! The laws of the group state these, each with its band; the counts
//! move whenever the arithmetic beneath them does, and the tables above
//! and the [closed forms](crate::cost::law) are generated, so what follows
//! gives the shapes and the ratios. On dense random weights of 4 bits, a
//! pass through a model in which every shape is `n` (tokens, positions,
//! widths) costs a band times `n³` from `n = 3` to 8: it is the sum of the
//! parts above, and each of the eight products among them is `n³`
//! products of two numbers. At its peak it keeps a band times `n²`
//! objects alive from `n = 5` to 8, the order of the number of weights.
//! At width 4, a pass costs a band times `b²` as the weights have `b`
//! bits from 14 to 20: a product adds its second operand once for every
//! signed digit of its first that is not zero, and a sum or a rounding
//! costs a few steps a bit. Those terms in `b` still weigh at these
//! sizes: the count per `b²` falls by about a seventh from 14 bits to 20.
//! The demonstrations with their block stacked `k` times cost exactly a
//! polynomial of degree 1 in `k` from `k = 2`, pinned among the closed
//! forms; a block of the indirection costs from 94 to 95 hundredths of
//! one of the reversal, depending on how many value rows the tokens
//! select.
//!
//! # The cheap wins
//!
//! A product of integers reads its first operand into signed digits and
//! adds the second once for every digit that is not zero, and does
//! nothing more when the first is zero. `integer_matrix_apply m` is the
//! [accumulator](crate::components::integer::accumulator)'s product: kept,
//! it has compiled every row of `m` once, each weight into the function of
//! its digits in base four, and it prepares every position once for all
//! the rows, which add it up in two's complement. Hence every matrix of
//! weights is compiled once for all the positions, and weights with few
//! digits make a model cheaper. On weights that are powers of two, a
//! dense model of width 8 costs about seven tenths of what it costs on
//! random weights of the same 4 bits, and about half at 8 bits. Written
//! out with a product of integers for every weight and entry, the weight
//! first, the model costs about two fifths more on powers of two and three
//! fifths more on random weights; with the entries first as well, another
//! three tenths on powers of two but only seven hundredths on random
//! weights, as the entries of that sequence have few more bits than the
//! weights. Tests pin these.
//!
//! What lost: composing the blocks when the term is built. It saves the
//! fold over the list of blocks at most 10 beta-steps a block, and taking
//! the record of weights apart 19 once, but makes the number of blocks
//! part of the term's type.

mod demonstration;
pub(in crate::components::model) mod dense;
pub(in crate::components::model) mod laws;
pub(in crate::components::model) mod native;
mod neighbours;
mod parts;
#[cfg(test)]
mod tests;
mod weights;

pub use self::demonstration::{
    DEMONSTRATION_SCALE, Demonstration, DemonstrationModel, DemonstrationWeights, indirection,
    period, reversal,
};
pub use self::dense::{DENSE_BITS, dense_tokens, dense_weights};
pub use self::native::SelectionRule;
pub use self::neighbours::{
    NeighbourSumModel, NeighbourSumWeights, neighbour_sum, neighbour_sum_task,
};
pub use self::parts::{Part, PartCost, PassCosts};
pub use self::weights::{
    Block, BlockWeights, FeedForward, FeedForwardWeights, Transformer, Weights,
};
use super::attention::native::Mask;
use super::attention::{Selection, selections, supplied};
use crate::component_group;
use crate::components::Naming;
use crate::number::{Integer, Natural};
use crate::reference::ReferenceOverflow;
use crate::reference::Specified;
use crate::reference::native::{curried, ternary};
use crate::typed::number::Binary;
use crate::typed::{Church, Fixed, Function3, Function4, Matrix, TermType, Vector};

component_group! {
    /// A transformer, from tokens to tokens.
    pub struct Transformers {
        family: "model",
        group: "transformer",
        names: Naming::Prefixed(&["model"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `model_feed_forward s layer sequence`: `W₂ relu(W₁ x + b₁) + b₂` for
    /// every position `x`.
    feed_forward[S = 4, D = 2, H = 2, T = 2] = "model_feed_forward":
        Function3<Church, FeedForward<S, D, H>, Matrix<Fixed<S>, T, D>, Matrix<Fixed<S>, T, D>>
        => ternary(|scale: u64, layer: FeedForwardWeights<D, H>, sequence: [[Integer; D]; T]| {
            native::feed_forward(scale, &layer, &sequence)
        });

    /// `model_block_with select s block sequence`: what the heads add to
    /// the sequence, then the feed-forward layer added to that.
    block_with[S = 4, T = 2, D = 2, K = 2, H = 2] = "model_block_with":
        Function4<
            Selection<S, T, K>,
            Church,
            Block<S, D, K, H>,
            Matrix<Fixed<S>, T, D>,
            Matrix<Fixed<S>, T, D>,
        >
        => curried(
            |select: <Selection<S, T, K> as TermType>::Value,
             scale: u64,
             block: BlockWeights<D, K, H>,
             sequence: [[Integer; D]; T]| {
                native::block(&supplied::<S, T, K>(select, scale), Mask::Unmasked, scale, &block, &sequence)
            },
        ),
        checked with selections;

    /// `model_forward_with select s weights tokens`: the token the model
    /// chooses at every position.
    forward_with[S = 4, V = 3, T = 2, D = 2, K = 2, H = 2] = "model_forward_with":
        Function4<
            Selection<S, T, K>,
            Church,
            Transformer<S, V, T, D, K, H>,
            Vector<Binary, T>,
            Vector<Binary, T>,
        >
        => curried(
            |select: <Selection<S, T, K> as TermType>::Value,
             scale: u64,
             weights: Weights<V, T, D, K, H>,
             tokens: [Natural; T]| {
                native::forward(&supplied::<S, T, K>(select, scale), Mask::Unmasked, scale, &weights, &tokens)
            },
        ),
        checked with selections;

    /// `model_forward_hard s weights tokens`: the model with the hard rule.
    forward_hard[S = 4, V = 3, T = 2, D = 2, K = 1, H = 2] = "model_forward_hard":
        Function3<Church, Transformer<S, V, T, D, K, H>, Vector<Binary, T>, Vector<Binary, T>>
        => ternary(|scale: u64, weights: Weights<V, T, D, K, H>, tokens: [Natural; T]| {
            forward(SelectionRule::Hard, Mask::Unmasked, scale, &weights, &tokens)
        });

    /// `model_forward_normalised s weights tokens`: the model with the
    /// normalised rule.
    forward_normalised[S = 4, V = 3, T = 2, D = 2, K = 1, H = 2] = "model_forward_normalised":
        Function3<Church, Transformer<S, V, T, D, K, H>, Vector<Binary, T>, Vector<Binary, T>>
        => ternary(|scale: u64, weights: Weights<V, T, D, K, H>, tokens: [Natural; T]| {
            forward(SelectionRule::Normalised, Mask::Unmasked, scale, &weights, &tokens)
        });

    /// `model_forward_causal_hard s weights tokens`: the model with the hard
    /// rule and the causal mask, the token at every position chosen from
    /// that position and the ones before it.
    forward_causal_hard[S = 4, V = 3, T = 3, D = 2, K = 1, H = 2] = "model_forward_causal_hard":
        Function3<Church, Transformer<S, V, T, D, K, H>, Vector<Binary, T>, Vector<Binary, T>>
        => ternary(|scale: u64, weights: Weights<V, T, D, K, H>, tokens: [Natural; T]| {
            forward(SelectionRule::Hard, Mask::Causal, scale, &weights, &tokens)
        });

    /// `model_forward_causal_normalised s weights tokens`: the model with
    /// the normalised rule and the causal mask.
    forward_causal_normalised[S = 4, V = 3, T = 3, D = 2, K = 1, H = 2] =
        "model_forward_causal_normalised":
        Function3<Church, Transformer<S, V, T, D, K, H>, Vector<Binary, T>, Vector<Binary, T>>
        => ternary(|scale: u64, weights: Weights<V, T, D, K, H>, tokens: [Natural; T]| {
            forward(SelectionRule::Normalised, Mask::Causal, scale, &weights, &tokens)
        });
}

impl Transformers {
    /// The model with the heads selecting by `rule`:
    /// [`forward_hard`](Self::forward_hard) or
    /// [`forward_normalised`](Self::forward_normalised).
    #[must_use]
    pub fn forward<
        const S: usize,
        const V: usize,
        const T: usize,
        const D: usize,
        const K: usize,
        const H: usize,
    >(
        self,
        rule: SelectionRule,
    ) -> Specified<
        Function3<Church, Transformer<S, V, T, D, K, H>, Vector<Binary, T>, Vector<Binary, T>>,
    > {
        match rule {
            SelectionRule::Hard => self.forward_hard(),
            SelectionRule::Normalised => self.forward_normalised(),
        }
    }

    /// The model with the heads selecting by `rule` under the causal mask:
    /// [`forward_causal_hard`](Self::forward_causal_hard) or
    /// [`forward_causal_normalised`](Self::forward_causal_normalised).
    #[must_use]
    pub fn forward_causal<
        const S: usize,
        const V: usize,
        const T: usize,
        const D: usize,
        const K: usize,
        const H: usize,
    >(
        self,
        rule: SelectionRule,
    ) -> Specified<
        Function3<Church, Transformer<S, V, T, D, K, H>, Vector<Binary, T>, Vector<Binary, T>>,
    > {
        match rule {
            SelectionRule::Hard => self.forward_causal_hard(),
            SelectionRule::Normalised => self.forward_causal_normalised(),
        }
    }
}

/// The whole model with one of the group's rules and a mask, natively.
fn forward<const V: usize, const T: usize, const D: usize, const K: usize, const H: usize>(
    rule: SelectionRule,
    mask: Mask,
    scale: u64,
    weights: &Weights<V, T, D, K, H>,
    tokens: &[Natural; T],
) -> Result<[Natural; T], ReferenceOverflow> {
    native::forward(&native::rule(rule, scale), mask, scale, weights, tokens)
}
