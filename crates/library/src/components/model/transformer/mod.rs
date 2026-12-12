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
//! A block is the head of attention added to what it was given, then the
//! feed-forward layer `W₂ relu(W₁ x + b₁) + b₂` added to that. There is no
//! softmax and no layer norm, for the reasons the
//! [attention group](super::attention) gives; the attention is not masked.
//!
//! [`reversal`] and [`indirection`] are models whose weights are written
//! by hand, each checked on every input of its task under both rules. The
//! example `model_term` writes either as one closed term in binary lambda
//! calculus, alone or applied to tokens.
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
//!     .forward_hard::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 1>()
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
//! One forward pass of the [reversal](reversal) model on the tokens
//! 3 1 2 0, with the hard rule, on the default machine ([`PassCosts`]: a
//! part's beta-steps are those the pass no longer takes when the part's
//! result is handed to it as a value, less those of the parts that only
//! feed it):
//!
#![doc = include_str!("parts.md")]
//!
//! The three projections and the unembedding, products of a matrix of
//! weights and a vector, take three quarters of the pass; the products of
//! queries and keys a sixteenth. Most weights of the demonstration are
//! zero, and a product whose first operand is zero is decided without
//! reading the second, so what is counted is mostly the walk over the
//! entries and the sums. After a change to the machine or to a definition
//! that moves the numbers, regenerate the table and say why they moved:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table model-parts \
//!     > crates/library/src/components/model/transformer/parts.md
//! ```
//!
//! What lost: composing the blocks when the term is built. It saves the
//! fold over the list of blocks at most 10 beta-steps a block, and taking
//! the record of weights apart 18 once, but makes the number of blocks
//! part of the term's type.

mod demonstration;
mod native;
mod parts;
#[cfg(test)]
mod tests;
mod weights;

pub use self::demonstration::{
    DEMONSTRATION_SCALE, Demonstration, DemonstrationModel, DemonstrationWeights, indirection,
    reversal,
};
pub use self::native::SelectionRule;
pub use self::parts::{Part, PartCost, PassCosts};
pub use self::weights::{
    Block, BlockWeights, FeedForward, FeedForwardWeights, Transformer, Weights,
};
use super::attention::{Selection, selections};
use crate::component_group;
use crate::components::Naming;
use crate::number::{Integer, Natural};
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
    }

    /// `model_feed_forward s layer sequence`: `W₂ relu(W₁ x + b₁) + b₂` for
    /// every position `x`.
    feed_forward[S = 4, D = 2, H = 2, T = 2] = "model_feed_forward":
        Function3<Church, FeedForward<S, D, H>, Matrix<Fixed<S>, T, D>, Matrix<Fixed<S>, T, D>>
        => ternary(|scale: u64, layer: FeedForwardWeights<D, H>, sequence: [[Integer; D]; T]| {
            native::feed_forward(scale, &layer, &sequence)
        });

    /// `model_block_with select s block sequence`: the head's selections
    /// added to the sequence, then the feed-forward layer added to that.
    block_with[S = 4, T = 2, D = 2, K = 1, H = 2] = "model_block_with":
        Function4<
            Selection<S, T, D>,
            Church,
            Block<S, D, K, H>,
            Matrix<Fixed<S>, T, D>,
            Matrix<Fixed<S>, T, D>,
        >
        => curried(
            |select: <Selection<S, T, D> as TermType>::Value,
             scale: u64,
             block: BlockWeights<D, K, H>,
             sequence: [[Integer; D]; T]| {
                native::block(&rule::<S, T, D>(select, scale), scale, &block, &sequence)
            },
        ),
        checked with selections;

    /// `model_forward_with select s weights tokens`: the token the model
    /// chooses at every position.
    forward_with[S = 4, V = 3, T = 2, D = 2, K = 1, H = 2] = "model_forward_with":
        Function4<
            Selection<S, T, D>,
            Church,
            Transformer<S, V, T, D, K, H>,
            Vector<Binary, T>,
            Vector<Binary, T>,
        >
        => curried(
            |select: <Selection<S, T, D> as TermType>::Value,
             scale: u64,
             weights: Weights<V, T, D, K, H>,
             tokens: [Natural; T]| {
                native::forward(&rule::<S, T, D>(select, scale), scale, &weights, &tokens)
            },
        ),
        checked with selections;

    /// `model_forward_hard s weights tokens`: the model with the hard rule.
    forward_hard[S = 4, V = 3, T = 2, D = 2, K = 1, H = 2] = "model_forward_hard":
        Function3<Church, Transformer<S, V, T, D, K, H>, Vector<Binary, T>, Vector<Binary, T>>
        => ternary(|scale: u64, weights: Weights<V, T, D, K, H>, tokens: [Natural; T]| {
            native::forward(&native::rule(SelectionRule::Hard, scale), scale, &weights, &tokens)
        });

    /// `model_forward_normalised s weights tokens`: the model with the
    /// normalised rule.
    forward_normalised[S = 4, V = 3, T = 2, D = 2, K = 1, H = 2] = "model_forward_normalised":
        Function3<Church, Transformer<S, V, T, D, K, H>, Vector<Binary, T>, Vector<Binary, T>>
        => ternary(|scale: u64, weights: Weights<V, T, D, K, H>, tokens: [Natural; T]| {
            native::forward(&native::rule(SelectionRule::Normalised, scale), scale, &weights, &tokens)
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
}

/// A rule handed to a component as an argument, as a native function.
fn rule<const S: usize, const T: usize, const D: usize>(
    select: <Selection<S, T, D> as TermType>::Value,
    scale: u64,
) -> impl native::Rule<T, D> {
    move |scores: &[Integer; T], values: &[[Integer; D]; T]| {
        select(scale)?(scores.clone())?(values.clone())
    }
}
