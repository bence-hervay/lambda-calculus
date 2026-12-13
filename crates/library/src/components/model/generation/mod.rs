//! Generating one token after another: a model run on a window of its
//! last tokens, the token it chooses appended, and the window shifted.
//!
//! A model of `T` positions reads exactly `T` tokens. A step of
//! [`generate_step`](Generation::generate_step) cuts the window to its
//! last `T` tokens, pads it to `T` with a token of the caller's choice,
//! runs the model, and appends the token it chooses at the last real
//! position; the window keeps its last `T` tokens, so that once it is full
//! it shifts by one a step. [`generate`](Generation::generate) runs as many
//! steps as a Church numeral says from a prompt, and gives the last window.
//! The model is an argument, a forward pass applied to its scale
//! ([`ForwardPass`]); with the causal mask
//! ([`generate_hard`](Generation::generate_hard),
//! [`generate_normalised`](Generation::generate_normalised)) nothing a
//! real position computes depends on the padding. Laziness does the rest:
//! only the output at the last real position is read, so the padded
//! positions are never embedded and the pad is never looked at, which a
//! test checks with a pad that has no normal form. `T` is never a numeral:
//! the positional rows of the weights are what the window is counted by.
//!
//! The steps run on the control family's
//! [`loop_repeat_strict`](crate::Loops::loop_repeat_strict), which
//! evaluates the window in full, every token to its last digit, before the
//! next step reads it. A step then leaves the window behind and nothing
//! else, and what is alive at once does not grow with the steps.
//!
//! [`period`](crate::components::model::transformer::period) is a model
//! with weights by hand whose generation needs the loop to be right: the
//! token it chooses depends on where the last real position is and on
//! which tokens the window has shifted out. It is checked against the
//! native loop, [`Weights::generate`], from every prompt.
//!
//! ```
//! use lambda_library::components::model::transformer::{DEMONSTRATION_SCALE, period};
//! use lambda_library::{Natural, StandardLibrary};
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let tokens = |numbers: &[u64]| numbers.iter().copied().map(Natural::from).collect::<Vec<_>>();
//! let store = library.store_mut();
//! // Five tokens after 2 1 3, with the pad 0: 2 1 3 2 1 3 2 1, of which the
//! // window keeps the last four.
//! let generated = components
//!     .model
//!     .generation
//!     .generate_hard::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>()
//!     .apply_to(DEMONSTRATION_SCALE as u64, store)
//!     .apply_to(period(), store)
//!     .apply_to(Natural::from(0_u64), store)
//!     .apply_to(5, store)
//!     .apply_to(tokens(&[2, 1, 3]), store);
//! assert_eq!(generated.reference(), Ok(&tokens(&[1, 3, 2, 1])));
//! assert_eq!(library.evaluate(generated.term(), Fuel::steps(1_000_000)), Ok(tokens(&[1, 3, 2, 1])));
//! ```
//!
//! # Laws
//!
//! A [step](Generation::generate_step) of a dense model of width `n` costs
//! a band times `n³`: the keys and the values of every position are
//! computed again, while the queries, the heads' output, the feed-forward
//! layer and the unembedding are computed at the last position only, as
//! nothing else is read. At width 8 a step costs 29 hundredths of the
//! whole pass of the causal model, which costs nine tenths of the unmasked
//! one. `n` steps of the period model from a window of one token are
//! exactly `n` steps, each about 55 hundredths of a whole pass. At its
//! peak the strict loop holds about two thousand objects whatever the
//! number of steps. The laws of the group state these with their bands.
//!
//! # Sharing
//!
//! The cache of keys and values is the sharing this leaves to the [cache
//! group](crate::components::model::cache).
//! While the window grows, a step computes again the keys and the values
//! of every position the step before computed: under the causal mask they
//! depend only on the tokens up to them, which have not changed. A cache
//! would keep them, and a step would cost the new position's projections,
//! scores and feed-forward layer, of degree two in the width rather than
//! three, and the cache group's generation does that. The term computes them again because every step builds its
//! window as a new list, and the machine shares closed subterms, never two
//! values computed at different times. Once the window is full it shifts,
//! every token moves to a position with another positional row, and
//! nothing computed before still holds: with absolute positions and a
//! sliding window there is nothing to cache, and a step costs what the
//! law says. The cache group's generation stops at the last position
//! instead. The other item is the weights. The forward pass is applied
//! to them once for the whole generation, and keeps what grows with the
//! vocabulary and not with the other weights, the trie of the embedding;
//! a test checks that this saves work that grows with the steps. Every
//! pass compiles the rows of its matrices again, on purpose: kept, they
//! would hold close to thirty objects of the heap a weight, many times
//! what the weights take in the term, which a model of many weights cannot
//! afford.
//!
//! What lost: the lazy [`loop_repeat`](crate::Loops::loop_repeat), which
//! costs about a hundredth less work but evaluates no window until the
//! last is read, so that every step waits on the one before and the peak
//! grows by about 245 objects a step; and running the
//! model on the window unpadded, which the term allows, as every walk
//! stops at the shorter list, but which leaves the type of the forward
//! pass and saves nothing, as the padded positions are never computed.

mod laws;
pub(in crate::components::model) mod native;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::model::transformer::SelectionRule;
use crate::components::model::transformer::{Transformer, Transformers, Weights};
use crate::components::{ComponentGroup, Naming};
use crate::library::Library;
use crate::number::Natural;
use crate::reference::native::curried;
use crate::reference::{ReferenceOverflow, Sampled, Specified, Supply};
use crate::typed::number::Binary;
use crate::typed::{Church, Function2, Function4, Function5, List, TermType, Vector};

/// A model applied to its scale, as [`generate`](Generation::generate)
/// takes it: from its weights and a sequence of `T` tokens to the token it
/// chooses at every position.
pub type ForwardPass<
    const S: usize,
    const V: usize,
    const T: usize,
    const D: usize,
    const K: usize,
    const H: usize,
> = Function2<Transformer<S, V, T, D, K, H>, Vector<Binary, T>, Vector<Binary, T>>;

/// Generation with a rule of selection chosen, as
/// [`generate_hard`](Generation::generate_hard) and
/// [`generate_normalised`](Generation::generate_normalised) are: from the
/// scale, the weights, the pad, the number of steps and the prompt to the
/// last window.
pub type Generator<
    const S: usize,
    const V: usize,
    const T: usize,
    const D: usize,
    const K: usize,
    const H: usize,
> = Function5<Church, Transformer<S, V, T, D, K, H>, Binary, Church, List<Binary>, List<Binary>>;

component_group! {
    /// A model generating one token after another.
    pub struct Generation {
        family: "model",
        group: "generation",
        names: Naming::Prefixed(&["model"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `model_generate_step forward weights pad window`: the window with
    /// the token `forward` chooses after it appended, its last `T` tokens
    /// kept.
    generate_step[S = 4, V = 3, T = 3, D = 2, K = 1, H = 2] = "model_generate_step":
        Function4<
            ForwardPass<S, V, T, D, K, H>,
            Transformer<S, V, T, D, K, H>,
            Binary,
            List<Binary>,
            List<Binary>,
        >
        => curried(
            |forward: <ForwardPass<S, V, T, D, K, H> as TermType>::Value,
             weights: Weights<V, T, D, K, H>,
             pad: Natural,
             window: Vec<Natural>| {
                native::step(&supplied::<S, V, T, D, K, H>(&forward, &weights), &pad, &window)
            },
        ),
        checked with models;

    /// `model_generate forward weights pad steps prompt`: the window after
    /// `steps` steps from the last `T` tokens of the prompt.
    generate[S = 4, V = 3, T = 3, D = 2, K = 1, H = 2] = "model_generate":
        Function5<
            ForwardPass<S, V, T, D, K, H>,
            Transformer<S, V, T, D, K, H>,
            Binary,
            Church,
            List<Binary>,
            List<Binary>,
        >
        => curried(
            |forward: <ForwardPass<S, V, T, D, K, H> as TermType>::Value,
             weights: Weights<V, T, D, K, H>,
             pad: Natural,
             steps: u64,
             prompt: Vec<Natural>| {
                native::generate(&supplied::<S, V, T, D, K, H>(&forward, &weights), &pad, steps, &prompt)
            },
        ),
        checked with models;

    /// `model_generate_hard s weights pad steps prompt`: generation with
    /// the hard rule under the causal mask.
    generate_hard[S = 4, V = 3, T = 3, D = 2, K = 1, H = 2] = "model_generate_hard":
        Generator<S, V, T, D, K, H>
        => curried(
            |scale: u64, weights: Weights<V, T, D, K, H>, pad: Natural, steps: u64, prompt: Vec<Natural>| {
                let forward = native::causal(SelectionRule::Hard, scale, &weights);
                native::generate(&forward, &pad, steps, &prompt)
            },
        ),
        checked with scaled_models;

    /// `model_generate_normalised s weights pad steps prompt`: generation
    /// with the normalised rule under the causal mask.
    generate_normalised[S = 4, V = 3, T = 3, D = 2, K = 1, H = 2] = "model_generate_normalised":
        Generator<S, V, T, D, K, H>
        => curried(
            |scale: u64, weights: Weights<V, T, D, K, H>, pad: Natural, steps: u64, prompt: Vec<Natural>| {
                let forward = native::causal(SelectionRule::Normalised, scale, &weights);
                native::generate(&forward, &pad, steps, &prompt)
            },
        ),
        checked with scaled_models;
}

impl Generation {
    /// Generation with the heads selecting by `rule` under the causal
    /// mask: [`generate_hard`](Self::generate_hard) or
    /// [`generate_normalised`](Self::generate_normalised).
    #[must_use]
    pub fn generate_with_rule<
        const S: usize,
        const V: usize,
        const T: usize,
        const D: usize,
        const K: usize,
        const H: usize,
    >(
        self,
        rule: SelectionRule,
    ) -> Specified<Generator<S, V, T, D, K, H>> {
        match rule {
            SelectionRule::Hard => self.generate_hard(),
            SelectionRule::Normalised => self.generate_normalised(),
        }
    }
}

/// A forward pass handed to a component as an argument, with its weights,
/// as a native function of the tokens.
fn supplied<
    'a,
    const S: usize,
    const V: usize,
    const T: usize,
    const D: usize,
    const K: usize,
    const H: usize,
>(
    forward: &'a <ForwardPass<S, V, T, D, K, H> as TermType>::Value,
    weights: &'a Weights<V, T, D, K, H>,
) -> impl Fn([Natural; T]) -> Result<[Natural; T], ReferenceOverflow> + 'a {
    move |tokens| forward(weights.clone())?(tokens)
}

/// The arguments [`generate_step`](Generation::generate_step) and
/// [`generate`](Generation::generate) are checked with ahead of the window
/// or the steps and the prompt: the model under the causal mask with
/// either rule at scale 4, every sample of its weights, and the pad 5, a
/// token outside the vocabulary. The forward passes are checked on their
/// own, on every sample of their arguments; here it is the loop that is.
fn models(
    library: &mut Library,
) -> Supply<(Specified<ForwardPass<4, 3, 3, 2, 1, 2>>, Specified<Model>, Specified<Binary>)> {
    let transformers = Transformers::bind(library)?;
    let store = library.store_mut();
    let models = Model::samples(store);
    let pad = Specified::value(Natural::from(5_u64), store);
    let mut supplied = Vec::new();
    for rule in SelectionRule::ALL {
        let forward = transformers.forward_causal::<4, 3, 3, 2, 1, 2>(rule).apply_to(4, store);
        for model in &models {
            supplied.push((forward.clone(), model.clone(), pad.clone()));
        }
    }
    Ok(supplied)
}

/// The arguments [`generate_hard`](Generation::generate_hard) and
/// [`generate_normalised`](Generation::generate_normalised) are checked
/// with ahead of the steps and the prompt: the scales 2 and 4, every
/// sample of the weights, and the pad 5.
fn scaled_models(
    library: &mut Library,
) -> Supply<(Specified<Church>, Specified<Model>, Specified<Binary>)> {
    let store = library.store_mut();
    let models = Model::samples(store);
    let pad = Specified::value(Natural::from(5_u64), store);
    let mut supplied = Vec::new();
    for scale in [2, 4] {
        let scale = Specified::value(scale, store);
        for model in &models {
            supplied.push((scale.clone(), model.clone(), pad.clone()));
        }
    }
    Ok(supplied)
}

/// The model the group's components are checked on.
type Model = Transformer<4, 3, 3, 2, 1, 2>;
