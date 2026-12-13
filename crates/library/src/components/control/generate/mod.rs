//! Generation: the loop of a language model as one term, whose reduction
//! is the whole run.
//!
//! A model is a step and a choice. The step takes the model's state and a
//! token and gives the next state and the scores of every token; the
//! choice picks a token from the scores. `generate_tokens force step
//! choose count end state token` feeds `token` to the step, puts out the
//! token the choice picks and feeds that in turn, until it has put out
//! `count` tokens, or put out `end` if that is some token. `force` forces
//! the state at the start of every round, so that the loop holds one state
//! however long it runs, and the tokens come out as a list made as it is
//! read. What the loop costs a token beside its step and its choice, and
//! what it keeps, are laws of the group.
//!
//! In a staged run the loop is the component [`Generate`], the top of a
//! model's hierarchy: its native definition applies the model's step and
//! its choice through the evaluator, round after round, so that a run
//! reduces the whole loop as its term, computes it natively, compares the
//! two, or descends into it and stages every step and every choice as its
//! policy says, and a journal of the run holds the loop's application with
//! every step's and every choice's below it. A model says what its loop is
//! made of by [`Generation`]: its step and its choice as components, its
//! constants, held once and handed to every step, and the definition of
//! its loop in the library, `generate_tokens` applied to the force of its
//! state, its step with its constants and its choice.

mod checks;
mod component;
mod laws;
#[cfg(test)]
mod tests;
pub(super) mod tiny;

pub use self::component::{Generate, Generation, HeldArgument};
use crate::component_group;
use crate::components::Naming;
use crate::components::text::token::TokenId;
use crate::number::Natural;
use crate::reference::ReferenceOverflow;
use crate::reference::native::curried;
use crate::typed::number::Binary;
use crate::typed::{
    Force, Function, Function2, Function5, List, NativeFunction, Optional, Pair, TermType, Token,
};

/// The meaning of `generate_tokens force step choose count end state
/// token`: the loop, run natively.
fn generated<S: TermType, P: TermType>(
    (): (),
    step: NativeFunction<S, Function<Token, Pair<S, P>>>,
    choose: NativeFunction<P, Token>,
    count: Natural,
    end: Option<TokenId>,
    mut state: S::Value,
    mut token: TokenId,
) -> Result<Vec<TokenId>, ReferenceOverflow> {
    // A count past a u64 is more rounds than any run makes.
    let rounds = u64::try_from(&count).unwrap_or(u64::MAX);
    let mut tokens = Vec::new();
    for _ in 0..rounds {
        let (next, scores) = step(state)?(token)?;
        let chosen = choose(scores)?;
        tokens.push(chosen);
        if end == Some(chosen) {
            break;
        }
        (state, token) = (next, chosen);
    }
    Ok(tokens)
}

component_group! {
    /// The loop of a language model.
    pub struct Generations {
        family: "control",
        group: "generate",
        names: Naming::Prefixed(&["generate"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `generate_tokens force step choose count end state token`: the
    /// tokens a model of states `S` and scores `P` generates from `state`
    /// and `token`, `count` of them or fewer if the last is `end`.
    tokens<S = Binary, P = Binary> = "generate_tokens"
        : Function2<
            Force<S>,
            Function2<S, Token, Pair<S, P>>,
            Function5<Function<P, Token>, Binary, Optional<Token>, S, Token, List<Token>>,
        >
        => curried(generated::<S, P>),
        checked with checks::runs;
}
