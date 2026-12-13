//! The loop as a component of a staged run: the top of a model's
//! hierarchy, whose children are its steps and its choices.

use std::marker::PhantomData;

use crate::components::text::token::TokenId;
use crate::encoding::Encoding;
use crate::evaluation::{Argument, Built, Component, Constant, Evaluator, Held, HeldTerm, Passed};
use crate::typed::number::Binary;
use crate::typed::{List, Optional, Pair, TermType, Token};

/// An argument held for a whole run, which a loop hands to every round: a
/// [`Constant`] or a [`Built`] term, passed by reference.
pub trait HeldArgument: Argument {
    /// What was passed, passed again for a shorter while.
    fn again<'b>(passed: &'b Self::Passed<'_>) -> Self::Passed<'b>;
}

impl<M: Encoding> HeldArgument for Constant<M> {
    fn again<'b>(passed: &'b &Held<M::Value>) -> &'b Held<M::Value> {
        passed
    }
}

impl<V: 'static, T: TermType + 'static> HeldArgument for Built<V, T> {
    fn again<'b>(passed: &'b &HeldTerm<V, T>) -> &'b HeldTerm<V, T> {
        passed
    }
}

/// A model as [`Generate`] runs it: its step and its choice as components,
/// and the definition of its loop in the library.
pub trait Generation: 'static {
    /// The name of the definition of the model's loop in the library,
    /// `λconstants. generate_tokens force (step constants) choose` with the
    /// force of its state and the terms of its [`Step`](Self::Step) and
    /// its [`Choice`](Self::Choice).
    const NAME: &'static str;
    /// The model's constants, its weights: held for the whole run and
    /// handed to every step.
    type Constants: HeldArgument;
    /// The model's state from one step to the next.
    type State: Encoding;
    /// The scores a step gives, which the choice picks a token from.
    type Scores: Encoding;
    /// The step: from the constants, the state and a token, the next state
    /// and the scores.
    type Step: Component<
            Arguments = (Self::Constants, Self::State, Token),
            Result = Pair<Self::State, Self::Scores>,
        >;
    /// The choice: a token from the scores.
    type Choice: Component<Arguments = (Self::Scores,), Result = Token>;
}

/// The loop of the model `G`, applied as `loop constants count end state
/// token`: the tokens the model generates from `state` and `token`,
/// `count` of them or fewer if the last is `end`, as `generate_tokens`
/// makes them. Its native definition applies the step and the choice
/// through the evaluator, round after round, and ends every round as a
/// step of the run.
pub struct Generate<G>(PhantomData<G>);

impl<G: Generation> Component for Generate<G> {
    const NAME: &'static str = G::NAME;
    type Arguments = (G::Constants, Binary, Optional<Token>, G::State, Token);
    type Result = List<Token>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (constants, count, end, state, token): Passed<'_, Self>,
    ) -> Result<Vec<TokenId>, E::Error> {
        // A count past a u64 is more rounds than any run makes.
        let rounds = u64::try_from(count).unwrap_or(u64::MAX);
        let mut tokens = Vec::new();
        let (mut state, mut token) = (state.clone(), *token);
        for _ in 0..rounds {
            let constants = G::Constants::again(&constants);
            let (next, scores) = evaluator.apply::<G::Step>((constants, &state, &token))?;
            let chosen = evaluator.apply::<G::Choice>((&scores,))?;
            evaluator.finish_step();
            tokens.push(chosen);
            if *end == Some(chosen) {
                break;
            }
            (state, token) = (next, chosen);
        }
        Ok(tokens)
    }
}
