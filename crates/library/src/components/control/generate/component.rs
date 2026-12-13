//! The loop as a component of a staged run: the top of a model's
//! hierarchy, whose children are its steps and its choices.

use std::marker::PhantomData;

use super::{Placed, Window, WindowRequest, WindowRun, next, placed, windowed};
use crate::components::text::token::TokenId;
use crate::encoding::Encoding;
use crate::evaluation::{Argument, Built, Component, Constant, Evaluator, Held, HeldTerm, Passed};
use crate::number::Natural;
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

/// `generate_window_place size place token`: where a token goes in the
/// window of a loop, and what a roll feeds again first.
pub struct WindowPlace;

impl Component for WindowPlace {
    const NAME: &'static str = "generate_window_place";
    type Arguments = (Pair<Binary, Binary>, Pair<Binary, List<Token>>, Token);
    type Result = Pair<Optional<List<Token>>, Pair<Binary, List<Token>>>;

    fn native<E: Evaluator>(
        _: &mut E,
        (size, window, token): Passed<'_, Self>,
    ) -> Result<Placed, E::Error> {
        Ok(placed(size, window, *token))
    }
}

/// `generate_window_next end count chosen`: whether a chosen token is put
/// out, and how many are left after it.
pub struct WindowNext;

impl Component for WindowNext {
    const NAME: &'static str = "generate_window_next";
    type Arguments = (Optional<Token>, Binary, Token);
    type Result = Optional<Binary>;

    fn native<E: Evaluator>(
        _: &mut E,
        (end, count, chosen): Passed<'_, Self>,
    ) -> Result<Option<Natural>, E::Error> {
        Ok(next(*end, count, *chosen))
    }
}

/// A model as [`GenerateWindow`] runs it: a [`Generation`] whose loop with
/// a rolling window is a definition of the library too.
pub trait WindowedGeneration: Generation {
    /// The name of the definition of the model's loop with a rolling
    /// window, `λconstants. generate_window force (step constants)
    /// choose`.
    const WINDOWED: &'static str;
}

/// The loop of the model `G` with a rolling window, applied as `loop
/// constants empty count end size prompt`: the tokens the model generates
/// after `prompt`, as `generate_window` makes them. Its native definition
/// applies the step, the choice, [`WindowPlace`] and [`WindowNext`]
/// through the evaluator, and ends every step of the model as a step of
/// the run: every token fed, again after a roll or for the first time.
pub struct GenerateWindow<G>(PhantomData<G>);

impl<G: WindowedGeneration> Component for GenerateWindow<G> {
    const NAME: &'static str = G::WINDOWED;
    type Arguments =
        (G::Constants, G::State, Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>);
    type Result = List<Token>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (constants, empty, count, end, size, prompt): Passed<'_, Self>,
    ) -> Result<Vec<TokenId>, E::Error> {
        let request = WindowRequest { empty, count, end: *end, size, prompt };
        windowed(&mut Evaluated::<G, E> { evaluator, constants }, &request)
    }
}

/// The model `G` run part by part through an evaluator.
struct Evaluated<'r, 'c, G: Generation, E> {
    evaluator: &'r mut E,
    constants: <G::Constants as Argument>::Passed<'c>,
}

impl<G: Generation, E: Evaluator> WindowRun for Evaluated<'_, '_, G, E> {
    type State = <G::State as TermType>::Value;
    type Scores = <G::Scores as TermType>::Value;
    type Error = E::Error;

    fn step(
        &mut self,
        state: &Self::State,
        token: TokenId,
    ) -> Result<(Self::State, Self::Scores), E::Error> {
        let constants = G::Constants::again(&self.constants);
        self.evaluator.apply::<G::Step>((constants, state, &token))
    }

    fn choose(&mut self, scores: &Self::Scores) -> Result<TokenId, E::Error> {
        self.evaluator.apply::<G::Choice>((scores,))
    }

    fn place(
        &mut self,
        size: &(Natural, Natural),
        window: &Window,
        token: TokenId,
    ) -> Result<Placed, E::Error> {
        self.evaluator.apply::<WindowPlace>((size, window, &token))
    }

    fn next(
        &mut self,
        end: Option<TokenId>,
        count: &Natural,
        chosen: TokenId,
    ) -> Result<Option<Natural>, E::Error> {
        self.evaluator.apply::<WindowNext>((&end, count, &chosen))
    }

    fn finish_step(&mut self) {
        self.evaluator.finish_step();
    }
}
