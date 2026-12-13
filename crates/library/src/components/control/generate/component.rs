//! The loop as a component of a staged run: the top of a model's
//! hierarchy, whose children are its steps and its choices.

use std::marker::PhantomData;

use super::{Placed, Window, WindowRequest, WindowRun, next, placed, windowed};
use crate::components::text::token::TokenId;
use crate::encoding::Encoding;
use crate::evaluation::{
    Argument, Built, Component, Constant, Evaluator, Held, HeldName, HeldTerm, Kept, Log, Passed,
};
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

/// A model as [`GenerateWindow`] runs it: a step that reads the log of
/// what every position of the window added and gives what the next adds,
/// a choice, and the definition of its loop in the library.
pub trait WindowedGeneration: 'static {
    /// The name of the definition of the model's loop with a rolling
    /// window, `λconstants. generate_window force (step constants)
    /// choose` with the force of an entry of its log and the terms of its
    /// [`Step`](Self::Step) and its [`Choice`](Self::Choice).
    const WINDOWED: &'static str;
    /// The model's constants, its weights: held for the whole run and
    /// handed to every step.
    type Constants: HeldArgument;
    /// What a step adds to the model's log: the entry of its position.
    type Entry: Encoding;
    /// The scores a step gives, which the choice picks a token from.
    type Scores: Encoding;
    /// The step: from the constants, the log and a token, the entry of the
    /// token's position and the scores.
    type Step: Component<
            Arguments = (Self::Constants, Log<Self::Entry>, Token),
            Result = Pair<Self::Entry, Self::Scores>,
        >;
    /// The choice: a token from the scores.
    type Choice: Component<Arguments = (Self::Scores,), Result = Token>;
}

/// A model as [`GenerateWindowDrawn`] runs it: a [`WindowedGeneration`]
/// whose tokens are drawn at random from its scores, by a draw that takes
/// a table held for the run and the state of a generator.
pub trait SampledGeneration: WindowedGeneration {
    /// The name of the definition of the model's drawn loop,
    /// `λconstants table. generate_window_drawn force (step constants)
    /// (draw table)`.
    const DRAWN: &'static str;
    /// What the draw takes beside the scores: held for the whole run.
    type Table: HeldArgument;
    /// The draw: from the table, the scores and the generator's state, the
    /// index of a token and the generator's state after.
    type Draw: Component<Arguments = (Self::Table, Self::Scores, Binary), Result = Pair<Binary, Binary>>;
}

/// The loop of the model `G` with a rolling window, applied as `loop
/// constants count end size prompt`: the tokens the model generates after
/// `prompt`, as `generate_window` makes them. Its native definition
/// applies the step, the choice, [`WindowPlace`] and [`WindowNext`]
/// through the evaluator, the log [`Kept`] under the loop's name followed
/// by `log` (`model_llama_window log`), and ends every step of the model
/// as a step of the run: every token fed, again after a roll or for the
/// first time.
pub struct GenerateWindow<G>(PhantomData<G>);

impl<G: WindowedGeneration> Component for GenerateWindow<G> {
    const NAME: &'static str = G::WINDOWED;
    type Arguments = (G::Constants, Binary, Optional<Token>, Pair<Binary, Binary>, List<Token>);
    type Result = List<Token>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (constants, count, end, size, prompt): Passed<'_, Self>,
    ) -> Result<Vec<TokenId>, E::Error> {
        let log = HeldName::new(format!("{} log", Self::NAME));
        let seed = Natural::zero();
        let request = WindowRequest { log, seed: &seed, count, end: *end, size, prompt };
        let mut run = Evaluated::<G, E, Chosen> { evaluator, constants, picking: Chosen };
        windowed(&mut run, &request)
    }
}

/// The drawn loop of the model `G` with a rolling window, applied as
/// `loop constants table seed count end size prompt`: the tokens the model
/// generates after `prompt`, as `generate_window_drawn` makes them with
/// the draw of `table`, the generator's state `seed` at first. Its native
/// definition is [`GenerateWindow`]'s with the draw in place of the
/// choice.
pub struct GenerateWindowDrawn<G>(PhantomData<G>);

impl<G: SampledGeneration> Component for GenerateWindowDrawn<G> {
    const NAME: &'static str = G::DRAWN;
    type Arguments = (
        G::Constants,
        G::Table,
        Binary,
        Binary,
        Optional<Token>,
        Pair<Binary, Binary>,
        List<Token>,
    );
    type Result = List<Token>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (constants, table, seed, count, end, size, prompt): Passed<'_, Self>,
    ) -> Result<Vec<TokenId>, E::Error> {
        let log = HeldName::new(format!("{} log", Self::NAME));
        let request = WindowRequest { log, seed, count, end: *end, size, prompt };
        let picking = Drawn::<G> { table };
        windowed(&mut Evaluated::<G, E, Drawn<'_, G>> { evaluator, constants, picking }, &request)
    }
}

/// How a loop run through an evaluator picks a token from the scores of
/// the model `G`.
trait Picking<G: WindowedGeneration> {
    /// The token picked from `scores` with the generator's state
    /// `generator`, and the state after.
    fn pick<E: Evaluator>(
        &self,
        evaluator: &mut E,
        scores: &<G::Scores as TermType>::Value,
        generator: &Natural,
    ) -> Result<(TokenId, Natural), E::Error>;
}

/// The model's choice, which leaves the generator as it is.
struct Chosen;

impl<G: WindowedGeneration> Picking<G> for Chosen {
    fn pick<E: Evaluator>(
        &self,
        evaluator: &mut E,
        scores: &<G::Scores as TermType>::Value,
        generator: &Natural,
    ) -> Result<(TokenId, Natural), E::Error> {
        let chosen = evaluator.apply::<G::Choice>((scores,))?;
        Ok((chosen, generator.clone()))
    }
}

/// The model's draw, with its table.
struct Drawn<'t, G: SampledGeneration> {
    table: <G::Table as Argument>::Passed<'t>,
}

impl<G: SampledGeneration> Picking<G> for Drawn<'_, G> {
    /// # Panics
    ///
    /// Panics if the draw gives an index past the tokens, which a draw
    /// among the scores never does.
    fn pick<E: Evaluator>(
        &self,
        evaluator: &mut E,
        scores: &<G::Scores as TermType>::Value,
        generator: &Natural,
    ) -> Result<(TokenId, Natural), E::Error> {
        let table = G::Table::again(&self.table);
        let (index, after) = evaluator.apply::<G::Draw>((table, scores, generator))?;
        let drawn = u32::try_from(&index)
            .unwrap_or_else(|_| panic!("a draw gives the index of a token, not {index:?}"));
        Ok((TokenId::new(drawn), after))
    }
}

/// The model `G` run part by part through an evaluator, its tokens picked
/// by `P`.
struct Evaluated<'r, 'c, G: WindowedGeneration, E, P> {
    evaluator: &'r mut E,
    constants: <G::Constants as Argument>::Passed<'c>,
    picking: P,
}

impl<G: WindowedGeneration, E: Evaluator, P: Picking<G>> WindowRun for Evaluated<'_, '_, G, E, P> {
    type Entry = <G::Entry as TermType>::Value;
    type Scores = <G::Scores as TermType>::Value;
    type Error = E::Error;

    fn step(
        &mut self,
        log: &Kept<Self::Entry>,
        token: TokenId,
    ) -> Result<(Self::Entry, Self::Scores), E::Error> {
        let constants = G::Constants::again(&self.constants);
        self.evaluator.apply::<G::Step>((constants, log, &token))
    }

    fn draw(
        &mut self,
        scores: &Self::Scores,
        generator: &Natural,
    ) -> Result<(TokenId, Natural), E::Error> {
        self.picking.pick::<E>(self.evaluator, scores, generator)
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
