//! The loop as a component of a staged run: the top of a model's
//! hierarchy, whose children are its steps and its choices.

use std::marker::PhantomData;

use super::sink::{HeldShow, Showing, Sink};
use super::{Placed, Window, WindowRequest, WindowRun, next, placed, windowed};
use crate::components::text::token::{Decode, TokenId};
use crate::encoding::Encoding;
use crate::evaluation::{
    Argument, Built, CarriedValue, Component, Constant, Evaluator, Held, HeldName, HeldTerm, Kept,
    Log, Passed, TermCell,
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
        let mut run = Evaluated::<G, E, Chosen, Unshown> {
            evaluator,
            constants,
            picking: Chosen,
            showing: Unshown,
        };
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
        let showing = Unshown;
        windowed(
            &mut Evaluated::<G, E, Drawn<'_, G>, Unshown> {
                evaluator,
                constants,
                picking,
                showing,
            },
            &request,
        )
    }
}

/// A model whose windowed loop shows its text: [`GenerateWindowShown`]
/// runs it.
pub trait ShownGeneration: WindowedGeneration {
    /// The name of the definition of the model's loop that shows its
    /// tokens, `λconstants. generate_window_shown force (step constants)
    /// choose`, taking the same parts as the loop named
    /// [`WINDOWED`](WindowedGeneration::WINDOWED).
    const SHOWN: &'static str;
}

/// A model whose drawn loop shows its text: [`GenerateWindowDrawnShown`]
/// runs it.
pub trait ShownSampledGeneration: SampledGeneration + ShownGeneration {
    /// The name of the definition of the model's drawn loop that shows its
    /// tokens, `λconstants table. generate_window_drawn_shown force (step
    /// constants) (draw table)`, taking the same parts as the loop named
    /// [`DRAWN`](SampledGeneration::DRAWN).
    const SHOWN_DRAWN: &'static str;
}

/// The loop of the model `G` that shows its text on the sink `K`, applied
/// as `loop constants show shown count end size prompt`: the tokens
/// [`GenerateWindow`] puts out, each shown on what is shown so far, from
/// `shown` on, and what is shown after the last, as
/// `generate_window_shown` gives them. A token is shown once it is found
/// not to be the end, so the end is never shown; the prompt is shown by
/// whoever frames it, on `shown`, before the loop. Its native definition
/// is [`GenerateWindow`]'s, and shows every token by applying
/// [`Decode`] to it and the sink's append to the bytes, through the
/// evaluator, so that a journal holds every append and can rebuild it.
pub struct GenerateWindowShown<G, K>(PhantomData<(G, K)>);

impl<G: ShownGeneration, K: Sink> Component for GenerateWindowShown<G, K> {
    const NAME: &'static str = G::SHOWN;
    type Arguments = (
        G::Constants,
        Showing<K>,
        K::State,
        Binary,
        Optional<Token>,
        Pair<Binary, Binary>,
        List<Token>,
    );
    type Result = Pair<List<Token>, K::State>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (constants, show, shown, count, end, size, prompt): Passed<'_, Self>,
    ) -> Result<(Vec<TokenId>, <K::State as TermType>::Value), E::Error> {
        let log = HeldName::new(format!("{} log", Self::NAME));
        let seed = Natural::zero();
        let request = WindowRequest { log, seed: &seed, count, end: *end, size, prompt };
        let showing = ShownOn::<K> { show, shown: Some(shown.clone()), cell: TermCell::new() };
        let mut run = Evaluated::<G, E, Chosen, ShownOn<'_, K>> {
            evaluator,
            constants,
            picking: Chosen,
            showing,
        };
        let tokens = windowed(&mut run, &request)?;
        Ok((tokens, run.showing.into_shown()))
    }
}

/// The drawn loop of the model `G` that shows its text on the sink `K`,
/// applied as `loop constants table show from count end size prompt`: the
/// tokens [`GenerateWindowDrawn`] puts out from the generator's state
/// `seed`, where `from` is `pair seed shown`, shown as
/// [`GenerateWindowShown`] shows them, as `generate_window_drawn_shown`
/// gives them.
pub struct GenerateWindowDrawnShown<G, K>(PhantomData<(G, K)>);

impl<G: ShownSampledGeneration, K: Sink> Component for GenerateWindowDrawnShown<G, K> {
    const NAME: &'static str = G::SHOWN_DRAWN;
    type Arguments = (
        G::Constants,
        G::Table,
        Showing<K>,
        Pair<Binary, K::State>,
        Binary,
        Optional<Token>,
        Pair<Binary, Binary>,
        List<Token>,
    );
    type Result = Pair<List<Token>, K::State>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (constants, table, show, (seed, shown), count, end, size, prompt): Passed<'_, Self>,
    ) -> Result<(Vec<TokenId>, <K::State as TermType>::Value), E::Error> {
        let log = HeldName::new(format!("{} log", Self::NAME));
        let request = WindowRequest { log, seed, count, end: *end, size, prompt };
        let picking = Drawn::<G> { table };
        let showing = ShownOn::<K> { show, shown: Some(shown.clone()), cell: TermCell::new() };
        let mut run = Evaluated::<G, E, Drawn<'_, G>, ShownOn<'_, K>> {
            evaluator,
            constants,
            picking,
            showing,
        };
        let tokens = windowed(&mut run, &request)?;
        Ok((tokens, run.showing.into_shown()))
    }
}

/// How a loop run through an evaluator shows the tokens it puts out.
trait Shows<E: Evaluator> {
    /// Shows `token`.
    fn show(&mut self, evaluator: &mut E, token: TokenId) -> Result<(), E::Error>;
}

/// A loop that shows nothing.
struct Unshown;

impl<E: Evaluator> Shows<E> for Unshown {
    fn show(&mut self, _: &mut E, _: TokenId) -> Result<(), E::Error> {
        Ok(())
    }
}

/// A loop that shows its tokens on the sink `K`, and what it has shown.
struct ShownOn<'s, K: Sink> {
    show: &'s HeldShow<K>,
    /// What is shown; none only while an append is under way.
    shown: Option<<K::State as TermType>::Value>,
    /// The cell the append that showed it was given, which carries it to
    /// the next append: empty for what was shown at first.
    cell: TermCell,
}

impl<K: Sink> ShownOn<'_, K> {
    /// What is shown at the end.
    fn into_shown(self) -> <K::State as TermType>::Value {
        self.shown.expect("what is shown is put back after every append")
    }
}

impl<E: Evaluator, K: Sink> Shows<E> for ShownOn<'_, K> {
    fn show(&mut self, evaluator: &mut E, token: TokenId) -> Result<(), E::Error> {
        let bytes = evaluator.apply::<Decode>((self.show.vocabulary(), &vec![token]))?;
        let shown = self.shown.take().expect("what is shown is put back after every append");
        let cell = TermCell::new();
        let carried = CarriedValue::new(&shown, &self.cell);
        let after =
            evaluator.apply_carried::<K::Append>((self.show.held(), carried, &bytes), &cell);
        self.shown = Some(match after {
            Ok(after) => after,
            Err(error) => {
                self.shown = Some(shown);
                return Err(error);
            }
        });
        // The cell before is dropped, and what it held let go of.
        self.cell = cell;
        Ok(())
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
/// by `P` and shown by `Q`.
struct Evaluated<'r, 'c, G: WindowedGeneration, E, P, Q> {
    evaluator: &'r mut E,
    constants: <G::Constants as Argument>::Passed<'c>,
    picking: P,
    showing: Q,
}

impl<G: WindowedGeneration, E: Evaluator, P: Picking<G>, Q: Shows<E>> WindowRun
    for Evaluated<'_, '_, G, E, P, Q>
{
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

    fn show(&mut self, chosen: TokenId) -> Result<(), E::Error> {
        self.showing.show(self.evaluator, chosen)
    }

    fn finish_step(&mut self) {
        self.evaluator.finish_step();
    }
}
