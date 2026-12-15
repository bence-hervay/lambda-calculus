//! Generation in a rolling window: a model's loop applied once through a
//! staged evaluator, the model's plain pass rolled the same way to check
//! it by, and the check of the journal such a run keeps.
//!
//! A window of `width` positions keeps its last `keep` tokens when it is
//! full and feeds them again from the first position, so a run can go on
//! past the model's context. [`staged`] applies the loop of any
//! [`SampledGeneration`] ([`GenerateWindow`], or [`GenerateWindowDrawn`]
//! with a table and a seed) once, as its policy says; [`natively`] is a
//! plain [`Pass`] rolled and drawn the same way, whose tokens and steps
//! the run must match: the integer Llama's ([`IntegerPass`]) or
//! `BitNet`'s ([`BitNetPass`]). The journal of the run gains one entry a
//! step, from which [`check_last_step`] rebuilds the last step as a term
//! and reduces it alone, and [`check_reduced`] every application the run
//! reduced. [`shown()`] is the run of a loop that shows its text, its
//! prompt shown and encoded by the library's components first; and
//! [`continuation()`] is what such a run writes after its prompt, from the
//! plain pass alone, for prompts read by [`read_prompts`].

use std::any::Any;
use std::fmt;
use std::rc::Rc;

use lambda_library::components::control::generate::{
    GenerateWindow, GenerateWindowDrawn, HeldArgument, SampledGeneration, WindowedGeneration,
};
use lambda_library::components::control::sample::SamplingTable;
use lambda_library::components::model::bitnet::components::{DrawTable, HeldDrawTable};
use lambda_library::components::model::bitnet::{ModelParts, ModelWeights as BitNetWeights};
use lambda_library::components::model::llama::components::HeldSamplingTable;
use lambda_library::components::model::llama::{HeldModel, LlamaModel, ModelWeights};
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::{
    Application, Argument, Component, Evaluator, Held, HeldName, Observer, Output, Passed, Policy,
    Staged, StagedError,
};
use lambda_library::number::Natural;
use lambda_library::{Integer, Library};
use lambda_reduce::{Fuel, MachineOptions};
use lambda_syntax::graph::ByteLimit;
use lambda_term::TermStore;

use super::journal::{Checked, Cost, EntryIndex, HeldTable, Journal, UnpackError, Unpacker};
use crate::bitnet::{BitNetForward, BitNetModel, Float};
use crate::evidence::Ledger;
use crate::float::ForwardError;
use crate::integer::{IntegerError, IntegerForward, IntegerModel};
use crate::model::{Position, TokenId};

mod continuation;
mod shown;
#[cfg(test)]
mod tests;

pub use self::continuation::{Continuation, ContinuationError, continuation, read_prompts};
pub use self::shown::{PromptTokens, ShownPrompt, ShownRun, shown};

/// The window a run generates in, and when it stops.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WindowOptions {
    /// The most tokens it generates.
    pub count: u64,
    /// The token it stops before, if any.
    pub end: Option<TokenId>,
    /// The positions of the window.
    pub width: u64,
    /// The tokens it keeps, and feeds again, when it rolls.
    pub keep: u64,
}

/// How a run picks its tokens, `T` the table a draw reads: the table held
/// for a staged run, its value for a plain pass.
#[derive(Clone, Copy, Debug)]
pub enum Drawing<T> {
    /// The model's choice: the first greatest score.
    Greatest,
    /// Drawn by the table from the generator's state `seed` on.
    Drawn {
        /// The table.
        table: T,
        /// The generator's first state.
        seed: u64,
    },
}

impl<T> Drawing<T> {
    /// The same drawing with the table `table` gives for it.
    pub fn map<U>(self, table: impl FnOnce(T) -> U) -> Drawing<U> {
        match self {
            Self::Greatest => Drawing::Greatest,
            Self::Drawn { table: drawn, seed } => Drawing::Drawn { table: table(drawn), seed },
        }
    }
}

/// What a plain pass gives at a position: the token of its first greatest
/// score, and the logits a draw reads.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Fed {
    /// The index of the first greatest score.
    pub greatest: usize,
    /// The logits, a token's at its index.
    pub logits: Vec<Integer>,
}

/// A model's plain pass as a window feeds it: a position at a time, from
/// the first again after a reset.
pub trait Pass {
    /// Why a position fails.
    type Error;
    /// Forgets every position.
    fn reset(&mut self);
    /// Feeds `token` at the next position.
    ///
    /// # Errors
    ///
    /// Whatever the pass fails with at that position.
    fn feed(&mut self, token: TokenId) -> Result<Fed, Self::Error>;
}

/// The index of the first greatest of `values`.
fn first_greatest<T: PartialOrd>(values: &[T]) -> usize {
    (0..values.len()).fold(0, |best, index| if values[index] > values[best] { index } else { best })
}

/// The integer Llama's pass, whose logits are its scores.
pub struct IntegerPass<'m>(IntegerForward<'m>);

impl<'m> IntegerPass<'m> {
    /// The pass of `integer`, at its first position.
    #[must_use]
    pub fn new(integer: &'m IntegerModel) -> Self {
        Self(IntegerForward::new(integer))
    }
}

impl Pass for IntegerPass<'_> {
    type Error = IntegerError;

    fn reset(&mut self) {
        self.0.reset();
    }

    fn feed(&mut self, token: TokenId) -> Result<Fed, IntegerError> {
        let logits = self.0.step(token)?;
        let greatest = first_greatest(logits);
        Ok(Fed { greatest, logits: logits.iter().map(|&logit| Integer::from(logit)).collect() })
    }
}

/// `BitNet`'s pass in the floating point of `F`, whose logits are its
/// scores times `2^f` rounded to the nearest integer, a tie to the even
/// one, as the library's classifier gives its candidates'.
pub struct BitNetPass<'m, F> {
    forward: BitNetForward<'m, F>,
    fraction: u32,
}

impl<'m, F: Float> BitNetPass<'m, F> {
    /// The pass of `model`, at its first position, its logits with
    /// `fraction` bits after the point.
    ///
    /// # Panics
    ///
    /// Panics if `fraction` is past 64, beyond any table's logits.
    #[must_use]
    pub fn new(model: &'m BitNetModel<'m>, fraction: u32) -> Self {
        assert!(fraction <= 64, "a logit's fraction within 64 bits");
        Self { forward: BitNetForward::new(model), fraction }
    }
}

impl<F: Float> Pass for BitNetPass<'_, F> {
    type Error = ForwardError;

    fn reset(&mut self) {
        self.forward.reset();
    }

    fn feed(&mut self, token: TokenId) -> Result<Fed, ForwardError> {
        let factor = 2_f64.powi(i32::try_from(self.fraction).expect("at most 64"));
        let scores = self.forward.step(token)?;
        let greatest = first_greatest(scores);
        let logits = scores
            .iter()
            .map(|score| {
                let logit = (score.to_f64() * factor).round_ties_even();
                Integer::from(logit as i64)
            })
            .collect();
        Ok(Fed { greatest, logits })
    }
}

/// What the plain integer pass generated in a window.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Generated {
    /// The tokens, the prompt's not among them.
    pub tokens: Vec<TokenId>,
    /// The model's steps it took, the prompt's and those fed again included.
    pub steps: u64,
    /// The times the window rolled.
    pub rolls: u64,
}

/// A plain pass in a window: the tokens it holds, and the rolls and steps
/// it has taken.
struct NativeWindow<P> {
    pass: P,
    fed: Vec<TokenId>,
    width: usize,
    keep: usize,
    rolls: u64,
    steps: u64,
}

impl<P: Pass> NativeWindow<P> {
    /// What the pass gives after `token`, fed after the last `keep` tokens
    /// again if every position is taken.
    fn feed(&mut self, token: TokenId) -> Result<Fed, P::Error> {
        if self.fed.len() == self.width {
            self.fed.drain(..self.width - self.keep);
            self.pass.reset();
            for &again in &self.fed {
                self.pass.feed(again)?;
                self.steps += 1;
            }
            self.rolls += 1;
        }
        self.fed.push(token);
        self.steps += 1;
        self.pass.feed(token)
    }
}

/// The tokens `pass` generates after `prompt` in the window of `options`,
/// picked as `drawing` says.
///
/// # Errors
///
/// Whatever a position of the pass fails with.
///
/// # Panics
///
/// Panics if the window keeps more tokens than it has positions, or has
/// none, or if a table draws past the vocabulary.
pub fn natively<P: Pass>(
    pass: P,
    prompt: &[TokenId],
    options: WindowOptions,
    drawing: Drawing<&SamplingTable>,
) -> Result<Generated, P::Error> {
    let size = |value: u64| usize::try_from(value).unwrap_or(usize::MAX);
    let (width, keep) = (size(options.width), size(options.keep));
    assert!(0 < keep && keep < width, "a window keeps fewer tokens than it has positions");
    let mut window = NativeWindow { pass, fed: Vec::new(), width, keep, rolls: 0, steps: 0 };
    let Some((&last, earlier)) = prompt.split_last() else {
        return Ok(Generated { tokens: Vec::new(), steps: 0, rolls: 0 });
    };
    for &token in earlier {
        window.feed(token)?;
    }
    let mut state = match drawing {
        Drawing::Greatest => Natural::from(0_u64),
        Drawing::Drawn { seed, .. } => Natural::from(seed),
    };
    let (mut token, mut tokens) = (last, Vec::new());
    while (tokens.len() as u64) < options.count {
        let fed = window.feed(token)?;
        let index = match drawing {
            Drawing::Greatest => fed.greatest,
            Drawing::Drawn { table, .. } => {
                let drawn = table.draw(&fed.logits, state);
                state = drawn.state;
                usize::try_from(&drawn.index).expect("a draw within the vocabulary")
            }
        };
        let chosen = TokenId::new(u32::try_from(index).expect("a vocabulary within u32"));
        if options.end == Some(chosen) {
            break;
        }
        tokens.push(chosen);
        token = chosen;
    }
    Ok(Generated { tokens, steps: window.steps, rolls: window.rolls })
}

/// What a run in a window tells as it goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Progress {
    /// A step of the model ended: the steps so far.
    Stepped(u64),
    /// The choice or the draw picked a token, the end token too.
    Picked(TokenId),
}

/// A staged run's journal, and the steps of the model named `step` it
/// took, each told to `progress` as it ends, as is every token the
/// components named `picks` pick; and the ledger of what every
/// application showed, if one is kept, its positions the run's steps.
struct Journaled<'l, P> {
    journal: Journal,
    step: &'static str,
    picks: [&'static str; 2],
    steps: u64,
    progress: P,
    ledger: Option<&'l mut Ledger>,
}

impl<P> Journaled<'_, P> {
    /// Notes in the ledger, if one is kept, the error the run ended with.
    fn ended(&mut self, error: StagedError) -> StagedError {
        if let Some(ledger) = self.ledger.as_deref_mut() {
            ledger.record_error(&error);
        }
        error
    }
}

impl<P: FnMut(Progress)> Journaled<'_, P> {
    /// The token in `output` of a choice, a token, or of a draw, the token
    /// and the generator's state.
    fn picked(output: &dyn Any) -> Option<TokenId> {
        if let Some(&token) = output.downcast_ref::<TokenId>() {
            return Some(token);
        }
        let (index, _) = output.downcast_ref::<(Natural, Natural)>()?;
        u32::try_from(index).ok().map(TokenId::new)
    }
}

impl<P: FnMut(Progress)> Observer for Journaled<'_, P> {
    fn entered<C: Component>(&mut self, application: &Application, arguments: &Passed<'_, C>) {
        if C::NAME == self.step {
            self.steps += 1;
        }
        self.journal.entered::<C>(application, arguments);
        if let Some(ledger) = self.ledger.as_deref_mut() {
            // The step's applications are at its position; the loop's
            // own, before the first step, at the first.
            let step = u32::try_from(self.steps.saturating_sub(1)).unwrap_or(u32::MAX);
            ledger.set_position(Position(step));
            ledger.entered::<C>(application, arguments);
        }
    }

    fn finished<C: Component>(&mut self, application: &Application, output: &Output<C>) {
        self.journal.finished::<C>(application, output);
        if let Some(ledger) = self.ledger.as_deref_mut() {
            ledger.finished::<C>(application, output);
        }
        if C::NAME == self.step {
            (self.progress)(Progress::Stepped(self.steps));
        } else if self.picks.contains(&C::NAME) {
            if let Some(token) = Self::picked(output) {
                (self.progress)(Progress::Picked(token));
            }
        }
    }
}

/// The model of `weights` held as `name` for a run in a window, its term
/// built in `library`'s store.
#[must_use]
pub fn hold_model(library: &mut Library, weights: Rc<ModelWeights>) -> HeldModel {
    LlamaModel::hold(HeldName::new("model"), weights, library.store_mut())
}

/// What a staged run in a window generated: its rolls happen inside the
/// loop, unseen.
#[derive(Debug)]
pub struct WindowRun {
    /// The tokens, the prompt's not among them.
    pub tokens: Vec<TokenId>,
    /// The model's steps it took.
    pub steps: u64,
    /// Its journal, which holds an entry a step.
    pub journal: Journal,
}

/// The table a drawn loop of `G` reads, as a staged run passes it.
pub type PassedTable<'a, G> = <<G as SampledGeneration>::Table as Argument>::Passed<'a>;

/// The model's constants a loop of `G` reads, as a staged run passes them.
pub type PassedConstants<'a, G> = <<G as WindowedGeneration>::Constants as Argument>::Passed<'a>;

/// Generates after `prompt` in the window of `options` with the model of
/// `G` whose constants are `constants`, picked as `drawing` says, as one
/// application of the model's loop staged by `policy`, with unlimited
/// fuel, telling `progress` the steps taken as each ends and every token
/// picked.
///
/// # Errors
///
/// Whatever the staged run fails with.
pub fn staged<'a, G: SampledGeneration>(
    library: &mut Library,
    constants: PassedConstants<'a, G>,
    prompt: &[TokenId],
    options: WindowOptions,
    drawing: Drawing<PassedTable<'a, G>>,
    policy: impl Policy,
    progress: impl FnMut(Progress),
) -> Result<WindowRun, StagedError> {
    let journaled = journaled::<G, _>(progress, None);
    staged_into::<G>(library, constants, prompt, (options, drawing), policy, journaled)
}

/// As [`staged`], noting in `ledger` what every application showed, as a
/// run of `token` does, at the position of the model's step it belongs
/// to: the run's steps counted from the first, so that a comparison at
/// any step after the first is one at a later position, which read a
/// cache. A disagreement the run ends with is noted too, so that the
/// ledger holds it whether the run ends well or not.
///
/// # Errors
///
/// Whatever the staged run fails with.
pub fn staged_into_ledger<'a, G: SampledGeneration>(
    library: &mut Library,
    constants: PassedConstants<'a, G>,
    prompt: &[TokenId],
    (options, drawing): (WindowOptions, Drawing<PassedTable<'a, G>>),
    (policy, progress): (impl Policy, impl FnMut(Progress)),
    ledger: &mut Ledger,
) -> Result<WindowRun, StagedError> {
    let journaled = journaled::<G, _>(progress, Some(ledger));
    staged_into::<G>(library, constants, prompt, (options, drawing), policy, journaled)
}

/// The observer of a staged run of `G`'s loop.
fn journaled<'l, G: SampledGeneration, P>(
    progress: P,
    ledger: Option<&'l mut Ledger>,
) -> Journaled<'l, P> {
    Journaled {
        journal: Journal::new(ByteLimit::DEFAULT),
        step: <G::Step as Component>::NAME,
        picks: [<G::Choice as Component>::NAME, <G::Draw as Component>::NAME],
        steps: 0,
        progress,
        ledger,
    }
}

/// What [`staged`] does, observed by `journaled`.
fn staged_into<'a, G: SampledGeneration>(
    library: &mut Library,
    constants: PassedConstants<'a, G>,
    prompt: &[TokenId],
    (options, drawing): (WindowOptions, Drawing<PassedTable<'a, G>>),
    policy: impl Policy,
    journaled: Journaled<'_, impl FnMut(Progress)>,
) -> Result<WindowRun, StagedError> {
    let count = Natural::from(options.count);
    let size = (Natural::from(options.width), Natural::from(options.keep));
    let prompt = prompt.to_vec();
    let mut run = Staged::with_observer(library, policy, journaled, Fuel::UNLIMITED);
    let end = options.end;
    let constants = <G::Constants as HeldArgument>::again(&constants);
    let tokens = match &drawing {
        Drawing::Greatest => {
            run.apply::<GenerateWindow<G>>((constants, &count, &end, &size, &prompt))
        }
        Drawing::Drawn { table, seed } => {
            let seed = Natural::from(*seed);
            let table = <G::Table as HeldArgument>::again(table);
            run.apply::<GenerateWindowDrawn<G>>((
                constants, table, &seed, &count, &end, &size, &prompt,
            ))
        }
    };
    let mut journaled = run.into_observer();
    let tokens = tokens.map_err(|error| journaled.ended(error))?;
    let Journaled { journal, steps, .. } = journaled;
    Ok(WindowRun { tokens, steps, journal })
}

/// Why a window's journal did not check.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum WindowCheckError {
    /// The run took no step.
    NoStep,
    /// An entry could not be rebuilt or reduced.
    Unpack {
        /// The entry.
        entry: EntryIndex,
        /// What went wrong.
        error: UnpackError,
    },
    /// An entry's reduction ran out of the fuel it was given.
    OutOfFuel {
        /// The entry.
        entry: EntryIndex,
    },
}

impl fmt::Display for WindowCheckError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoStep => write!(formatter, "the run took no step"),
            Self::Unpack { entry, error } => write!(formatter, "entry {}: {error}", entry.index()),
            Self::OutOfFuel { entry } => {
                write!(formatter, "entry {} ran out of its fuel", entry.index())
            }
        }
    }
}

impl std::error::Error for WindowCheckError {}

/// The table a Llama window's journal is rebuilt with: the model's term
/// built from its weights, and the sampling table's, if the run drew.
#[must_use]
pub fn held_table<'a>(
    model: &'a HeldModel,
    drawing: Drawing<&'a HeldSamplingTable>,
) -> HeldTable<'a> {
    let mut held = HeldTable::new();
    held.built(model, |weights: &Rc<ModelWeights>, store: &mut TermStore| {
        Ok::<_, std::convert::Infallible>(LlamaModel::term(weights, store).term())
    });
    if let Drawing::Drawn { table, .. } = drawing {
        held.sampling(table, DEFAULT_NODE_LIMIT);
    }
    held
}

/// The table a `BitNet` window's journal is rebuilt with: every constant
/// the model's step holds, the model itself as one term, and the draw's
/// table, if the run drew.
#[must_use]
pub fn bitnet_held_table<'a, const P: usize, const W: usize>(
    model: &'a Held<BitNetWeights<P, W>>,
    drawing: Drawing<&'a HeldDrawTable>,
) -> HeldTable<'a> {
    let mut held = crate::bitnet::library::held_table(model.value());
    held.constant::<ModelParts<P, W>>(model);
    if let Drawing::Drawn { table, .. } = drawing {
        held.built(table, |table: &DrawTable, store: &mut TermStore| {
            table.table().term(store, DEFAULT_NODE_LIMIT).map(|term| term.term().term())
        });
    }
    held
}

/// Rebuilds the last step of the model of `G` in a window's run from its
/// journal as a term, reduces it alone with `fuel` and checks that it
/// reaches its recorded result: the entry and what reducing it cost.
///
/// # Errors
///
/// [`WindowCheckError`] if the run took no step, the entry does not
/// rebuild or reduce to its result, or the fuel runs out.
pub fn check_last_step<G: WindowedGeneration>(
    journal: &mut Journal,
    library: &Library,
    held: &HeldTable<'_>,
    fuel: Fuel,
) -> Result<(EntryIndex, Cost), WindowCheckError> {
    let last = (0..journal.len())
        .rev()
        .map(EntryIndex::new)
        .find(|&entry| {
            journal.component(journal.entry(entry).component).name == <G::Step as Component>::NAME
        })
        .ok_or(WindowCheckError::NoStep)?;
    check_entry(journal, library, held, last, fuel).map(|cost| (last, cost))
}

/// Rebuilds every application a window's run reduced from its journal and
/// reduces each alone with `fuel`, checking it reaches its recorded
/// result: how many, and the beta-steps they took alone.
///
/// # Errors
///
/// [`WindowCheckError`] for the first entry that does not check.
pub fn check_reduced(
    journal: &mut Journal,
    library: &Library,
    held: &HeldTable<'_>,
    fuel: Fuel,
) -> Result<(u64, u64), WindowCheckError> {
    let (mut reduced, mut beta_steps) = (0, 0_u64);
    for index in 0..journal.len() {
        let entry = EntryIndex::new(index);
        if journal.entry(entry).cost_in_run.is_none() {
            continue;
        }
        let cost = check_entry(journal, library, held, entry, fuel)?;
        reduced += 1;
        beta_steps = beta_steps.saturating_add(cost.beta_steps);
    }
    Ok((reduced, beta_steps))
}

/// Rebuilds `entry` and reduces it alone, checking its result.
fn check_entry(
    journal: &mut Journal,
    library: &Library,
    held: &HeldTable<'_>,
    entry: EntryIndex,
    fuel: Fuel,
) -> Result<Cost, WindowCheckError> {
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    match unpacker.check(journal, library, held, entry, fuel) {
        Ok(Checked::Agrees(cost)) => Ok(cost),
        Ok(Checked::OutOfFuel(_)) => Err(WindowCheckError::OutOfFuel { entry }),
        Err(error) => Err(WindowCheckError::Unpack { entry, error }),
    }
}
