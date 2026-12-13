//! Generation in a rolling window: the library's loop applied once
//! through a staged evaluator, the native integer pass rolled the same way
//! to check it by, and the check of the journal such a run keeps.
//!
//! A window of `width` positions keeps its last `keep` tokens when it is
//! full and feeds them again from the first position, so a run can go on
//! past the model's context. [`staged`] applies the loop
//! ([`GenerateWindow`], or [`GenerateWindowDrawn`] with a sampling table
//! and a seed) once, as its policy says; [`natively`] is the plain
//! integer pass rolled and drawn the same way, whose tokens and steps the
//! run must match. The journal of the run gains one entry a step, from
//! which [`check_last_step`] rebuilds the last step as a term and reduces
//! it alone.

use std::fmt;
use std::rc::Rc;

use lambda_library::components::control::generate::{GenerateWindow, GenerateWindowDrawn};
use lambda_library::components::model::llama::components::HeldSamplingTable;
use lambda_library::components::model::llama::{
    HeldModel, LlamaGeneration, LlamaModel, ModelWeights, Step,
};
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::{
    Application, Component, Evaluator, HeldName, Observer, Output, Passed, Policy, Staged,
    StagedError,
};
use lambda_library::number::Natural;
use lambda_library::{Integer, Library};
use lambda_reduce::{Fuel, MachineOptions};
use lambda_syntax::blc::BitLimit;
use lambda_term::TermStore;

use super::journal::{Checked, Cost, EntryIndex, HeldTable, Journal, UnpackError, Unpacker};
use crate::integer::{IntegerError, IntegerForward, IntegerModel};
use crate::model::TokenId;

#[cfg(test)]
mod tests;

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

/// How a run picks its tokens.
#[derive(Clone, Copy)]
pub enum Drawing<'t> {
    /// The first greatest logit.
    Greatest,
    /// Drawn by the sampling table from the generator's state `seed` on.
    Drawn {
        /// The table, held for the run.
        table: &'t HeldSamplingTable,
        /// The generator's first state.
        seed: u64,
    },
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

/// The plain integer pass in a window: the tokens it holds, and the rolls
/// and steps it has taken.
struct NativeWindow<'m> {
    forward: IntegerForward<'m>,
    fed: Vec<TokenId>,
    width: usize,
    keep: usize,
    rolls: u64,
    steps: u64,
}

impl NativeWindow<'_> {
    /// The logits after `token`, fed after the last `keep` tokens again if
    /// every position is taken.
    fn feed(&mut self, token: TokenId) -> Result<Vec<i64>, IntegerError> {
        if self.fed.len() == self.width {
            self.fed.drain(..self.width - self.keep);
            self.forward.reset();
            for &again in &self.fed {
                self.forward.step(again)?;
                self.steps += 1;
            }
            self.rolls += 1;
        }
        self.fed.push(token);
        self.steps += 1;
        Ok(self.forward.step(token)?.to_vec())
    }
}

/// The tokens the plain integer pass generates after `prompt` in the
/// window of `options`, picked as `drawing` says.
///
/// # Errors
///
/// Whatever a step of the integer pass fails with.
///
/// # Panics
///
/// Panics if the window keeps more tokens than it has positions, or has
/// none, or if a table draws past the vocabulary.
pub fn natively(
    integer: &IntegerModel,
    prompt: &[TokenId],
    options: WindowOptions,
    drawing: Drawing<'_>,
) -> Result<Generated, IntegerError> {
    let size = |value: u64| usize::try_from(value).unwrap_or(usize::MAX);
    let (width, keep) = (size(options.width), size(options.keep));
    assert!(0 < keep && keep < width, "a window keeps fewer tokens than it has positions");
    let forward = IntegerForward::new(integer);
    let mut window = NativeWindow { forward, fed: Vec::new(), width, keep, rolls: 0, steps: 0 };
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
        let logits = window.feed(token)?;
        let index = match drawing {
            Drawing::Greatest => (0..logits.len())
                .fold(0, |best, index| if logits[index] > logits[best] { index } else { best }),
            Drawing::Drawn { table, .. } => {
                let logits: Vec<Integer> =
                    logits.iter().map(|&logit| Integer::from(logit)).collect();
                let drawn = table.value().draw(&logits, state);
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

/// A staged run's journal, and the steps it took.
struct Journaled {
    journal: Journal,
    steps: u64,
}

impl Observer for Journaled {
    fn entered<C: Component>(&mut self, application: &Application, arguments: &Passed<'_, C>) {
        if C::NAME == Step::NAME {
            self.steps += 1;
        }
        self.journal.entered::<C>(application, arguments);
    }

    fn finished<C: Component>(&mut self, application: &Application, output: &Output<C>) {
        self.journal.finished::<C>(application, output);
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

/// Generates after `prompt` in the window of `options`, picked as
/// `drawing` says, as one application of the library's loop staged by
/// `policy`, with unlimited fuel.
///
/// # Errors
///
/// Whatever the staged run fails with.
pub fn staged(
    library: &mut Library,
    model: &HeldModel,
    prompt: &[TokenId],
    options: WindowOptions,
    drawing: Drawing<'_>,
    policy: impl Policy,
) -> Result<WindowRun, StagedError> {
    let count = Natural::from(options.count);
    let size = (Natural::from(options.width), Natural::from(options.keep));
    let prompt = prompt.to_vec();
    let observer = Journaled { journal: Journal::new(BitLimit::DEFAULT), steps: 0 };
    let mut run = Staged::with_observer(library, policy, observer, Fuel::UNLIMITED);
    let end = options.end;
    let tokens = match drawing {
        Drawing::Greatest => {
            run.apply::<GenerateWindow<LlamaGeneration>>((model, &count, &end, &size, &prompt))?
        }
        Drawing::Drawn { table, seed } => {
            let seed = Natural::from(seed);
            run.apply::<GenerateWindowDrawn<LlamaGeneration>>((
                model, table, &seed, &count, &end, &size, &prompt,
            ))?
        }
    };
    let Journaled { journal, steps } = run.into_observer();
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

/// The table a window's journal is rebuilt with: the model's term built
/// from its weights, and the sampling table's, if the run drew.
#[must_use]
pub fn held_table<'a>(model: &'a HeldModel, drawing: Drawing<'a>) -> HeldTable<'a> {
    let mut held = HeldTable::new();
    held.built(model, |weights: &Rc<ModelWeights>, store: &mut TermStore| {
        Ok::<_, std::convert::Infallible>(LlamaModel::term(weights, store).term())
    });
    if let Drawing::Drawn { table, .. } = drawing {
        held.sampling(table, DEFAULT_NODE_LIMIT);
    }
    held
}

/// Rebuilds the last step of a window's run from its journal as a term,
/// reduces it alone with `fuel` and checks that it reaches its recorded
/// result: the entry and what reducing it cost.
///
/// # Errors
///
/// [`WindowCheckError`] if the run took no step, the entry does not
/// rebuild or reduce to its result, or the fuel runs out.
pub fn check_last_step(
    journal: &mut Journal,
    library: &Library,
    held: &HeldTable<'_>,
    fuel: Fuel,
) -> Result<(EntryIndex, Cost), WindowCheckError> {
    let last = (0..journal.len())
        .rev()
        .map(EntryIndex::new)
        .find(|&entry| journal.component(journal.entry(entry).component).name == Step::NAME)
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
