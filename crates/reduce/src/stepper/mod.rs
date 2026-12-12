//! Reduction one beta-step at a time.
//!
//! The stepper contracts a single redex of a term in the store and hands back
//! the resulting term, so every intermediate term of a reduction is a real,
//! inspectable term. Which redex goes first is decided by a [`Strategy`].
//! Because terms are shared, keeping every intermediate term costs only the
//! nodes that actually change.
//!
//! This is the engine for looking at reductions and for exact step counts. It
//! copies the argument at every step, so it is not the engine for long runs:
//! that is the [`machine`](crate::machine).
//!
//! | module       | contents                                                    |
//! |--------------|-------------------------------------------------------------|
//! | `error`      | [`StepError`], a step that could not be taken               |
//! | `locate`     | the cursor that moves from each redex to the next           |
//! | `metrics`    | [`StepperMetrics`], what a run cost                         |
//! | `strategy`   | [`Strategy`], which redex goes first                        |

mod error;
mod locate;
mod metrics;
mod strategy;
#[cfg(test)]
mod tests;

use lambda_term::operations::{Instantiation, Instantiator};
use lambda_term::{Node, TermId, TermStore};

pub use self::error::{StepError, StepErrorKind};
use self::locate::Locator;
pub use self::metrics::StepperMetrics;
pub use self::strategy::Strategy;
use crate::error::Error;
use crate::fuel::Fuel;
use crate::reduction::{Outcome, Reducer, Reduction};

/// One beta-step: which redex was contracted and what came of it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Step {
    /// The whole term after the step.
    pub term: TermId,
    /// The redex that was contracted, a subterm of the term before the step.
    pub redex: TermId,
    /// What the redex turned into.
    pub contractum: TermId,
    /// How many occurrences of the bound variable the argument replaced.
    /// Zero means the argument was discarded; more than one, duplicated.
    pub occurrences: u64,
}

/// Reduces terms step by step according to a fixed [`Strategy`].
///
/// One stepper serves any number of terms, in any number of stores, one
/// call after another; it keeps nothing but scratch space between calls.
///
/// # What a step costs
///
/// A step costs the contraction itself, the way from the last redex to this
/// one, and, when the term after the step is asked for, one new node for
/// every ancestor of the redex: a term with a changed subterm is a new term
/// all the way up. [`step`](Self::step) and
/// [`reduce_observed`](Self::reduce_observed) hand out the term after every
/// step and pay that each time, so a redex `d` nodes below the root costs
/// `d` however little it changes. [`reduce`](Reducer::reduce) builds only
/// the term it ends with, and its steps cost what lies between one redex and
/// the next. Where the strategy works at the bottom of a deep term, as
/// applicative order does on nested redexes, that is the difference between
/// a run that is linear in the size of the term and one that is quadratic.
pub struct Stepper {
    strategy: Strategy,
    locator: Locator,
    instantiator: Instantiator,
}

/// Someone who is shown every step of a run.
type Observer<'observer> = &'observer mut dyn FnMut(&TermStore, &Step);

/// What the search for redexes cost a run, beside its
/// [`StepperMetrics`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Search {
    /// The number of moves from a node to one of its children or back to
    /// its parent.
    pub(crate) moves: u64,
}

impl Stepper {
    /// Creates a stepper that follows `strategy`.
    #[must_use]
    pub fn new(strategy: Strategy) -> Self {
        Self { strategy, locator: Locator::default(), instantiator: Instantiator::new() }
    }

    /// The strategy this stepper follows.
    #[must_use]
    pub fn strategy(&self) -> Strategy {
        self.strategy
    }

    /// Performs one step on `term`, or returns `None` if the strategy has no
    /// redex left to contract.
    ///
    /// # Errors
    ///
    /// Returns a [`StepError`] if the step would raise a free variable past
    /// [`Index::MAX`](lambda_term::Index::MAX). An argument that moves under
    /// binders has its free variables renumbered by their number, so this
    /// takes a term that already refers to a binder about 2^31 levels out.
    pub fn step(&mut self, store: &mut TermStore, term: TermId) -> Result<Option<Step>, StepError> {
        self.locator.start(store, term);
        let Some(redex) = self.locator.next(store, self.strategy) else {
            return Ok(None);
        };
        let instantiation =
            self.contract(store, redex).map_err(|kind| StepError { term, redex, kind })?;
        let term = self.locator.whole(store);
        Ok(Some(Step {
            term,
            redex,
            contractum: instantiation.term,
            occurrences: instantiation.occurrences,
        }))
    }

    /// Contracts the redex the locator is at and leaves the contractum in
    /// its place. On an error the locator is where it was, at the redex.
    fn contract(
        &mut self,
        store: &mut TermStore,
        redex: TermId,
    ) -> Result<Instantiation, StepErrorKind> {
        let Node::App(function, argument) = store.node(redex) else {
            unreachable!("a located redex is an application");
        };
        let Node::Abs(body) = store.node(function) else {
            unreachable!("a located redex applies an abstraction");
        };
        let instantiation = self
            .instantiator
            .instantiate(store, body, argument)
            .map_err(StepErrorKind::IndexOverflow)?;
        self.locator.replace(instantiation.term);
        Ok(instantiation)
    }

    /// Reduces `term`, calling `observe` after every step with the store and
    /// the step just taken.
    ///
    /// The term after each step is built in full for the observer, which
    /// [`reduce`](Reducer::reduce) does not do: see
    /// [what a step costs](Self#what-a-step-costs).
    ///
    /// # Errors
    ///
    /// Returns a [`StepError`] where [`step`](Self::step) does, with the
    /// whole term as it stood before the step that could not be taken.
    pub fn reduce_observed(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
        mut observe: impl FnMut(&TermStore, &Step),
    ) -> Result<Reduction<StepperMetrics, TermId>, StepError> {
        Ok(self.run(store, term, fuel, Some(&mut observe))?.0)
    }

    /// Reduces `term`, with or without someone who is shown every step, and
    /// returns what the search for redexes cost as well.
    pub(crate) fn run(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
        mut observe: Option<Observer<'_>>,
    ) -> Result<(Reduction<StepperMetrics, TermId>, Search), StepError> {
        let nodes_before = store.len();
        let mut metrics = StepperMetrics::default();
        self.locator.start(store, term);
        let finished = loop {
            let Some(redex) = self.locator.next(store, self.strategy) else {
                break true;
            };
            // Out of fuel only if there was still something to do.
            if metrics.beta_steps == fuel.get() {
                break false;
            }
            let instantiation = match self.contract(store, redex) {
                Ok(instantiation) => instantiation,
                Err(kind) => {
                    return Err(StepError { term: self.locator.whole(store), redex, kind });
                }
            };
            metrics.beta_steps += 1;
            metrics.substitutions = metrics.substitutions.saturating_add(instantiation.occurrences);
            if let Some(observe) = observe.as_mut() {
                let step = Step {
                    term: self.locator.whole(store),
                    redex,
                    contractum: instantiation.term,
                    occurrences: instantiation.occurrences,
                };
                observe(store, &step);
            }
        };
        let term = self.locator.whole(store);
        metrics.nodes_created = (store.len() - nodes_before) as u64;
        let outcome = if finished { Outcome::Finished(term) } else { Outcome::OutOfFuel(term) };
        Ok((Reduction { outcome, metrics }, Search { moves: self.locator.moves() }))
    }
}

/// A run that runs out of fuel leaves the term it reached, which costs
/// nothing to hand back: the stepper's state is a term.
impl Reducer for Stepper {
    type Metrics = StepperMetrics;
    type Paused = TermId;

    fn reduce(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
    ) -> Result<Reduction<StepperMetrics, TermId>, Error> {
        Ok(self.run(store, term, fuel, None)?.0)
    }
}
