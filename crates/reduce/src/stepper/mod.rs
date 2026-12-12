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
//! | `locate`     | the cursor that moves from each redex to the next           |
//! | `metrics`    | [`StepperMetrics`], what a run cost                         |
//! | `strategy`   | [`Strategy`], which redex goes first                        |

mod locate;
mod metrics;
mod strategy;
#[cfg(test)]
mod tests;

use lambda_term::operations::{Instantiation, Instantiator};
use lambda_term::{Node, TermId, TermStore};

use self::locate::Locator;
pub use self::metrics::StepperMetrics;
pub use self::strategy::Strategy;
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
    /// # Panics
    ///
    /// Panics if the step would raise a free variable past
    /// [`Index::MAX`](lambda_term::Index::MAX). An argument that moves under
    /// binders has its free variables renumbered by their number, so this
    /// takes a term that already refers to a binder about 2^31 levels out.
    pub fn step(&mut self, store: &mut TermStore, term: TermId) -> Option<Step> {
        self.locator.start(store, term);
        let redex = self.locator.next(store, self.strategy)?;
        let instantiation = self.contract(store, redex);
        let term = self.locator.whole(store);
        Some(Step {
            term,
            redex,
            contractum: instantiation.term,
            occurrences: instantiation.occurrences,
        })
    }

    /// Contracts the redex the locator is at and leaves the contractum in
    /// its place.
    fn contract(&mut self, store: &mut TermStore, redex: TermId) -> Instantiation {
        let Node::App(function, argument) = store.node(redex) else {
            unreachable!("a located redex is an application");
        };
        let Node::Abs(body) = store.node(function) else {
            unreachable!("a located redex applies an abstraction");
        };
        let instantiation = self.instantiator.instantiate(store, body, argument);
        self.locator.replace(instantiation.term);
        instantiation
    }

    /// Reduces `term`, calling `observe` after every step with the store and
    /// the step just taken.
    ///
    /// The term after each step is built in full for the observer, which
    /// [`reduce`](Reducer::reduce) does not do: see
    /// [what a step costs](Self#what-a-step-costs).
    ///
    /// # Panics
    ///
    /// Panics where [`step`](Self::step) does.
    pub fn reduce_observed(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
        mut observe: impl FnMut(&TermStore, &Step),
    ) -> Reduction<StepperMetrics> {
        self.run(store, term, fuel, Some(&mut observe)).0
    }

    /// Reduces `term`, with or without someone who is shown every step, and
    /// returns what the search for redexes cost as well.
    pub(crate) fn run(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
        mut observe: Option<Observer<'_>>,
    ) -> (Reduction<StepperMetrics>, Search) {
        let nodes_before = store.len();
        let mut metrics = StepperMetrics::default();
        self.locator.start(store, term);
        let outcome = loop {
            let Some(redex) = self.locator.next(store, self.strategy) else {
                break Outcome::Finished;
            };
            // Out of fuel only if there was still something to do.
            if metrics.beta_steps == fuel.get() {
                break Outcome::OutOfFuel;
            }
            let instantiation = self.contract(store, redex);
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
        (Reduction { term, outcome, metrics }, Search { moves: self.locator.moves() })
    }
}

impl Reducer for Stepper {
    type Metrics = StepperMetrics;

    fn reduce(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
    ) -> Reduction<StepperMetrics> {
        self.run(store, term, fuel, None).0
    }
}
