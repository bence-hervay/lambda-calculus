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

mod locate;
mod metrics;
mod strategy;

use lambda_term::operations::Instantiator;
use lambda_term::{Node, TermId, TermStore};

use self::locate::{Crumb, Locator};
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
pub struct Stepper {
    strategy: Strategy,
    locator: Locator,
    instantiator: Instantiator,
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
    pub fn step(&mut self, store: &mut TermStore, term: TermId) -> Option<Step> {
        let redex = self.locator.locate(store, term, self.strategy)?;
        let Node::App(function, argument) = store.node(redex) else {
            unreachable!("a located redex is an application");
        };
        let Node::Abs(body) = store.node(function) else {
            unreachable!("a located redex applies an abstraction");
        };
        let instantiation = self.instantiator.instantiate(store, body, argument);
        let contractum = instantiation.term;
        let term = self.locator.path().iter().rev().fold(contractum, |inner, crumb| match *crumb {
            Crumb::Body => store.abs(inner),
            Crumb::Function { argument } => store.app(inner, argument),
            Crumb::Argument { function } => store.app(function, inner),
        });
        Some(Step { term, redex, contractum, occurrences: instantiation.occurrences })
    }

    /// Reduces `term`, calling `observe` after every step with the store and
    /// the step just taken.
    pub fn reduce_observed(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
        mut observe: impl FnMut(&TermStore, &Step),
    ) -> Reduction<StepperMetrics> {
        let nodes_before = store.len();
        let mut metrics = StepperMetrics::default();
        let mut current = term;
        let outcome = loop {
            if metrics.beta_steps == fuel.get() {
                // Out of fuel only if there was still something to do.
                break match self.locator.locate(store, current, self.strategy) {
                    Some(_) => Outcome::OutOfFuel,
                    None => Outcome::Finished,
                };
            }
            let Some(step) = self.step(store, current) else {
                break Outcome::Finished;
            };
            metrics.beta_steps += 1;
            metrics.substitutions = metrics.substitutions.saturating_add(step.occurrences);
            current = step.term;
            observe(store, &step);
        };
        metrics.nodes_created = (store.len() - nodes_before) as u64;
        Reduction { term: current, outcome, metrics }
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
        self.reduce_observed(store, term, fuel, |_, _| {})
    }
}
