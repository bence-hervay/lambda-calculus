//! Measuring one evaluation.

use std::fmt;

use lambda_reduce::machine::normalize;
use lambda_reduce::{Fuel, MachineMetrics, Stepper, StepperMetrics, Strategy};
use lambda_term::analysis::{Measurements, measure as measure_term};
use lambda_term::traversal::{FoldMemo, Folded, fold};
use lambda_term::{TermId, TermStore};

/// How much reduction a measurement may spend.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Budget {
    /// The beta-steps the machine may take. A term that needs more cannot be
    /// measured at all.
    pub machine: Fuel,
    /// The beta-steps the normal-order stepper may take. A term that needs
    /// more is still measured, without its normal-order cost. Zero skips
    /// the stepper.
    pub normal_order: Fuel,
    /// The number of nodes the stepper may add to its store. The stepper
    /// rebuilds the term around every redex it contracts, so on a large term
    /// even a few steps are expensive; this bounds its time and memory
    /// where the number of steps alone does not.
    pub normal_order_nodes: usize,
}

impl Budget {
    /// Ten million beta-steps for the machine. Twenty thousand beta-steps
    /// and half a million nodes for the stepper, which is slower by orders
    /// of magnitude and keeps every intermediate term.
    pub const DEFAULT: Self = Self {
        machine: Fuel::steps(10_000_000),
        normal_order: Fuel::steps(20_000),
        normal_order_nodes: 500_000,
    };

    /// A budget for the machine only.
    #[must_use]
    pub const fn machine_only(machine: Fuel) -> Self {
        Self { machine, normal_order: Fuel::steps(0), normal_order_nodes: 0 }
    }
}

impl Default for Budget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// What it costs to reduce a term to normal form. See the
/// [module documentation](super) for what each number means.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cost {
    /// The term that was reduced, measured before reduction.
    pub term: Measurements,
    /// What the machine did: beta-steps with sharing, instructions, thunks.
    pub machine: MachineMetrics,
    /// What normal-order reduction did, one step at a time and without
    /// sharing: beta-steps and substitutions. `None` if it was skipped or
    /// did not finish within its budget.
    pub normal_order: Option<StepperMetrics>,
    /// The normal form, measured.
    pub result: Measurements,
}

/// Why a term could not be measured.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CostError {
    /// The machine did not reach a normal form within its budget.
    OutOfFuel {
        /// The beta-steps the machine was allowed.
        fuel: Fuel,
    },
    /// The machine and the stepper arrived at different normal forms. One of
    /// the engines is wrong: this is a defect in `lambda-reduce`, never a
    /// property of the term.
    EnginesDisagree,
}

/// Measures the reduction of `term` to normal form.
///
/// The measurement works on a private copy of the term, so `store` is left
/// untouched: neither the normal form nor the stepper's intermediate terms
/// are added to it.
///
/// # Errors
///
/// Fails if the machine needs more beta-steps than `budget` allows it.
pub fn measure(store: &TermStore, term: TermId, budget: Budget) -> Result<Cost, CostError> {
    let mut scratch = TermStore::new();
    let term = transplant(store, term, &mut scratch);
    let term_measurements = measure_term(&scratch, term);

    // The stepper goes first so that the nodes it reports as created are
    // not ones the machine left behind.
    let stepped = step_in_normal_order(&mut scratch, term, budget);

    let reduction = normalize(&mut scratch, term, budget.machine);
    let Some(normal_form) = reduction.finished() else {
        return Err(CostError::OutOfFuel { fuel: budget.machine });
    };
    if stepped.is_some_and(|(stepped_to, _)| stepped_to != normal_form) {
        return Err(CostError::EnginesDisagree);
    }
    Ok(Cost {
        term: term_measurements,
        machine: reduction.metrics,
        normal_order: stepped.map(|(_, metrics)| metrics),
        result: measure_term(&scratch, normal_form),
    })
}

/// Reduces `term` in normal order, one step at a time, and returns the
/// normal form and what it cost; `None` if that does not fit the budget.
fn step_in_normal_order(
    store: &mut TermStore,
    term: TermId,
    budget: Budget,
) -> Option<(TermId, StepperMetrics)> {
    if budget.normal_order.get() == 0 {
        return None;
    }
    let nodes_before = store.len();
    let mut stepper = Stepper::new(Strategy::NormalOrder);
    let mut metrics = StepperMetrics::default();
    let mut current = term;
    loop {
        let nodes_created = store.len() - nodes_before;
        if metrics.beta_steps == budget.normal_order.get()
            || nodes_created > budget.normal_order_nodes
        {
            // Out of budget, unless the term happens to be normal by now.
            metrics.nodes_created = nodes_created as u64;
            return store.is_normal(current).then_some((current, metrics));
        }
        let Some(step) = stepper.step(store, current) else {
            metrics.nodes_created = nodes_created as u64;
            return Some((current, metrics));
        };
        metrics.beta_steps += 1;
        metrics.substitutions = metrics.substitutions.saturating_add(step.occurrences);
        current = step.term;
    }
}

/// Copies `term` from one store into another, keeping its sharing.
fn transplant(source: &TermStore, term: TermId, target: &mut TermStore) -> TermId {
    let mut copies: FoldMemo<TermId> = FoldMemo::default();
    fold(source, term, &mut copies, |_, folded| match folded {
        Folded::Var(index) => target.var(index),
        Folded::Abs(body) => target.abs(body),
        Folded::App(function, argument) => target.app(function, argument),
    })
}

impl fmt::Display for CostError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfFuel { fuel } => {
                write!(formatter, "no normal form within {} beta-steps", fuel.get())
            }
            Self::EnginesDisagree => {
                formatter.write_str("the machine and the stepper reached different normal forms")
            }
        }
    }
}

impl std::error::Error for CostError {}
