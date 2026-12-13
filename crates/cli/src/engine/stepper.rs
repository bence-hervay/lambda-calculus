//! The stepper, one strategy at a time.

use lambda_reduce::stepper::Step;
use lambda_reduce::{Reducer, Stepper, StepperMetrics, Strategy};
use lambda_term::{TermId, TermStore};

use super::{Fuel, Metrics, Observation, Plan, Run, remaining_after};
use crate::error::Error;

/// Runs the stepper on `term` in the order of `strategy`.
///
/// Watched, the run is made of slices, each up to the next look, and the
/// costs of the slices add up to the cost of the run. A look its schedule
/// puts one step after the look before also says which redex was
/// contracted.
pub(super) fn run(
    store: &mut TermStore,
    term: TermId,
    strategy: Strategy,
    fuel: Fuel,
    plan: Option<Plan<'_>>,
) -> Result<Run, Error> {
    let mut stepper = Stepper::new(strategy);
    let Some(Plan { looks, observer, .. }) = plan else {
        let reduction = stepper.reduce(store, term, fuel)?;
        return Ok(Run {
            term: reduction.term(),
            ending: reduction.outcome.into(),
            metrics: Metrics::Stepper(reduction.metrics),
        });
    };
    observer.observe(store, &Observation { beta_steps: 0, term, redex: None })?;
    let mut metrics = StepperMetrics::default();
    let mut current = term;
    let mut remaining = fuel;
    loop {
        let mut last: Option<Step> = None;
        let done = metrics.beta_steps;
        let reduction =
            stepper.reduce_observed(store, current, looks.slice(done, remaining), |_, step| {
                last = Some(*step);
            })?;
        let taken = reduction.metrics.beta_steps;
        metrics.beta_steps += taken;
        metrics.substitutions =
            metrics.substitutions.saturating_add(reduction.metrics.substitutions);
        metrics.nodes_created += reduction.metrics.nodes_created;
        remaining = remaining_after(remaining, taken);
        current = reduction.term();
        // Without a beta-step since the last look there is nothing new to see.
        if taken > 0 {
            // A look the schedule puts one step after the one before, and not
            // one the end of the run brought forward, names its redex.
            let adjacent = looks.next_after(done) == Some(done + 1);
            let redex = last.filter(|_| adjacent).map(|step| step.redex);
            let observation = Observation { beta_steps: metrics.beta_steps, term: current, redex };
            observer.observe(store, &observation)?;
        }
        if reduction.is_finished() || remaining.get() == 0 {
            return Ok(Run {
                term: current,
                ending: reduction.outcome.into(),
                metrics: Metrics::Stepper(metrics),
            });
        }
    }
}
