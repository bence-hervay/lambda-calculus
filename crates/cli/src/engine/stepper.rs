//! The stepper, one strategy at a time.

use lambda_reduce::stepper::Step;
use lambda_reduce::{Reducer, Stepper, StepperMetrics, Strategy};
use lambda_term::{TermId, TermStore};

use super::{Fuel, Interval, Metrics, Observation, Run, Watch, remaining_after, slice};
use crate::error::Error;
use lambda_reduce::Outcome;

/// Runs the stepper on `term` in the order of `strategy`.
///
/// Watched, the run is made of slices as long as the interval between two
/// looks, and the costs of the slices add up to the cost of the run. With
/// a look after every step, each look also says which redex was
/// contracted.
pub(super) fn run(
    store: &mut TermStore,
    term: TermId,
    strategy: Strategy,
    fuel: Fuel,
    watch: Option<Watch<'_>>,
) -> Result<Run, Error> {
    let mut stepper = Stepper::new(strategy);
    let Some(Watch { every, observer }) = watch else {
        let reduction = stepper.reduce(store, term, fuel);
        return Ok(Run {
            term: reduction.term,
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
        let reduction =
            stepper.reduce_observed(store, current, slice(every, remaining), |_, step| {
                last = Some(*step);
            });
        let taken = reduction.metrics.beta_steps;
        metrics.beta_steps += taken;
        metrics.substitutions =
            metrics.substitutions.saturating_add(reduction.metrics.substitutions);
        metrics.nodes_created += reduction.metrics.nodes_created;
        remaining = remaining_after(remaining, taken);
        current = reduction.term;
        // Without a beta-step since the last look there is nothing new to see.
        if taken > 0 {
            let redex = last.filter(|_| every == Interval::EVERY_STEP).map(|step| step.redex);
            let observation = Observation { beta_steps: metrics.beta_steps, term: current, redex };
            observer.observe(store, &observation)?;
        }
        if reduction.outcome == Outcome::Finished || remaining.get() == 0 {
            return Ok(Run {
                term: current,
                ending: reduction.outcome.into(),
                metrics: Metrics::Stepper(metrics),
            });
        }
    }
}
