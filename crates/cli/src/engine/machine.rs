//! The machine, run in slices and decoded in between.

use lambda_reduce::{Machine, MachineOptions, Outcome, ReadBackLimit};
use lambda_term::{TermId, TermStore};

use super::{Fuel, Metrics, Observation, Run, Watch, remaining_after, slice};
use crate::error::Error;

/// Runs the machine on `term`.
///
/// Unwatched, the machine runs through. Watched, it runs as many
/// beta-steps as lie between two looks, is paused, and the term its state
/// stands for is read out of it: the machine never holds a state that is
/// not some term the original reduces to.
pub(super) fn run(
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
    watch: Option<Watch<'_>>,
) -> Result<Run, Error> {
    let mut machine = Machine::new(store, term, MachineOptions::default())?;
    let Some(Watch { every, observer }) = watch else {
        let outcome = machine.run(store, fuel, ReadBackLimit::UNLIMITED)?;
        return finished(&mut machine, store, outcome);
    };
    observer.observe(store, &Observation { beta_steps: 0, term, redex: None })?;
    let mut remaining = fuel;
    loop {
        let before = machine.metrics().beta_steps;
        let outcome = machine.run(store, slice(every, remaining), ReadBackLimit::UNLIMITED)?;
        let beta_steps = machine.metrics().beta_steps;
        remaining = remaining_after(remaining, beta_steps - before);
        let run = finished(&mut machine, store, outcome)?;
        // Without a beta-step since the last look there is nothing new to see.
        if beta_steps > before {
            observer.observe(store, &Observation { beta_steps, term: run.term, redex: None })?;
        }
        if outcome.is_finished() || remaining.get() == 0 {
            return Ok(run);
        }
    }
}

/// What the machine has arrived at: its result, or the term its paused
/// state stands for.
fn finished(machine: &mut Machine, store: &mut TermStore, outcome: Outcome) -> Result<Run, Error> {
    let term = match outcome {
        Outcome::Finished(result) => result,
        Outcome::OutOfFuel(()) => machine.snapshot(store)?.term,
        Outcome::OutOfReadBack(()) => unreachable!("reading back is not limited"),
    };
    Ok(Run { term, ending: outcome.into(), metrics: Metrics::Machine(*machine.metrics()) })
}
