//! The machine, run in slices and decoded in between.

use lambda_reduce::{Machine, MachineOptions, Outcome, ReadBackLimit};
use lambda_term::{TermId, TermStore};

use super::{Form, Fuel, Metrics, Observation, Run, Watch, remaining_after, slice};
use crate::error::Error;

/// Runs the machine on `term`, reading back no more than `read_back` steps.
///
/// Unwatched, the machine runs through. Watched, it runs as many
/// beta-steps as lie between two looks, is paused, and the term its state
/// stands for is read out of it, in full or as its shared form: the
/// machine never holds a state that is not some term the original reduces
/// to. The fuel and the limit on reading back are those of the whole run,
/// however it is sliced.
pub(super) fn run(
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
    read_back: ReadBackLimit,
    watch: Option<Watch<'_>>,
) -> Result<Run, Error> {
    let mut machine = Machine::new(store, term, MachineOptions::default())?;
    let Some(Watch { every, form, observer }) = watch else {
        let outcome = machine.run(store, fuel, read_back)?;
        return finished(&mut machine, store, outcome, Form::Term);
    };
    observer.observe(store, &Observation { beta_steps: 0, term, redex: None })?;
    let mut remaining = fuel;
    loop {
        let before = machine.metrics().beta_steps;
        let read_back_before = machine.metrics().read_back_steps;
        let read_back_left = read_back_after(read_back, read_back_before);
        let outcome = machine.run(store, slice(every, remaining), read_back_left)?;
        let beta_steps = machine.metrics().beta_steps;
        remaining = remaining_after(remaining, beta_steps - before);
        let run = finished(&mut machine, store, outcome, form)?;
        // Without a beta-step since the last look there is nothing new to see.
        if beta_steps > before {
            observer.observe(store, &Observation { beta_steps, term: run.term, redex: None })?;
        }
        // Only a slice that ran out of its fuel is followed by another.
        let sliced = matches!(outcome, Outcome::OutOfFuel(()));
        if !sliced || remaining.get() == 0 {
            return Ok(run);
        }
    }
}

/// What is left of the limit `read_back` after `taken` steps of reading
/// back. An unlimited limit stays unlimited.
fn read_back_after(read_back: ReadBackLimit, taken: u64) -> ReadBackLimit {
    if read_back == ReadBackLimit::UNLIMITED {
        read_back
    } else {
        ReadBackLimit::steps(read_back.get().saturating_sub(taken))
    }
}

/// What the machine has arrived at: its result, or its paused state in
/// `form`. After the last step the shared form is the result itself.
fn finished(
    machine: &mut Machine,
    store: &mut TermStore,
    outcome: Outcome,
    form: Form,
) -> Result<Run, Error> {
    let term = match (outcome, form) {
        (Outcome::Finished(result), _) => result,
        (Outcome::OutOfFuel(()) | Outcome::OutOfReadBack(()), Form::Term) => {
            machine.reduct(store)?.term
        }
        (Outcome::OutOfFuel(()) | Outcome::OutOfReadBack(()), Form::SharedForm(limit)) => {
            machine.shared_form(store, limit)?.term()
        }
    };
    Ok(Run { term, ending: outcome.into(), metrics: Metrics::Machine(*machine.metrics()) })
}
