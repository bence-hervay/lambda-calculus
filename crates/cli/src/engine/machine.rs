//! The machine, run in slices and decoded in between.

use lambda_reduce::{Machine, MachineOptions, Outcome, ReadBackLimit, SharedFormOptions};
use lambda_term::{TermId, TermStore};

use super::{Form, Fuel, Metrics, Observation, Plan, Run, remaining_after};
use crate::error::Error;

/// Runs the machine on `term`, reading back no more than `read_back` steps.
///
/// Unwatched, the machine runs through. Watched, it runs as many
/// beta-steps as lie between two looks, is paused, and the term its state
/// stands for is read out of it, in full or as its shared form: the
/// machine never holds a state that is not some term the original reduces
/// to. A shared form looked at between two slices is written into a store
/// of its own, dropped after the look, so that the run's store does not
/// keep every look. The fuel and the limit on reading back are those of
/// the whole run, however it is sliced.
pub(super) fn run(
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
    read_back: ReadBackLimit,
    plan: Option<Plan<'_>>,
) -> Result<Run, Error> {
    let mut machine = Machine::new(store, term, MachineOptions::default())?;
    let Some(Plan { looks, form, observer }) = plan else {
        let outcome = machine.run(store, fuel, read_back)?;
        return finished(&mut machine, store, outcome, Form::Term);
    };
    observer.observe(store, &Observation { beta_steps: 0, term, redex: None })?;
    let mut remaining = fuel;
    loop {
        let before = machine.metrics().beta_steps;
        let read_back_before = machine.metrics().read_back_steps;
        let read_back_left = read_back_after(read_back, read_back_before);
        let outcome = machine.run(store, looks.slice(before, remaining), read_back_left)?;
        let beta_steps = machine.metrics().beta_steps;
        remaining = remaining_after(remaining, beta_steps - before);
        // Without a beta-step since the last look there is nothing new to see.
        let new = beta_steps > before;
        // Only a slice that ran out of its fuel is followed by another.
        let sliced = matches!(outcome, Outcome::OutOfFuel(()));
        if !sliced || remaining.get() == 0 {
            let run = finished(&mut machine, store, outcome, form)?;
            if new {
                observer
                    .observe(store, &Observation { beta_steps, term: run.term, redex: None })?;
            }
            return Ok(run);
        }
        if new {
            match form {
                Form::Term => {
                    let term = machine.reduct(store)?.term;
                    observer.observe(store, &Observation { beta_steps, term, redex: None })?;
                }
                Form::SharedForm(limit, copied_values) => {
                    let mut look = TermStore::new();
                    let options = SharedFormOptions { copied_values };
                    let form = machine.shared_form_into_with(store, &mut look, limit, options)?;
                    let term = form.term();
                    observer.observe(&look, &Observation { beta_steps, term, redex: None })?;
                }
            }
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
        (
            Outcome::OutOfFuel(()) | Outcome::OutOfReadBack(()),
            Form::SharedForm(limit, copied_values),
        ) => {
            let options = SharedFormOptions { copied_values };
            machine.shared_form_with(store, limit, options)?.term()
        }
    };
    Ok(Run { term, ending: outcome.into(), metrics: Metrics::Machine(*machine.metrics()) })
}
