//! The result, the trace and the metrics as one JSON document.
//!
//! ```json
//! {
//!   "engine": "stepper",
//!   "strategy": "normal-order",
//!   "fuel": 100000,
//!   "trace": [
//!     { "beta_steps": 0, "term": "(λa. a) (λa. a)", "redex": "(λa. a) (λa. a)" },
//!     { "beta_steps": 1, "term": "λa. a" }
//!   ],
//!   "outcome": "finished",
//!   "term": "λa. a",
//!   "metrics": { "beta_steps": 1, "substitutions": 1, "nodes_created": 0 }
//! }
//! ```
//!
//! Unlimited fuel is `null`, and so is a term that is not written. The
//! trace is there only if it was asked for, and it is written while the
//! reduction runs: a run that fails on the way leaves a document that
//! does not close, and an exit status that says so.

use std::io::Write;

use lambda_term::TermStore;

use super::{fits, outcome};
use crate::engine::{Interval, Observation, Observer, Run, Task, Watch};
use crate::error::Error;
use crate::report::{JsonWriter, Value};
use crate::stream::Streams;
use crate::term::{Loaded, Notation};

/// Reduces the term and writes the document to the output.
pub(super) fn reduce(
    task: &Task,
    every: Option<Interval>,
    notation: &Notation,
    loaded: &mut Loaded,
    streams: &mut Streams<'_>,
) -> Result<Run, Error> {
    let mut json = JsonWriter::new(&mut *streams.output);
    let run = match every {
        Some(every) => {
            json.begin_object()?;
            task.record(&Value::Absent).write_members(&mut json)?;
            json.key("trace")?;
            json.begin_array()?;
            let mut trace = Trace {
                notation,
                redex: notation.without_names(),
                json: &mut json,
                entry_is_open: false,
            };
            let watch = Watch { every, observer: &mut trace };
            let run = task.reduce(&mut loaded.workspace.store, loaded.term, Some(watch))?;
            trace.close_entry()?;
            json.end_array()?;
            run
        }
        // Without a trace nothing is written before the run has ended and
        // its term is known to fit: a refusal leaves no part of a document.
        None => task.reduce(&mut loaded.workspace.store, loaded.term, None)?,
    };
    let written = fits(notation, loaded, &run, streams.error)?;
    if every.is_none() {
        json.begin_object()?;
        task.record(&Value::Absent).write_members(&mut json)?;
    }
    json.key("outcome")?;
    outcome(&run).write_json(&mut json)?;
    json.key("term")?;
    if written {
        notation.write_json(&loaded.workspace.store, run.term, &mut json)?;
    } else {
        json.null()?;
    }
    json.key("metrics")?;
    run.metrics.record().write_json(&mut json)?;
    json.end_object()?;
    Ok(run)
}

/// Writes every term it is shown as an entry of the array that is open.
/// An entry stays open until the next look, which may know the redex that
/// was contracted in its term.
struct Trace<'run, Writer: Write> {
    notation: &'run Notation,
    /// How a redex is written: as a term of its own.
    redex: Notation,
    json: &'run mut JsonWriter<Writer>,
    entry_is_open: bool,
}

impl<Writer: Write> Trace<'_, Writer> {
    /// Closes the entry of the last term, if there is one.
    fn close_entry(&mut self) -> Result<(), Error> {
        if self.entry_is_open {
            self.json.end_object()?;
            self.entry_is_open = false;
        }
        Ok(())
    }
}

impl<Writer: Write> Observer for Trace<'_, Writer> {
    fn observe(&mut self, store: &TermStore, observation: &Observation) -> Result<(), Error> {
        // A term over its limit is refused before its entry is begun.
        self.notation.check(store, observation.term)?;
        if let Some(redex) = observation.redex {
            self.redex.check(store, redex)?;
            if self.entry_is_open {
                self.json.key("redex")?;
                self.redex.write_json(store, redex, self.json)?;
            }
        }
        self.close_entry()?;
        self.json.begin_object()?;
        self.entry_is_open = true;
        self.json.key("beta_steps")?;
        self.json.number(observation.beta_steps)?;
        self.json.key("term")?;
        self.notation.write_json(store, observation.term, self.json)
    }
}
