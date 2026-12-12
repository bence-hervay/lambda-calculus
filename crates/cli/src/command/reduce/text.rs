//! The result, the trace and the metrics as lines of text.

use std::io::Write;
use std::path::Path;

use lambda_term::TermStore;

use super::{fits, outcome};
use crate::engine::{Interval, Observation, Observer, Run, Task, Watch};
use crate::error::Error;
use crate::limit::Limit;
use crate::report::Value;
use crate::stream::{Destination, Streams};
use crate::term::{Loaded, Notation};

/// Reduces the term and writes what was asked for as text: the term the
/// run arrived at, or with `every` the trace that ends with it, to the
/// file at `path` or else to the output; then, with `metrics`, what the
/// run cost, to the output.
pub(super) fn reduce(
    task: &Task,
    every: Option<Interval>,
    metrics: bool,
    notation: &Notation,
    loaded: &mut Loaded,
    path: Option<&Path>,
    streams: &mut Streams<'_>,
) -> Result<Run, Error> {
    let (run, shares_output) = match every {
        Some(every) => {
            // A trace is written while the reduction runs.
            let mut destination = Destination::open(path, streams.output)?;
            let shares_output = destination.is_standard();
            let mut trace =
                Trace { notation, redex: notation.without_names(), writer: &mut destination };
            let watch = Watch { every, observer: &mut trace };
            let run = task.reduce(&mut loaded.workspace.store, loaded.term, Some(watch))?;
            destination.finish()?;
            (run, shares_output)
        }
        None => {
            let run = task.reduce(&mut loaded.workspace.store, loaded.term, None)?;
            // A file is created only once there is something to put in it.
            let written = fits(notation, loaded, &run, streams.error)?;
            let mut destination = Destination::open(path, streams.output)?;
            let shares_output = destination.is_standard() && written;
            if written {
                let store = &loaded.workspace.store;
                notation.write_line(store, run.term, &mut destination)?;
            }
            destination.finish()?;
            (run, shares_output)
        }
    };
    if metrics {
        if shares_output {
            writeln!(streams.output)?;
        }
        let mut report = task.record(Value::text(Limit::UNLIMITED));
        report.push("outcome", outcome(&run));
        for (key, value) in run.metrics.record().fields() {
            report.push(key.clone(), value.clone());
        }
        report.write_text(streams.output, "")?;
    }
    Ok(run)
}

/// Writes every term it is shown on a line of its own, after the number
/// of beta-steps that led to it, and the redex of a step, where it is
/// known, on a line between the two terms of the step.
struct Trace<'run> {
    notation: &'run Notation,
    /// How a redex is written: as a term of its own.
    redex: Notation,
    writer: &'run mut dyn Write,
}

impl Observer for Trace<'_> {
    fn observe(&mut self, store: &TermStore, observation: &Observation) -> Result<(), Error> {
        if let Some(redex) = observation.redex {
            // A term over its limit is refused before its line is begun.
            self.redex.check(store, redex)?;
            self.writer.write_all(b"   redex ")?;
            self.redex.write(store, redex, self.writer)?;
            self.writer.write_all(b"\n")?;
        }
        self.notation.check(store, observation.term)?;
        write!(self.writer, "{}: ", observation.beta_steps)?;
        self.notation.write(store, observation.term, self.writer)?;
        self.writer.write_all(b"\n")?;
        Ok(())
    }
}
