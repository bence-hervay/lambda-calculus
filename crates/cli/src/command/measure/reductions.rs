//! What reducing a term costs, on every engine.

use std::io::{self, Write};

use crate::engine::{Run, Selection, Task, outcome_name};
use crate::error::Error;
use crate::limit::Limit;
use crate::report::{JsonWriter, Record, Value};
use crate::term::Loaded;

/// What one engine made of the term.
pub(super) struct Reduction {
    task: Task,
    ending: Ending,
}

/// How a run that was asked for ended.
enum Ending {
    /// The engine ran, to an end of its own or to the end of its fuel.
    Ran(Run),
    /// The engine did not take the term, or gave up on it.
    Stopped {
        /// `refused` or `outgrown`.
        outcome: &'static str,
        /// Why, as a sentence.
        reason: String,
    },
}

/// Reduces the term with every engine there is, each on a copy of the
/// store, so that no run finds the terms of another already built.
///
/// `fuel` is the fuel of every run, or `None` for the default of each
/// engine.
///
/// # Errors
///
/// Fails if an engine cannot be started. An engine that refuses the term
/// or gives up on it is part of the report.
pub(super) fn measure(loaded: &Loaded, fuel: Option<Limit>) -> Result<Vec<Reduction>, Error> {
    let mut reductions = Vec::new();
    for selection in Selection::all() {
        let task = Task::new(selection, fuel);
        let mut store = loaded.workspace.store.clone();
        let ending = match task.reduce(&mut store, loaded.term, None) {
            Ok(run) => Ending::Ran(run),
            Err(error) => {
                let outcome = match &error {
                    Error::SpecificationRefused { .. } => "refused",
                    Error::SpecificationOutgrown { .. } => "outgrown",
                    _ => return Err(error),
                };
                Ending::Stopped { outcome, reason: error.to_string() }
            }
        };
        reductions.push(Reduction { task, ending });
    }
    Ok(reductions)
}

impl Ending {
    /// The outcome, and the reason of one that is not the engine's own.
    fn record(&self) -> Record {
        match self {
            Self::Ran(run) => Record::new().with("outcome", Value::text(outcome_name(run.outcome))),
            Self::Stopped { outcome, reason } => Record::new()
                .with("outcome", Value::text(*outcome))
                .with("reason", Value::text(reason.clone())),
        }
    }

    /// What the engine counted: nothing, if it did not run.
    fn metrics(&self) -> Record {
        match self {
            Self::Ran(run) => run.metrics.record(),
            Self::Stopped { .. } => Record::new(),
        }
    }
}

impl Reduction {
    /// Writes the reduction as text: a blank line, a heading that names
    /// the engine, and under it the fuel, the outcome and the metrics.
    pub(super) fn write_text(&self, writer: &mut dyn Write) -> io::Result<()> {
        writeln!(writer, "\nreduction by the {}", self.task.selection)?;
        let mut facts = Record::new();
        let task = self.task.record(Value::text(Limit::UNLIMITED));
        let fuel = task.fields().iter().filter(|(key, _)| key == "fuel");
        for (key, value) in
            fuel.chain(self.ending.record().fields()).chain(self.ending.metrics().fields())
        {
            facts.push(key.clone(), value.clone());
        }
        facts.write_text(writer, "  ")
    }

    /// Writes the reduction as a JSON object: the engine, its strategy
    /// and fuel, the outcome, and the metrics as an object of their own.
    pub(super) fn write_json<Writer: Write>(
        &self,
        json: &mut JsonWriter<Writer>,
    ) -> io::Result<()> {
        json.begin_object()?;
        self.task.record(Value::Absent).write_members(json)?;
        self.ending.record().write_members(json)?;
        json.key("metrics")?;
        self.ending.metrics().write_json(json)?;
        json.end_object()
    }
}
