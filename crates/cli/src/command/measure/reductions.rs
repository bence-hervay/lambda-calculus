//! What reducing a term costs, on every engine.

use std::io::{self, Write};

use crate::engine::{ReadBackLimit, Run, Selection, Task};
use crate::error::Error;
use crate::limit::Limit;
use crate::report::{JsonWriter, Record, Value};
use crate::term::Loaded;

/// What one engine made of the term.
pub(super) struct Reduction {
    task: Task,
    attempt: Attempt,
}

/// What came of asking an engine to reduce the term.
enum Attempt {
    /// The engine ran: to an end of its own, to the end of its fuel, or
    /// as far as it is run.
    Ran(Run),
    /// The engine did not take the term.
    Refused {
        /// Why, as a sentence.
        reason: String,
    },
}

/// Reduces the term with every engine there is, each on a copy of the
/// store, so that no run finds the terms of another already built.
///
/// `fuel` is the fuel of every run, or `None` for the default of each
/// engine, and `read_back` the machine's limit on reading back.
///
/// # Errors
///
/// Fails if an engine cannot be started. An engine that refuses the term
/// is part of the report.
pub(super) fn measure(
    loaded: &Loaded,
    fuel: Option<Limit>,
    read_back: ReadBackLimit,
) -> Result<Vec<Reduction>, Error> {
    let mut reductions = Vec::new();
    for selection in Selection::all(read_back) {
        let task = Task::new(selection, fuel);
        let mut store = loaded.workspace.store.clone();
        let attempt = match task.reduce(&mut store, loaded.term, None) {
            Ok(run) => Attempt::Ran(run),
            Err(error @ Error::SpecificationRefused { .. }) => {
                Attempt::Refused { reason: error.to_string() }
            }
            Err(error) => return Err(error),
        };
        reductions.push(Reduction { task, attempt });
    }
    Ok(reductions)
}

impl Attempt {
    /// The outcome, and the reason of one that the name does not explain.
    fn record(&self) -> Record {
        let (outcome, reason) = match self {
            Self::Ran(run) => (run.ending.name(), run.ending.reason()),
            Self::Refused { reason } => ("refused", Some(reason.clone())),
        };
        let mut record = Record::new().with("outcome", Value::text(outcome));
        if let Some(reason) = reason {
            record.push("reason", Value::text(reason));
        }
        record
    }

    /// What the engine counted: nothing, if it did not run.
    fn metrics(&self) -> Record {
        match self {
            Self::Ran(run) => run.metrics.record(),
            Self::Refused { .. } => Record::new(),
        }
    }
}

impl Reduction {
    /// Writes the reduction as text: a blank line, a heading that names
    /// the engine, and under it the fuel, the machine's limit on reading
    /// back, the outcome and the metrics.
    pub(super) fn write_text(&self, writer: &mut dyn Write) -> io::Result<()> {
        writeln!(writer, "\nreduction by the {}", self.task.selection)?;
        let mut facts = Record::new();
        let task = self.task.record(&Value::text(Limit::UNLIMITED));
        let limits =
            task.fields().iter().filter(|(key, _)| key == "fuel" || key == "read_back_limit");
        for (key, value) in
            limits.chain(self.attempt.record().fields()).chain(self.attempt.metrics().fields())
        {
            facts.push(key.clone(), value.clone());
        }
        facts.write_text(writer, "  ")
    }

    /// Writes the reduction as a JSON object: the engine, its strategy,
    /// fuel and limit on reading back, the outcome, and the metrics as an
    /// object of their own.
    pub(super) fn write_json<Writer: Write>(
        &self,
        json: &mut JsonWriter<Writer>,
    ) -> io::Result<()> {
        json.begin_object()?;
        self.task.record(&Value::Absent).write_members(json)?;
        self.attempt.record().write_members(json)?;
        json.key("metrics")?;
        self.attempt.metrics().write_json(json)?;
        json.end_object()
    }
}
