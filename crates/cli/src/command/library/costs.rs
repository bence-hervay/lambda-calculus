//! `lambda library costs`: measured costs of arithmetic.

use clap::Args;
use lambda_library::StandardLibrary;
use lambda_library::cost::{CostTable, Measurement, Row};

use crate::error::Error;
use crate::help::wrap;
use crate::report::{JsonWriter, Table, Value};
use crate::status::ExitStatus;
use crate::stream::Streams;

/// What `lambda library costs --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Measure what arithmetic costs on Church and on binary numerals.\n\n\
         Each row is one operation on one number in one kind of numeral, reduced to \
         normal form: the beta-steps, instructions and thunks of the machine, the \
         beta-steps and substitutions of normal-order reduction where it finishes \
         within its budget (`-` where it does not), and the size of the result. The \
         measurements are made when the command runs and take a few seconds; they are \
         the same on every run. A measurement that does not fit its budget ends the \
         command with status 5: a component has become far more expensive than it was.",
    )
}

/// The command line of `lambda library costs`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda library costs --json | head -12\n\
                  \x20\x20[\n\
                  \x20\x20\x20\x20{\n\
                  \x20\x20\x20\x20\x20\x20\"operation\": \"n + 1\",\n\
                  \x20\x20\x20\x20\x20\x20\"n\": 15,\n\
                  \x20\x20\x20\x20\x20\x20\"numerals\": \"church\",\n\
                  \x20\x20\x20\x20\x20\x20\"machine_beta_steps\": 3,\n\
                  \x20\x20\x20\x20\x20\x20\"instructions\": 41,\n\
                  \x20\x20\x20\x20\x20\x20\"thunks_created\": 16,\n\
                  \x20\x20\x20\x20\x20\x20\"normal_order_beta_steps\": 3,\n\
                  \x20\x20\x20\x20\x20\x20\"substitutions\": 17,\n\
                  \x20\x20\x20\x20\x20\x20\"result_tree_nodes\": 35\n\
                  \x20\x20\x20\x20},")]
pub struct Arguments {
    /// Report as JSON
    #[arg(long)]
    pub json: bool,
}

/// Carries out `lambda library costs`.
///
/// # Errors
///
/// Fails if a measurement does not fit its budget, or if the table cannot
/// be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let costs = CostTable::standard(&mut library, &components)?;
    let mut table = Table::new([
        "operation",
        "n",
        "numerals",
        "machine_beta_steps",
        "instructions",
        "thunks_created",
        "normal_order_beta_steps",
        "substitutions",
        "result_tree_nodes",
    ]);
    for Row { operation, number, numerals, measurement } in &costs.rows {
        let Measurement { term: _, machine, normal_order, result } = measurement;
        let normal_order = normal_order.measured();
        let optional = |count: Option<u64>| count.map_or(Value::Absent, Value::Count);
        table.push([
            Value::text(operation.formula()),
            Value::Count(*number),
            Value::text(numerals.name()),
            Value::Count(machine.beta_steps),
            Value::Count(machine.instructions),
            Value::Count(machine.thunks_created),
            optional(normal_order.map(|metrics| metrics.beta_steps)),
            optional(normal_order.map(|metrics| metrics.substitutions)),
            Value::saturating(result.tree_nodes),
        ]);
    }
    if arguments.json {
        table.write_json(&mut JsonWriter::new(&mut *streams.output))?;
    } else {
        table.write_text(streams.output)?;
    }
    Ok(ExitStatus::Success)
}
