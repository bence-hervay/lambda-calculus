//! `lambda corpus list`: the suites and how many cases each has.

use clap::Args;

use super::suite::Suite;
use crate::error::Error;
use crate::help::wrap;
use crate::report::{JsonWriter, Table, Value};
use crate::status::ExitStatus;
use crate::stream::Streams;

/// What `lambda corpus list --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap("List the suites of the corpus and how many cases each has.")
}

/// The command line of `lambda corpus list`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda corpus list | head -3\n\
                  \x20\x20suite                   cases\n\
                  \x20\x20combinators                36\n\
                  \x20\x20booleans                   31")]
pub struct Arguments {
    /// Report as JSON
    #[arg(long)]
    pub json: bool,
}

/// Carries out `lambda corpus list`.
///
/// # Errors
///
/// Fails if a suite does not read, or if the list cannot be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    let mut table = Table::new(["suite", "cases"]);
    for suite in Suite::all() {
        table.push([Value::text(suite.name()), Value::size(suite.case_count()?)]);
    }
    if arguments.json {
        table.write_json(&mut JsonWriter::new(&mut *streams.output))?;
    } else {
        table.write_text(streams.output)?;
    }
    Ok(ExitStatus::Success)
}
