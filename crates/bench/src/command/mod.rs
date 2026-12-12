//! The `lambda-bench` command.
//!
//! [`execute`] is the whole command as a function of its arguments and the
//! two streams it writes to, so that tests can run it; the binary only
//! hands it the real ones.

mod arguments;
mod listing;
mod selection;
mod usage;

use std::fs::File;
use std::io::{self, BufWriter, Write};

pub use self::arguments::{ArgumentError, Command, RunCommand, parse};
pub use self::selection::{NoMatch, select};
use crate::error::Error;
use crate::measure::{Profile, SizeChoice, measure_all_with};
use crate::report;
use crate::workload::{self, Workload};

/// How a command ended, when it could be carried out at all.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Status {
    /// Everything that was asked for was done, and every workload that was
    /// measured gave the right result.
    Succeeded,
    /// The report was written, and it says that at least one workload
    /// failed.
    WorkloadsFailed,
}

/// Carries out the command given by `arguments` (without the program's
/// name) on [every workload](workload::all).
///
/// The report, the list or the usage text goes to `output`; `progress` is
/// told which workload is being measured.
///
/// # Errors
///
/// Fails if the arguments cannot be understood, if a filter selects no
/// workload, or if the report cannot be written.
pub fn execute(
    arguments: impl IntoIterator<Item = String>,
    output: &mut impl Write,
    progress: &mut impl Write,
) -> Result<Status, Error> {
    execute_on(workload::all(), arguments, output, progress)
}

/// [`execute`] with `workloads` in place of the workloads of this crate.
///
/// # Errors
///
/// Fails where [`execute`] does.
pub fn execute_on(
    workloads: Vec<Workload>,
    arguments: impl IntoIterator<Item = String>,
    output: &mut impl Write,
    progress: &mut impl Write,
) -> Result<Status, Error> {
    let to_output = |error: io::Error| Error::Write { destination: "the output".to_owned(), error };
    match parse(arguments)? {
        Command::Help => {
            usage::write(output).map_err(to_output)?;
            Ok(Status::Succeeded)
        }
        Command::List { filters } => {
            let selected = select(workloads, &filters)?;
            listing::write(&selected, output).map_err(to_output)?;
            Ok(Status::Succeeded)
        }
        Command::Run(command) => {
            let selected = select(workloads, &command.filters)?;
            // Progress is a courtesy: a stream that cannot take it is no
            // reason to stop measuring.
            if Profile::current() == Profile::Debug && command.options.size != SizeChoice::Quick {
                let _ = writeln!(
                    progress,
                    "lambda-bench: this is a debug build; its times say nothing about speed"
                );
            }
            let total = selected.len();
            let mut position = 0;
            let report = measure_all_with(&selected, command.options, |workload| {
                position += 1;
                let _ = writeln!(progress, "[{position}/{total}] {}", workload.name);
            });
            report::write(&report, command.format, output).map_err(to_output)?;
            for (format, path) in &command.files {
                let to_file = |error: io::Error| Error::Write {
                    destination: format!("`{}`", path.display()),
                    error,
                };
                let mut file = BufWriter::new(File::create(path).map_err(to_file)?);
                report::write(&report, *format, &mut file).map_err(to_file)?;
                file.flush().map_err(to_file)?;
            }
            Ok(if report.failures().next().is_some() {
                Status::WorkloadsFailed
            } else {
                Status::Succeeded
            })
        }
    }
}
