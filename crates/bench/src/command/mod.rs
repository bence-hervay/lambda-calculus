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
use std::path::{Path, PathBuf};

pub use self::arguments::{
    ArgumentError, Command, CompareCommand, ReferenceCommand, RunCommand, parse,
};
pub use self::selection::{NoMatch, select};
use crate::compare::{Record, Source, compare};
use crate::error::Error;
use crate::measure::{Profile, SizeChoice, measure_all_with};
use crate::reference::measure_beside;
use crate::report::{self, Format};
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

impl Status {
    /// The number the process exits with: that of `lambda` for a command
    /// that did what was asked, 0, or for a check that did not hold, 5.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::Succeeded => 0,
            Self::WorkloadsFailed => 5,
        }
    }
}

/// Carries out the command given by `arguments` (without the program's
/// name) on [every workload](workload::all).
///
/// The report, the list or the usage text goes to `output`; `progress` is
/// told which workload is being measured.
///
/// With `--before` and `--after` nothing is measured: the reports named
/// there are read and the [comparison](crate::compare) is written instead.
/// With `--reference` the machine is measured beside Tromp's `nf`, and
/// [that comparison](crate::reference) is written.
///
/// # Errors
///
/// Fails if the arguments cannot be understood, if a filter selects no
/// workload, if a report to compare cannot be read, if the reference does
/// not run, or if the report cannot be written.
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
        Command::Help(text) => {
            output.write_all(text.as_bytes()).map_err(to_output)?;
            Ok(Status::Succeeded)
        }
        Command::List { filters } => {
            let selected = select(workloads, &filters)?;
            listing::write(&selected, output).map_err(to_output)?;
            Ok(Status::Succeeded)
        }
        Command::Run(command) => {
            let selected = select(workloads, &command.filters)?;
            warn_if_debug(command.options.size, progress);
            let total = selected.len();
            let mut position = 0;
            let report = measure_all_with(&selected, command.options, |workload| {
                position += 1;
                let _ = writeln!(progress, "[{position}/{total}] {}", workload.name);
            });
            report::write(&report, command.format, output).map_err(to_output)?;
            write_files(&command.files, |format, file| report::write(&report, format, file))?;
            Ok(if report.failures().next().is_some() {
                Status::WorkloadsFailed
            } else {
                Status::Succeeded
            })
        }
        Command::Reference(command) => {
            let selected = select(workloads, &command.filters)?;
            warn_if_debug(command.options.size, progress);
            let total = selected.len();
            let mut position = 0;
            let report =
                measure_beside(&selected, &command.reference, command.options, |workload| {
                    position += 1;
                    let _ = writeln!(progress, "[{position}/{total}] {}", workload.name);
                })?;
            report::reference::write(&report, command.format, output).map_err(to_output)?;
            write_files(&command.files, |format, file| {
                report::reference::write(&report, format, file)
            })?;
            Ok(if report.failures().next().is_some() {
                Status::WorkloadsFailed
            } else {
                Status::Succeeded
            })
        }
        Command::Compare(command) => {
            let mut comparison = compare(&sources(&command.before)?, &sources(&command.after)?);
            // As for a run: a filter that selects nothing is most likely a
            // misspelt name.
            for filter in &command.filters {
                if !comparison.rows.iter().any(|row| row.name.contains(filter.as_str())) {
                    let known = comparison.rows.into_iter().map(|row| row.name).collect();
                    return Err(NoMatch { filter: filter.clone(), known }.into());
                }
            }
            if !command.filters.is_empty() {
                let filters = &command.filters;
                let selected =
                    |name: &str| filters.iter().any(|filter| name.contains(filter.as_str()));
                comparison.rows.retain(|row| selected(&row.name));
            }
            report::comparison::write(&comparison, command.format, output).map_err(to_output)?;
            write_files(&command.files, |format, file| {
                report::comparison::write(&comparison, format, file)
            })?;
            Ok(Status::Succeeded)
        }
    }
}

/// Warns on `progress` that the times of a debug build mean nothing, unless
/// the workloads run at their quick sizes, which are no measurement anyway.
/// Progress is a courtesy: a stream that cannot take it is no reason to
/// stop measuring.
fn warn_if_debug(size: SizeChoice, progress: &mut impl Write) {
    if Profile::current() == Profile::Debug && size != SizeChoice::Quick {
        let _ = writeln!(
            progress,
            "lambda-bench: this is a debug build; its times say nothing about speed"
        );
    }
}

/// Reads the reports at `paths`, each under the name of its path.
fn sources(paths: &[PathBuf]) -> Result<Vec<Source>, Error> {
    let source = |path: &PathBuf| {
        let label = path.display().to_string();
        let text = std::fs::read_to_string(path)
            .map_err(|error| Error::Read { path: label.clone(), error })?;
        let record =
            Record::read(&text).map_err(|error| Error::Record { path: label.clone(), error })?;
        Ok(Source { label, record })
    };
    paths.iter().map(source).collect()
}

/// Writes to each of `files` what `write` writes in the file's format.
fn write_files(
    files: &[(Format, PathBuf)],
    write: impl Fn(Format, &mut BufWriter<File>) -> io::Result<()>,
) -> Result<(), Error> {
    for (format, path) in files {
        let path: &Path = path;
        let to_file =
            |error: io::Error| Error::Write { destination: format!("`{}`", path.display()), error };
        let mut file = BufWriter::new(File::create(path).map_err(to_file)?);
        write(*format, &mut file).map_err(to_file)?;
        file.flush().map_err(to_file)?;
    }
    Ok(())
}
