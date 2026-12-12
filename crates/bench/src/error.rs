//! The errors of the command as a whole.

use std::fmt;
use std::io;

use crate::command::{ArgumentError, NoMatch};
use crate::compare::RecordError;
use crate::reference::ReferenceError;

/// Why the command could not be carried out. A workload that fails is not
/// one of these: it is a line of the report.
#[derive(Debug)]
pub enum Error {
    /// The command line cannot be understood.
    Arguments(ArgumentError),
    /// A filter selects no workload.
    Selection(NoMatch),
    /// The report could not be written.
    Write {
        /// Where it was to go, as it reads in a sentence.
        destination: String,
        /// What went wrong.
        error: io::Error,
    },
    /// A report that was to be compared could not be read.
    Read {
        /// The file, as it was given.
        path: String,
        /// What went wrong.
        error: io::Error,
    },
    /// A file that was to be compared does not hold a report.
    Record {
        /// The file, as it was given.
        path: String,
        /// What is wrong with it.
        error: RecordError,
    },
    /// The reducer to measure beside the machine cannot be used.
    Reference(ReferenceError),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arguments(error) => error.fmt(formatter),
            Self::Selection(error) => error.fmt(formatter),
            Self::Write { destination, error } => {
                write!(formatter, "cannot write to {destination}: {error}")
            }
            Self::Read { path, error } => write!(formatter, "cannot read `{path}`: {error}"),
            Self::Record { path, error } => write!(formatter, "cannot compare `{path}`: {error}"),
            Self::Reference(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Arguments(error) => Some(error),
            Self::Selection(error) => Some(error),
            Self::Write { error, .. } | Self::Read { error, .. } => Some(error),
            Self::Record { error, .. } => Some(error),
            Self::Reference(error) => Some(error),
        }
    }
}

impl From<ArgumentError> for Error {
    fn from(error: ArgumentError) -> Self {
        Self::Arguments(error)
    }
}

impl From<ReferenceError> for Error {
    fn from(error: ReferenceError) -> Self {
        Self::Reference(error)
    }
}

impl From<NoMatch> for Error {
    fn from(error: NoMatch) -> Self {
        Self::Selection(error)
    }
}
