//! The errors of the command as a whole.

use std::fmt;
use std::io;

use crate::command::{ArgumentError, NoMatch};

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
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arguments(error) => error.fmt(formatter),
            Self::Selection(error) => error.fmt(formatter),
            Self::Write { destination, error } => {
                write!(formatter, "cannot write to {destination}: {error}")
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Arguments(error) => Some(error),
            Self::Selection(error) => Some(error),
            Self::Write { error, .. } => Some(error),
        }
    }
}

impl From<ArgumentError> for Error {
    fn from(error: ArgumentError) -> Self {
        Self::Arguments(error)
    }
}

impl From<NoMatch> for Error {
    fn from(error: NoMatch) -> Self {
        Self::Selection(error)
    }
}
