//! Why a saved run could not be kept or read back.

use std::fmt;

use super::RunKey;
use crate::run::journal::{JournalFileError, RecordError};

/// Why a run could not be saved, or read back as the run asked for.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SavedRunError {
    /// The bytes do not begin as a saved run does.
    NotASavedRun,
    /// A saved run of another version of the format.
    Version {
        /// The version the file is in.
        found: u32,
        /// The version this reads.
        read: u32,
    },
    /// A run saved under another key: made from other inputs or by
    /// another program.
    OtherRun {
        /// The key it was saved under.
        saved: RunKey,
        /// The key asked for.
        asked: RunKey,
    },
    /// The bytes end before `what`.
    Truncated {
        /// Where they end.
        offset: usize,
        /// What was being read.
        what: &'static str,
    },
    /// Its journal cannot be read.
    Journal(JournalFileError),
    /// The run's journal could not record an application, and is not kept.
    Incomplete(RecordError),
    /// The file could not be read or written.
    Io {
        /// The file.
        path: String,
        /// What the system said.
        message: String,
    },
}

impl fmt::Display for SavedRunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotASavedRun => formatter.write_str("the bytes are not a saved run"),
            Self::Version { found, read } => {
                write!(formatter, "a saved run of version {found}, and this reads version {read}")
            }
            Self::OtherRun { saved, asked } => write!(
                formatter,
                "the run was saved under the key {saved}, made from other inputs or by another \
                 program than the key {asked} asked for"
            ),
            Self::Truncated { offset, what } => {
                write!(formatter, "the saved run ends at byte {offset}, before {what}")
            }
            Self::Journal(error) => write!(formatter, "the saved run's journal: {error}"),
            Self::Incomplete(error) => {
                write!(formatter, "the run's journal is incomplete: {error}")
            }
            Self::Io { path, message } => write!(formatter, "{path}: {message}"),
        }
    }
}

impl std::error::Error for SavedRunError {}
