//! Why a journal file could not be read.

use std::fmt;

/// Why bytes could not be read as a journal, and where.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum JournalFileError {
    /// The bytes do not begin as a journal file does.
    NotAJournal,
    /// A journal file of another version of the format.
    Version {
        /// The version the file is in.
        found: u64,
        /// The version this reads.
        read: u64,
    },
    /// The bytes end before `what`, or a count says there are more things
    /// than the bytes left could hold.
    Truncated {
        /// Where the bytes end, or where the count is.
        offset: usize,
        /// What was being read.
        what: &'static str,
    },
    /// `what` is not one of the things it can be: a tag no variant has, a
    /// number written in more bytes than it takes or too large, a place
    /// past the end of its table, an encoding that is not its term's.
    Malformed {
        /// Where it begins, or where the table it refers into was checked.
        offset: usize,
        /// What was being read.
        what: &'static str,
    },
    /// Bytes after the journal.
    TrailingBytes {
        /// Where the journal ends.
        offset: usize,
    },
}

impl fmt::Display for JournalFileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAJournal => formatter.write_str("the bytes are not a journal file"),
            Self::Version { found, read } => write!(
                formatter,
                "a journal file of version {found}, and this reads version {read}"
            ),
            Self::Truncated { offset, what } => {
                write!(formatter, "the journal file ends at byte {offset}, before {what}")
            }
            Self::Malformed { offset, what } => {
                write!(formatter, "byte {offset} of the journal file: {what} is malformed")
            }
            Self::TrailingBytes { offset } => {
                write!(formatter, "the journal file goes on past its end, at byte {offset}")
            }
        }
    }
}

impl std::error::Error for JournalFileError {}
