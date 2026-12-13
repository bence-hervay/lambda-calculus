//! What can be wrong with the bytes a program writes.

use std::fmt;

use lambda_syntax::blc::stream::StreamError;

use crate::status::ExitStatus;

/// Why the output of a program could not be written.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RunError {
    /// The normal form the program reached is no list of bytes.
    NotBytes(StreamError),
}

impl RunError {
    /// How the process reports the failure: the output was refused.
    #[must_use]
    pub const fn status(&self) -> ExitStatus {
        match self {
            Self::NotBytes(_) => ExitStatus::Refused,
        }
    }
}

impl fmt::Display for RunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotBytes(error) => {
                write!(formatter, "the program's output is no list of bytes: {error}")
            }
        }
    }
}

impl std::error::Error for RunError {}
