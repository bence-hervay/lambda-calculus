//! A suite that does not read.

use std::fmt;

use super::{Content, Suite};
use crate::external::pairs::PairsError;
use crate::text::ReadError;

/// A suite whose text, or a line of it, cannot be read, and which suite it
/// is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SuiteError {
    /// The suite.
    pub suite: Suite,
    /// What is wrong with it.
    pub kind: SuiteErrorKind,
}

/// What can be wrong with the text of a suite, by the format it is in.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SuiteErrorKind {
    /// A hand-written suite is malformed. The error is positioned in its
    /// text, which [`Display`](fmt::Display) shows.
    Read(ReadError),
    /// A line of an external suite is malformed, or its input fails.
    Pairs(PairsError),
}

/// The suite's name, then the problem: for a hand-written suite with its
/// position and line, as [`ReadError::render`] shows it.
impl fmt::Display for SuiteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.suite.name();
        match (&self.kind, self.suite.content) {
            (SuiteErrorKind::Read(error), Content::Written(source)) => {
                write!(formatter, "{name}:{}", error.render(source))
            }
            (SuiteErrorKind::Read(error), Content::Pairs(_)) => {
                write!(formatter, "{name}: {error}")
            }
            (SuiteErrorKind::Pairs(error), _) => write!(formatter, "{name}: {error}"),
        }
    }
}

impl std::error::Error for SuiteError {}
