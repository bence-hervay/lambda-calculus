//! Why a workload could not be set up.

use std::fmt;

use lambda_corpus::CaseError;
use lambda_corpus::external::pairs::PairsError;
use lambda_syntax::SyntaxError;

use super::Size;

/// A workload that could not build its terms.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum WorkloadError {
    /// The size is past what the workload can check: its expected result
    /// would not fit the integer the check counts in, or the suite it reads
    /// has fewer cases.
    SizeTooLarge {
        /// The size that was asked for.
        size: Size,
        /// The largest size the workload accepts.
        maximum: Size,
    },
    /// The size is below what the workload can build: a model needs a
    /// width of one at least.
    SizeTooSmall {
        /// The size that was asked for.
        size: Size,
        /// The smallest size the workload accepts.
        minimum: Size,
    },
    /// A term of the workload does not parse. The terms are written in this
    /// crate, so this is a mistake in the crate.
    Syntax {
        /// The text that does not parse.
        source: String,
        /// What is wrong with it.
        error: SyntaxError,
    },
    /// A line of a vendored suite cannot be read.
    Suite(PairsError),
    /// A case of a vendored suite is not a pair of terms.
    Case(CaseError),
    /// The run a workload draws the frames of could not be made: what
    /// went wrong.
    Run(String),
}

impl fmt::Display for WorkloadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeTooLarge { size, maximum } => {
                write!(
                    formatter,
                    "size {size} is past the largest this workload accepts, {maximum}"
                )
            }
            Self::SizeTooSmall { size, minimum } => {
                write!(
                    formatter,
                    "size {size} is below the smallest this workload accepts, {minimum}"
                )
            }
            Self::Syntax { source, error } => {
                write!(
                    formatter,
                    "a term of the workload does not parse:\n{}",
                    error.render(source)
                )
            }
            Self::Suite(error) => write!(formatter, "the suite cannot be read: {error}"),
            Self::Case(error) => error.fmt(formatter),
            Self::Run(message) => write!(formatter, "the run cannot be made: {message}"),
        }
    }
}

impl std::error::Error for WorkloadError {}

impl From<PairsError> for WorkloadError {
    fn from(error: PairsError) -> Self {
        Self::Suite(error)
    }
}

impl From<CaseError> for WorkloadError {
    fn from(error: CaseError) -> Self {
        Self::Case(error)
    }
}
