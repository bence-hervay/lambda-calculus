//! Where the terms of a film come from: reductions that go as far as a
//! frame asks, and the parts of each state that marks colour.

mod stepped;

use std::fmt;

pub use self::stepped::{StepLimit, SteppedTerm};

/// Why a reduction could not give a state.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SourceError {
    /// The text of a term could not be read.
    Syntax {
        /// The text.
        text: String,
        /// What is wrong, with the place in the text.
        message: String,
    },
    /// The reduction took more steps than its limit allows.
    TooManySteps {
        /// The limit.
        limit: StepLimit,
    },
    /// A step could not be taken.
    Step(String),
}

impl fmt::Display for SourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax { text, message } => write!(formatter, "the term \"{text}\": {message}"),
            Self::TooManySteps { limit } => {
                write!(
                    formatter,
                    "the reduction takes more than the {} beta-steps allowed",
                    limit.get()
                )
            }
            Self::Step(message) => write!(formatter, "a beta-step: {message}"),
        }
    }
}

impl std::error::Error for SourceError {}
