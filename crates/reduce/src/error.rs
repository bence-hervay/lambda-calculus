//! What can stop a reduction short of its fuel.

use std::fmt;

use crate::machine::MachineError;
use crate::stepper::StepError;

/// A limit of an engine that a term reached, whichever engine it was.
///
/// The engines report their own errors from their own methods; this is
/// what [`Reducer::reduce`](crate::Reducer::reduce) returns, so that code
/// that treats the engines alike can do the same with their errors.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// The stepper could not take a step.
    Step(StepError),
    /// The machine could not hold the term, or the term it was reading back.
    Machine(MachineError),
}

impl From<StepError> for Error {
    fn from(error: StepError) -> Self {
        Self::Step(error)
    }
}

impl From<MachineError> for Error {
    fn from(error: MachineError) -> Self {
        Self::Machine(error)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Step(error) => error.fmt(formatter),
            Self::Machine(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Step(error) => Some(error),
            Self::Machine(error) => Some(error),
        }
    }
}
