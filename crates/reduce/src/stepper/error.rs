//! Why the stepper could not take a step.

use std::fmt;

use lambda_term::TermId;
use lambda_term::operations::IndexOverflow;

/// A step that could not be taken, and where.
///
/// The term and the redex are as they were before the step: nothing has
/// been contracted, and the stepper can be used for other terms.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StepError {
    /// The whole term the step was to be taken in.
    pub term: TermId,
    /// The redex the strategy chose, a subterm of `term`.
    pub redex: TermId,
    /// What went wrong.
    pub kind: StepErrorKind,
}

/// What went wrong in a step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepErrorKind {
    /// The argument of the redex refers to a binder so far out that
    /// moving it under the binders of the body would take its index past
    /// [`Index::MAX`](lambda_term::Index::MAX).
    IndexOverflow(IndexOverflow),
}

impl fmt::Display for StepError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            StepErrorKind::IndexOverflow(overflow) => {
                write!(formatter, "the redex cannot be contracted: {overflow}")
            }
        }
    }
}

impl std::error::Error for StepError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            StepErrorKind::IndexOverflow(overflow) => Some(overflow),
        }
    }
}
