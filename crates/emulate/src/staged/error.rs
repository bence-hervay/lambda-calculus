//! What can stop a staged run.

use std::fmt;
use std::rc::Rc;

use lambda_library::components::text::token::specification::DecodeError as TokenDecodeError;
use lambda_library::{DecodeError, ReferenceOverflow};
use lambda_reduce::{Fuel, MachineError};
use lambda_syntax::blc::EncodingTooLong;
use lambda_term::{TermId, TermStore};

use super::step::Step;
use crate::float::ForwardError;
use crate::integer::IntegerError;

/// A step's application, its component applied to its inputs, kept with
/// the store it was built in: a closed term that can be reduced again or
/// written out.
#[derive(Clone)]
pub struct SavedApplication {
    store: Rc<TermStore>,
    term: TermId,
}

impl SavedApplication {
    /// `term` of `store`.
    #[must_use]
    pub fn new(store: TermStore, term: TermId) -> Self {
        Self { store: Rc::new(store), term }
    }

    /// The store the application is in.
    #[must_use]
    pub fn store(&self) -> &TermStore {
        &self.store
    }

    /// The application.
    #[must_use]
    pub const fn term(&self) -> TermId {
        self.term
    }
}

/// Two applications are equal when they are the same term, whatever store
/// holds them.
impl PartialEq for SavedApplication {
    fn eq(&self, other: &Self) -> bool {
        let mut store = TermStore::clone(&other.store);
        store.import(&self.store, self.term) == other.term
    }
}

impl Eq for SavedApplication {}

impl fmt::Debug for SavedApplication {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SavedApplication")
            .field("term", &self.term)
            .field("nodes", &self.store.len())
            .finish()
    }
}

/// A reduced step whose normal form is not its native result. The run
/// stops there, and keeps the step's application.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StepDisagreement {
    /// The kind of step.
    pub step: Step,
    /// Which step of its kind, counted from zero.
    pub index: u64,
    /// The step's application: the term that was reduced.
    pub application: SavedApplication,
    /// The value its normal form stands for.
    pub reduced: String,
    /// The native result.
    pub native: String,
}

/// What can stop a staged run.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum StagedError {
    /// The machine could not run a step's term.
    Machine {
        /// The kind of step.
        step: Step,
        /// What the machine said.
        error: MachineError,
    },
    /// A step's term has no normal form within the fuel.
    OutOfFuel {
        /// The kind of step.
        step: Step,
        /// The fuel of a step.
        fuel: Fuel,
    },
    /// A step's normal form is not a value of the type the step promises.
    NotCanonical {
        /// The kind of step.
        step: Step,
        /// The normal form.
        normal_form: TermId,
        /// Where it is not a value.
        error: DecodeError,
    },
    /// A step's native result cannot be held natively.
    Reference {
        /// The kind of step.
        step: Step,
        /// What could not be held.
        overflow: ReferenceOverflow,
    },
    /// An entry of a product does not fit the integer pass's `i64`.
    TooLarge {
        /// The kind of step.
        step: Step,
    },
    /// A reduced step disagreed with its native result.
    Disagreement(Box<StepDisagreement>),
    /// A step named a component of the library by a name whose
    /// definition is not the term it used.
    ComponentName {
        /// The kind of step.
        step: Step,
        /// The name.
        name: &'static str,
    },
    /// A value of a step is too long, as a term, for the journal to keep.
    ValueTooLarge {
        /// The kind of step.
        step: Step,
        /// How long it is, and the limit.
        error: EncodingTooLong,
    },
    /// The integer pass could not go on.
    Integer(IntegerError),
    /// The float pass could not go on.
    Float(ForwardError),
    /// A token to decode is no token of the vocabulary.
    Token(TokenDecodeError),
}

impl fmt::Display for StagedError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Machine { step, error } => write!(formatter, "a step of {step}: {error}"),
            Self::OutOfFuel { step, fuel } => write!(
                formatter,
                "a step of {step} has no normal form within {} beta-steps",
                fuel.get()
            ),
            Self::NotCanonical { step, error, .. } => {
                write!(formatter, "the normal form of a step of {step} is no value: {error}")
            }
            Self::Reference { step, overflow } => {
                write!(formatter, "the native result of a step of {step}: {overflow}")
            }
            Self::TooLarge { step } => {
                write!(formatter, "an entry of a step of {step} does not fit an i64")
            }
            Self::Disagreement(disagreement) => write!(
                formatter,
                "step {} of {} reduced to {} but is {} natively",
                disagreement.index, disagreement.step, disagreement.reduced, disagreement.native
            ),
            Self::ComponentName { step, name } => {
                write!(formatter, "a step of {step} used a term that is not the library's `{name}`")
            }
            Self::ValueTooLarge { step, error } => write!(
                formatter,
                "a value of a step of {step} takes {} bits as a term, more than the {} kept",
                error.length,
                error.limit.get()
            ),
            Self::Integer(error) => error.fmt(formatter),
            Self::Float(error) => error.fmt(formatter),
            Self::Token(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for StagedError {}

impl From<IntegerError> for StagedError {
    fn from(error: IntegerError) -> Self {
        Self::Integer(error)
    }
}

impl From<ForwardError> for StagedError {
    fn from(error: ForwardError) -> Self {
        Self::Float(error)
    }
}

impl From<TokenDecodeError> for StagedError {
    fn from(error: TokenDecodeError) -> Self {
        Self::Token(error)
    }
}
